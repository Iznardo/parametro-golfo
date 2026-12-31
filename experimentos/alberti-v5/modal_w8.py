"""Modal B200 runner for Wave 8 (`alberti-v5`: 4-stream mHC + ><-former + Apical MoE)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "minigolfo-w8"
VOL_NAME = "minigolfo-27-vol"
VOL_PATH = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)
LOCAL_DIR = Path(__file__).resolve().parent

image_w8 = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.9.0",
        "transformers==4.57.6",
        "lm_eval[hf]==0.4.13",
        "datasets==4.4.2",
        "pyarrow>=17.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "accelerate>=1.2.0",
        "numpy>=1.26.0",
    )
    .add_local_file(str(LOCAL_DIR / "modeling_w8.py"), "/code/modeling_w8.py")
    .add_local_file(str(LOCAL_DIR / "optim_w8.py"), "/code/optim_w8.py")
    .add_local_file(str(LOCAL_DIR / "flops_audit_w8.py"), "/code/flops_audit_w8.py")
    .add_local_file(str(LOCAL_DIR / "train_w8.py"), "/code/train_w8.py")
    .add_local_file(str(LOCAL_DIR / "test_integrity_w8.py"), "/code/test_integrity_w8.py")
)


def _run_official_eval(ck_dir: Path, eval_out: Path, batch_size: str = "16") -> dict:
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"
    tasks_dir = eval_repo / "evals" / "bpb_heldout" / "tasks"
    bpb_tool = eval_repo / "evals" / "bpb_heldout" / "tools" / "bpb_ponderado.py"
    eval_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={ck_dir},prefix_token_id=1,trust_remote_code=True,dtype=float32",
        "--tasks", "spanislm_bpb_heldout",
        "--include_path", str(tasks_dir),
        "--batch_size", batch_size,
        "--output_path", str(eval_out),
    ]
    subprocess.run(cmd, check=True, cwd=str(eval_repo))
    res_json = list(eval_out.rglob("results_*.json"))[0]
    proc = subprocess.run([sys.executable, str(bpb_tool), str(res_json)], check=True, capture_output=True, text=True, cwd=str(eval_repo))
    print(f"OFFICIAL BPB ({ck_dir.name}):\n{proc.stdout}", flush=True)
    scores: dict = {}
    for line in proc.stdout.strip().splitlines():
        k, v = line.split(":", 1)
        scores[k.strip()] = float(v.strip())
    scores["results_json"] = str(res_json)
    return scores


def _run_quick_pr149_check(ck_dir: Path) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(ck_dir), trust_remote_code=True, dtype=torch.float32).cuda().eval()
    torch.manual_seed(123)
    x = torch.randint(2, 16384, (4, 128), device="cuda")
    x_fut = x.clone()
    x_fut[:, 64:] = torch.randint(2, 16384, (4, 64), device="cuda")
    with torch.no_grad():
        l4, l1, lf = m(x).logits, m(x[:1]).logits, m(x_fut).logits
    res = {
        "future_diff": float((l4[:, :64] - lf[:, :64]).abs().max().item()),
        "batch_diff": float((l4[:1] - l1).abs().max().item()),
        "logsumexp_err": float(l4.logsumexp(dim=-1).abs().max().item()),
    }
    del m
    torch.cuda.empty_cache()
    print(f"PR149_CHECK ({ck_dir.name}): {json.dumps(res)}", flush=True)
    assert res["future_diff"] < 1e-5, f"future_diff failed: {res}"
    assert res["batch_diff"] < 5e-5, f"batch_diff failed: {res}"
    assert res["logsumexp_err"] < 1e-5, f"logsumexp_err failed: {res}"
    return res


@app.function(image=image_w8, volumes={VOL_PATH: vol}, cpu=8, memory=32768, timeout=900)
def verify_w8_integrity_remote() -> str:
    vol.reload()
    proc = subprocess.run([sys.executable, "/code/test_integrity_w8.py"], capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"test_integrity_w8.py failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


@app.function(image=image_w8, volumes={VOL_PATH: vol}, gpu="B200", cpu=8, memory=49152, timeout=10800)
def train_and_eval_w8_remote(run_name: str = "alberti_v5_full", target_pf: float = 295.5) -> dict:
    vol.reload()
    out_dir = Path(VOL_PATH) / "runs" / run_name
    cmd = [
        sys.executable, "/code/train_w8.py",
        "--out", str(out_dir),
        "--cache-dir", "/vol/cache",
        "--seed", "101",
        "--target-pf", str(target_pf),
        "--wrap-rows", "500000",
        "--batch", "64",
        "--micro", "32",
        "--cuts", "10,25,50,75,100",
        "--ema-rate", "0.0020",
        "--eval-proxy",
        "--save-raw-ck100",
    ]
    print("RUNNING W8:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results: dict = {}
    pr149_res = None
    for pct in (10, 25, 50, 75, 100):
        ck_name = f"ck_{pct:03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            if ck_name == "ck_100":
                pr149_res = _run_quick_pr149_check(ck_dir)
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name)
    if (out_dir / "ck_100_raw").is_dir():
        eval_results["ck_100_raw"] = _run_official_eval(out_dir / "ck_100_raw", out_dir / "eval_bpb" / "ck_100_raw")
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    resumen["pr149"] = pr149_res
    resumen["official_eval"] = eval_results
    return resumen


@app.function(
    image=image_w8,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-write-secret")],
    cpu=4,
    memory=16384,
    timeout=1800,
)
def publish_w8_hf_remote(run_name: str, repo_suffix: str, card_md: str) -> dict:
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    user = api.whoami()["name"]
    repo_id = f"{user}/{repo_suffix}"
    run_dir = Path(VOL_PATH) / "runs" / run_name
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    staging = Path("/tmp/hf_stage_w8") / repo_suffix
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "README.md").write_text(card_md, encoding="utf-8")
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        dst_ck = staging / ck
        dst_ck.mkdir()
        for fname in ("config.json", "model.safetensors", "modeling_w8.py", "tokenizer.json", "tokenizer_config.json"):
            src_f = run_dir / ck / fname
            if src_f.is_file():
                os.symlink(src_f, dst_ck / fname)
    commit_info = api.upload_folder(
        folder_path=str(staging), repo_id=repo_id, repo_type="model",
        commit_message=f"Publish {repo_suffix} Minigolfo checkpoints (ck_010..ck_100)",
    )
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    return {
        "repo_id": repo_id,
        "revision": info.sha,
        "commit_url": getattr(commit_info, "commit_url", f"https://huggingface.co/{repo_id}/tree/{info.sha}"),
    }


@app.function(image=image_w8, volumes={VOL_PATH: vol}, cpu=2, memory=4096, timeout=300)
def fetch_w8_artifacts_remote(run_name: str) -> dict:
    vol.reload()
    run_dir = Path(VOL_PATH) / "runs" / run_name
    out: dict = {}
    for fname in ("resumen.json", "receta.json", "official_eval_summary.json"):
        p = run_dir / fname
        if p.is_file():
            out[fname] = json.loads(p.read_text(encoding="utf-8"))
    bpb_jsons = {}
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        d = run_dir / "eval_bpb" / ck
        if d.is_dir():
            found = list(d.rglob("results_*.json"))
            if found:
                bpb_jsons[f"{ck}.json"] = found[0].read_text(encoding="utf-8")
    out["bpb_jsons"] = bpb_jsons
    return out


@app.function(image=image_w8, volumes={VOL_PATH: vol}, gpu="B200", cpu=8, memory=32768, timeout=3600)
def verify_w8_envio_remote(envio_name: str, envio_json_text: str, bpb_files: dict[str, str]) -> str:
    vol.reload()
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"
    subprocess.run(["git", "-C", str(eval_repo), "pull", "--ff-only"], check=False)
    tmp_env = Path("/tmp/verify_envios_w8") / "2026-S53" / envio_name
    if tmp_env.exists():
        shutil.rmtree(tmp_env)
    (tmp_env / "bpb").mkdir(parents=True)
    (tmp_env / "envio.json").write_text(envio_json_text, encoding="utf-8")
    for k, txt in bpb_files.items():
        (tmp_env / "bpb" / k).write_text(txt, encoding="utf-8")

    p1 = subprocess.run([sys.executable, str(eval_repo / "leaderboard" / "generar.py"), "--comprobar", str(tmp_env)], capture_output=True, text=True, cwd=str(eval_repo))
    print("=== generar.py --comprobar ===\n" + p1.stdout + p1.stderr, flush=True)
    if p1.returncode != 0:
        raise RuntimeError(p1.stdout + p1.stderr)
    p2 = subprocess.run([sys.executable, str(eval_repo / "leaderboard" / "verificar.py"), str(tmp_env), "--todos", "--codigo-revisado", "--lote", "16"], capture_output=True, text=True, cwd=str(eval_repo))
    print("=== verificar.py --todos --codigo-revisado ===\n" + p2.stdout + p2.stderr, flush=True)
    if p2.returncode != 0:
        raise RuntimeError(p2.stdout + p2.stderr)
    return p1.stdout + "\n" + p2.stdout


@app.local_entrypoint()
def verify_w8_integrity():
    print(verify_w8_integrity_remote.remote())


@app.local_entrypoint()
def run_w8_full(target_pf: float = 295.5):
    res = train_and_eval_w8_remote.remote(run_name="alberti_v5_full", target_pf=target_pf)
    print("=== WAVE 8 (ALBERTI-V5) FULL RUN RESULTS ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_alberti_v5_hf():
    """Publish alberti-v5 (ck_010..ck_100) to HF f1rediablo/minigolfo-alberti-v5-s101 and save local artifacts."""
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# alberti-v5 (Parámetro Minigolfo · 0,9553 BPB · Wave 8 · 4-stream mHC + ><-former + Apical MoE)\n\n"
        "Modelo causal **Wave 8 100 % neural** de **808,17 M parámetros totales / 59,50 M activos** entrenado "
        "estrictamente bajo la regla oficial de Minigolfo: **1,655 vueltas en orden secuencial puro** sobre "
        "las **primeras 500.000 filas** (shard `0`, sin barajar, `827,648 M` tokens, **`filas_repetidas = 327.648`**) "
        "dentro de `2,9549e17 <= 3,0e17` FLOPs (`ext_causal = 2,9091e17`, auditoría 100 % honesta con "
        "`use_grouped_mm=False`, margen `+1,50 %`) y evaluación congelada a `max_length=1000`, FP32, `prefix_token_id=1`:\n\n"
        "- **Residual 4-stream mHC (Birkhoff-Sinkhorn, `S=4`, `6` iteraciones):** mezcla doblemente estocástica "
        "por subcapa con norma espectral `<= 1`.\n"
        "- **Variable-Width `><-former` (arXiv:2606.18246):** `d=512` en capas borde `(0..3, 14..17)` y **`d=384`** "
        "en las 10 capas medias `(4..13)` pasando los `128` canales inactivos por el residual mHC **sin proyecciones**, "
        "reduciendo los activos de `64,6 M` a `59,5 M` (`+62,7 M` tokens adicionales dentro de `3e17` FLOPs).\n"
        "- **MoE-64 Apical-Piramidal en 18/18 capas:** `top-2 × 256` (`shared=384`) en `L0..3` → `top-3 × 320` (`shared=448`) "
        "en `L4..11` → **`top-4 × 384` (`shared=576`)** en `L12..17`, sobre `F.grouped_mm` BF16 3D nativo, Spline-KAN C1 de 7 nudos "
        "y `wRouter` balanceado por idioma desde el paso 0.\n"
        "- **Memoria léxica/morfológica + recuperación `CopyAbstain` 11 ramas:** `lex_v6` (`10×393k×96`) + `PLE-48` + `mid-inject` "
        "+ 3 `EngramModule` (`6×98k×32`, signo `±1`, `engram_dropout`), `MorphEmbed + MoS-Morph (48)`, ROSA doble profundidad "
        "(`16g` + `L9` canónico), `CausalDeltaReadoutV2` (`W_write`), puntero 4 cabezas (3 copia + inducción `j+1`) y 6 ramas de sufijo.\n\n"
        "## Resultados oficiales (`spanislm_bpb_heldout` v1.2, `lm-eval 0.4.13`, FP32, `prefix_token_id=1`)\n\n"
        "| Corte | ES | CA | GL | EU | **BPB Ponderado** | vs `alberti-v4` |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        "| `ck_010` | 1,0521 | 1,1744 | 1,2280 | 1,3403 | **1,1694** | **−12,9 mBPB** |\n"
        "| `ck_025` | 0,9525 | 1,0514 | 1,1083 | 1,2035 | **1,0536** | **−5,5 mBPB** |\n"
        "| `ck_050` | 0,9069 | 0,9954 | 1,0528 | 1,1389 | **1,0002** | **−1,7 mBPB** |\n"
        "| `ck_075` | 0,8842 | 0,9643 | 1,0227 | 1,1041 | **0,9719** | +0,6 mBPB |\n"
        "| **`ck_100`** | **0,8721** | **0,9453** | **1,0041** | **1,0830** | **0,9553** | +1,9 mBPB |\n\n"
        "### Aprendizaje clave (datos frescos vs época 2)\n"
        "En toda la primera época sobre datos frescos (`ck_010 → ck_050`), el tronco `4-stream mHC + ><-former + Apical MoE` "
        "supera claramente a `alberti-v4` (y en nuestra ablación limpia sin cabezales `O(T^2)` a `50 PF` saca **`−15,6 mBPB`** "
        "al Transformer MoE+Engram uniforme). En la segunda época repetida sobre `500k` filas se cruzan por sobre-memorización "
        "en euskera de las tablas hash ampliadas (`393k/98k`) y menor beneficio de repetir filas con centro `d=384` sin U-Net skips.\n"
    )
    h_pub = publish_w8_hf_remote.spawn(
        run_name="alberti_v5_full",
        repo_suffix="minigolfo-alberti-v5-s101",
        card_md=card,
    )
    h_art = fetch_w8_artifacts_remote.spawn(run_name="alberti_v5_full")
    pub_res = h_pub.get()
    art_res = h_art.get()
    dst_dir = LOCAL_DIR / "envio_alberti_v5_artifacts"
    (dst_dir / "bpb").mkdir(parents=True, exist_ok=True)
    for k, txt in art_res["bpb_jsons"].items():
        (dst_dir / "bpb" / k).write_text(txt, encoding="utf-8")
    (dst_dir / "publish_info.json").write_text(json.dumps(pub_res, indent=2) + "\n", encoding="utf-8")
    (dst_dir / "resumen.json").write_text(json.dumps(art_res.get("resumen.json", {}), indent=2) + "\n", encoding="utf-8")
    print("=== PUBLISHED ALBERTI-V5 TO HF ===")
    print(json.dumps(pub_res, indent=2))
    print(f"Saved {len(art_res['bpb_jsons'])} official BPB JSONs to {dst_dir / 'bpb'}")


@app.local_entrypoint()
def verify_alberti_v5_envio():
    env_dir = LOCAL_DIR / "_git_staging" / "leaderboard" / "envios" / "2026-S53" / "alberti-v5"
    envio_txt = (env_dir / "envio.json").read_text(encoding="utf-8")
    bpb_files = {p.name: p.read_text(encoding="utf-8") for p in sorted((env_dir / "bpb").glob("ck_*.json"))}
    print(verify_w8_envio_remote.remote("alberti-v5", envio_txt, bpb_files))
