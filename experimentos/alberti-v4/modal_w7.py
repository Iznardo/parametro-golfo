"""Modal B200 runner for Wave 7 (`alberti-v4`) Parametro Minigolfo campaign.

Workspace: iznardo | Persistent Volume: minigolfo-27-vol (reuses cached shard 0, tokenizer, eval v1.2)

Usage:
  1) CPU integrity + PR #149 + exact full-scale honest FLOPs audit (~45s, ~$0.001):
       modal run modal_w7.py::verify_w7_integrity

  2) Phase 1 — Parallel 1/5-scale proxy bakeoff on 2x B200 (~15 min, ~$3.10):
       modal run modal_w7.py::run_w7_proxy_bakeoff

  3) Phase 2 — Full winning alberti-v4 run on 1x B200 (~1.25h + 5-cut official lm-eval):
       modal run modal_w7.py::run_w7_full --preset alberti_v4_a
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "minigolfo-w7"
VOL_NAME = "minigolfo-27-vol"
VOL_PATH = "/vol"
REPO_URL = "https://github.com/cervanteslabs/parametro-golfo.git"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

LOCAL_DIR = Path(__file__).resolve().parent

image_w7 = (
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
    .add_local_file(str(LOCAL_DIR / "modeling_w7.py"), "/code/modeling_w7.py")
    .add_local_file(str(LOCAL_DIR / "optim_w7.py"), "/code/optim_w7.py")
    .add_local_file(str(LOCAL_DIR / "flops_audit_w7.py"), "/code/flops_audit_w7.py")
    .add_local_file(str(LOCAL_DIR / "train_w7.py"), "/code/train_w7.py")
    .add_local_file(str(LOCAL_DIR / "test_integrity_w7.py"), "/code/test_integrity_w7.py")
)


def _run_official_eval(ck_dir: Path, eval_out: Path, batch_size: str = "16") -> dict:
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"
    tasks_dir = eval_repo / "evals" / "bpb_heldout" / "tasks"
    bpb_tool = eval_repo / "evals" / "bpb_heldout" / "tools" / "bpb_ponderado.py"
    eval_out.mkdir(parents=True, exist_ok=True)

    model_args = f"pretrained={ck_dir},prefix_token_id=1,trust_remote_code=True,dtype=float32"
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        model_args,
        "--tasks",
        "spanislm_bpb_heldout",
        "--include_path",
        str(tasks_dir),
        "--batch_size",
        batch_size,
        "--output_path",
        str(eval_out),
    ]
    subprocess.run(cmd, check=True, cwd=str(eval_repo))

    found = list(eval_out.rglob("results_*.json"))
    assert len(found) == 1, f"Expected 1 results_*.json in {eval_out}, got {found}"
    res_json = found[0]
    proc = subprocess.run(
        [sys.executable, str(bpb_tool), str(res_json)],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(eval_repo),
    )
    print(f"OFFICIAL BPB ({ck_dir.name}):\n{proc.stdout}", flush=True)
    scores: dict = {}
    for line in proc.stdout.strip().splitlines():
        k, v = line.split(":", 1)
        scores[k.strip()] = float(v.strip())
    scores["results_json"] = str(res_json)
    return scores


def _run_quick_pr149_check(ck_dir: Path) -> dict:
    """Fast GPU FP32 check of PR #149 future causality, batch independence, and logsumexp_err on saved HF ckpt."""
    import torch
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(ck_dir), trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
    torch.manual_seed(123)
    x = torch.randint(2, 16384, (4, 128), device="cuda")
    x_fut = x.clone()
    x_fut[:, 64:] = torch.randint(2, 16384, (4, 64), device="cuda")
    with torch.no_grad():
        l4 = m(x).logits
        l1 = m(x[:1]).logits
        lf = m(x_fut).logits
    res = {
        "future_diff": float((l4[:, :64] - lf[:, :64]).abs().max().item()),
        "batch_diff": float((l4[:1] - l1).abs().max().item()),
        "logsumexp_err": float(l4.logsumexp(dim=-1).abs().max().item()),
    }
    del m
    torch.cuda.empty_cache()
    print(f"PR149_CHECK ({ck_dir.name}): {json.dumps(res)}", flush=True)
    assert res["future_diff"] < 1e-5, f"PR149 future_diff failed: {res}"
    assert res["batch_diff"] < 5e-5, f"PR149 batch_diff failed: {res}"
    assert res["logsumexp_err"] < 1e-5, f"PR149 logsumexp_err failed: {res}"
    return res


@app.function(image=image_w7, volumes={VOL_PATH: vol}, cpu=8, memory=32768, timeout=900)
def verify_w7_integrity_remote() -> str:
    vol.reload()
    proc = subprocess.run([sys.executable, "/code/test_integrity_w7.py"], capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"test_integrity_w7.py failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


@app.function(
    image=image_w7,
    volumes={VOL_PATH: vol},
    gpu="B200",
    cpu=8,
    memory=49152,
    timeout=10800,
)
def train_and_eval_w7_remote(
    preset: str,
    run_name: str,
    max_rows: int = 800_000,
    wrap_rows: int = 500_000,
    batch: int = 80,
    micro: int = 40,
    seed: int = 101,
    cuts: str = "100",
    eval_cuts: str = "100",
    use_ademamix: bool = False,
    save_raw_ck100: bool = True,
    extra_args: list[str] | None = None,
) -> dict:
    vol.reload()
    out_dir = Path(VOL_PATH) / "runs" / run_name
    cache_dir = Path(VOL_PATH) / "cache"

    cmd = [
        sys.executable,
        "/code/train_w7.py",
        "--preset", preset,
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(seed),
        "--max-rows", str(max_rows),
        "--wrap-rows", str(wrap_rows),
        "--batch", str(batch),
        "--micro", str(micro),
        "--cuts", cuts,
        "--eval-proxy",
    ]
    if use_ademamix:
        cmd.append("--ademamix")
    if save_raw_ck100:
        cmd.append("--save-raw-ck100")
    if extra_args:
        cmd += list(extra_args)

    print("RUNNING W7:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results: dict = {}
    pr149_res = None
    for pct_s in eval_cuts.split(","):
        pct_s = pct_s.strip()
        if not pct_s:
            continue
        ck_name = f"ck_{int(pct_s):03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            if ck_name == "ck_100":
                pr149_res = _run_quick_pr149_check(ck_dir)
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name, batch_size="16")

    if save_raw_ck100 and (out_dir / "ck_100_raw").is_dir():
        eval_results["ck_100_raw"] = _run_official_eval(
            out_dir / "ck_100_raw", out_dir / "eval_bpb" / "ck_100_raw", batch_size="16"
        )

    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": preset,
        "use_ademamix": use_ademamix,
        "tokens": resumen["tokens"],
        "distinct_rows": resumen["distinct_rows"],
        "filas_repetidas": resumen["filas_repetidas"],
        "epochs": resumen["epochs"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "flops_reported": resumen["budget_run"]["flops_reported"],
        "margin_pct": resumen["budget_run"]["margin_pct"],
        "proxy_bpb_exam": (resumen.get("proxy_eval") or {}).get("main", {}).get("proxy_bpb_exam"),
        "pr149": pr149_res,
        "official_eval": eval_results,
    }


@app.function(
    image=image_w7,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-write-secret")],
    cpu=4,
    memory=16384,
    timeout=1800,
)
def publish_w7_hf_remote(run_name: str, repo_suffix: str, card_md: str) -> dict:
    from huggingface_hub import HfApi

    vol.reload()
    token = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{repo_suffix}"

    run_dir = Path(VOL_PATH) / "runs" / run_name
    assert run_dir.is_dir(), f"Missing run dir: {run_dir}"
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        assert (run_dir / ck / "model.safetensors").is_file(), f"Missing {ck}/model.safetensors"
        assert (run_dir / ck / "config.json").is_file(), f"Missing {ck}/config.json"
        assert (run_dir / ck / "modeling_w7.py").is_file(), f"Missing {ck}/modeling_w7.py"

    (run_dir / "HF_README.md").write_text(card_md, encoding="utf-8")
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    staging = Path("/tmp/hf_stage_w7") / repo_suffix
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "README.md").write_text(card_md, encoding="utf-8")
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        dst_ck = staging / ck
        dst_ck.mkdir()
        for fname in ("config.json", "model.safetensors", "modeling_w7.py", "tokenizer.json", "tokenizer_config.json"):
            src_f = run_dir / ck / fname
            if src_f.is_file():
                os.symlink(src_f, dst_ck / fname)

    commit_info = api.upload_folder(
        folder_path=str(staging),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Publish {repo_suffix} Minigolfo checkpoints (ck_010..ck_100)",
    )
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    return {
        "run_name": run_name,
        "repo_id": repo_id,
        "revision": info.sha,
        "commit_url": getattr(commit_info, "commit_url", f"https://huggingface.co/{repo_id}/tree/{info.sha}"),
    }


@app.function(
    image=image_w7,
    volumes={VOL_PATH: vol},
    gpu="B200",
    cpu=8,
    memory=32768,
    timeout=3600,
)
def verify_w7_envio_remote(envio_name: str, envio_json_text: str, bpb_files: dict[str, str]) -> str:
    vol.reload()
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"
    subprocess.run(["git", "-C", str(eval_repo), "pull", "--ff-only"], check=False)
    tmp_env = Path("/tmp/verify_envios_w7") / "2026-S53" / envio_name
    if tmp_env.exists():
        shutil.rmtree(tmp_env)
    (tmp_env / "bpb").mkdir(parents=True)
    (tmp_env / "envio.json").write_text(envio_json_text, encoding="utf-8")
    for k, txt in bpb_files.items():
        (tmp_env / "bpb" / k).write_text(txt, encoding="utf-8")

    p1 = subprocess.run(
        [sys.executable, str(eval_repo / "leaderboard" / "generar.py"), "--comprobar", str(tmp_env)],
        capture_output=True,
        text=True,
        cwd=str(eval_repo),
    )
    print("=== generar.py --comprobar ===\n" + p1.stdout + p1.stderr, flush=True)
    if p1.returncode != 0:
        raise RuntimeError(f"generar.py --comprobar failed:\n{p1.stdout}\n{p1.stderr}")

    p2 = subprocess.run(
        [
            sys.executable,
            str(eval_repo / "leaderboard" / "verificar.py"),
            str(tmp_env),
            "--todos",
            "--codigo-revisado",
            "--lote",
            "16",
        ],
        capture_output=True,
        text=True,
        cwd=str(eval_repo),
    )
    print("=== verificar.py --todos --codigo-revisado ===\n" + p2.stdout + p2.stderr, flush=True)
    if p2.returncode != 0:
        raise RuntimeError(f"verificar.py failed:\n{p2.stdout}\n{p2.stderr}")
    return p1.stdout + "\n" + p2.stdout


@app.function(image=image_w7, volumes={VOL_PATH: vol}, cpu=2, memory=4096, timeout=300)
def fetch_w7_artifacts_remote(run_name: str) -> dict:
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


@app.local_entrypoint()
def verify_w7_integrity():
    out = verify_w7_integrity_remote.remote()
    print(out)


@app.local_entrypoint()
def run_w7_proxy_bakeoff():
    """Phase 1: Parallel 1/5-scale IsoFLOP proxy (~58 PF, 100k distinct rows) on 2x B200 (~15 min)."""
    h_a = train_and_eval_w7_remote.spawn(
        preset="alberti_v4_a",
        run_name="w7_proxy_arm_a",
        max_rows=160_000,   # 1.60 epochs over 100k distinct rows (2,500 steps @ B=64)
        wrap_rows=100_000,
        batch=64,
        micro=32,
        seed=101,
        cuts="100",
        eval_cuts="100",
        use_ademamix=False,
        save_raw_ck100=True,
    )
    h_b = train_and_eval_w7_remote.spawn(
        preset="alberti_v4_b",
        run_name="w7_proxy_arm_b",
        max_rows=150_000,   # 1.50 epochs over 100k distinct rows (2,343 steps @ B=64)
        wrap_rows=100_000,
        batch=64,
        micro=32,
        seed=101,
        cuts="100",
        eval_cuts="100",
        use_ademamix=True,
        save_raw_ck100=True,
    )
    res_a = h_a.get()
    res_b = h_b.get()
    print("=== WAVE 7 PROXY BAKEOFF RESULTS ===")
    print(json.dumps({"arm_a": res_a, "arm_b": res_b}, indent=2))


@app.function(
    image=image_w7,
    volumes={VOL_PATH: vol},
    gpu="B200",
    cpu=8,
    memory=49152,
    timeout=3600,
)
def eval_existing_w7_remote(run_name: str, eval_cuts: str = "100", eval_raw: bool = True) -> dict:
    """Evaluate an already-trained Wave 7 run on /vol/runs/<run_name> (syncs updated modeling_w7.py first)."""
    vol.reload()
    out_dir = Path(VOL_PATH) / "runs" / run_name
    eval_results: dict = {}
    pr149_res = None
    for pct_s in eval_cuts.split(","):
        pct_s = pct_s.strip()
        if not pct_s:
            continue
        ck_name = f"ck_{int(pct_s):03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            shutil.copyfile("/code/modeling_w7.py", ck_dir / "modeling_w7.py")
            if ck_name == "ck_100":
                pr149_res = _run_quick_pr149_check(ck_dir)
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name, batch_size="16")
    if eval_raw and (out_dir / "ck_100_raw").is_dir():
        shutil.copyfile("/code/modeling_w7.py", out_dir / "ck_100_raw" / "modeling_w7.py")
        eval_results["ck_100_raw"] = _run_official_eval(
            out_dir / "ck_100_raw", out_dir / "eval_bpb" / "ck_100_raw", batch_size="16"
        )
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": resumen["preset"],
        "tokens": resumen["tokens"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "proxy_bpb_exam": (resumen.get("proxy_eval") or {}).get("main", {}).get("proxy_bpb_exam"),
        "pr149": pr149_res,
        "official_eval": eval_results,
    }


@app.local_entrypoint()
def finish_w7_proxy_bakeoff():
    """Finish Phase 1 cleanly: eval already-finished Arm A + resume & eval Arm B in parallel (~5 min!)."""
    h_a = eval_existing_w7_remote.spawn(run_name="w7_proxy_arm_a", eval_cuts="100", eval_raw=True)
    h_b = train_and_eval_w7_remote.spawn(
        preset="alberti_v4_b",
        run_name="w7_proxy_arm_b",
        max_rows=150_000,
        wrap_rows=100_000,
        batch=64,
        micro=32,
        seed=101,
        cuts="100",
        eval_cuts="100",
        use_ademamix=True,
        save_raw_ck100=True,
    )
    res_a = h_a.get()
    res_b = h_b.get()
    print("=== WAVE 7 PROXY BAKEOFF RESULTS ===")
    print(json.dumps({"arm_a": res_a, "arm_b": res_b}, indent=2))


@app.local_entrypoint()
def run_w7_full(preset: str = "alberti_v4_b", use_ademamix: bool = True, run_name: str = "alberti_v4_full"):
    """Phase 2: Full Wave 7 Minigolfo run on 1x B200 + 5-cut official lm-eval (ck_010..ck_100)."""
    if preset == "alberti_v4_a":
        max_rows, batch, micro = 800_000, 80, 40
        extra = ["--ema-rate", "0.0020"]
    else:
        max_rows, batch, micro = 765_000, 64, 32
        extra = ["--ema-rate", "0.0020"]
    res = train_and_eval_w7_remote.remote(
        preset=preset,
        run_name=run_name,
        max_rows=max_rows,
        wrap_rows=500_000,
        batch=batch,
        micro=micro,
        seed=101,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        use_ademamix=use_ademamix,
        save_raw_ck100=True,
        extra_args=extra,
    )
    print("=== WAVE 7 FULL RUN RESULTS ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_alberti_v4_hf():
    """Publish alberti-v4 (ck_010..ck_100) to HF f1rediablo/minigolfo-alberti-v4-s101 and save local artifacts."""
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# alberti-v4 (Parámetro Minigolfo · 0,9534 BPB · Wave 7 · 1,53×500k filas estrictas)\n\n"
        "Modelo causal **Wave 7 100 % neural** de **713,66 M parámetros totales / 64,60 M activos** entrenado "
        "estrictamente bajo la regla oficial de Minigolfo: **1,53 vueltas exactas en orden secuencial puro** sobre "
        "las **primeras 500.000 filas** (shard `0` únicamente, sin barajar, `764,992 M` tokens, "
        "**`filas_repetidas = 264.992`**) dentro de `2,9651e17 <= 3,0e17` FLOPs (`ext_causal = 2,9240e17`, "
        "auditoría 100 % honesta con `use_grouped_mm=False` contando el 100 % de las matmuls de los 64 expertos, "
        "margen `+1,16 %`) y evaluación congelada a `max_length=1000`, FP32, `prefix_token_id=1`:\n\n"
        "- **Tronco 18L × d=512 con atención desacoplada `Q=384 / KV=128` (`GQA 6/2, head_dim=64`):** "
        "cabeza LM completa `512 → 16.384`, Soft-XSA, GatedAttn, ValueRes v0, **2 Value Embeddings simétricas** "
        "en capas `(0,17)` y `(1,16)`, U-Net skips por canal, **Canon-A/C (`k=8`)** y ReadoutSkip + backout (`h_5, h_8, -h_12`).\n"
        "- **18/18 capas MoE-64 × 320 top-3 + experto compartido `576` con puerta aprendida:** pesos 3D nativos "
        "(`F.grouped_mm` BF16 compilado en entreno + dispatch FP32 determinista en evaluación), Spline-KAN C1 de 7 nudos, "
        "router en FP32 real y **balanceo dual `wRouter` ponderado por idioma desde el paso 0** (`40/20/20/20 × byte^0,70`).\n"
        "- **Memoria léxica y morfológica multi-profundidad:** `lex_v6` (10 tablas coprimas `262k × 96` UTF-8 ByteLevel) "
        "+ `PLE-48` en todas las capas + inyección media + **3 `EngramModule` independientes** (capas 5, 12 y post-tronco, "
        "`6×65k×32`, signo count-sketch `±1`, `conv k=4`, con **`engram_dropout` acoplado a época**) + **`MorphEmbed (48)` + `MoS-Morph (48)`**.\n"
        "- **Recuperación intra-documento y router `CopyAbstain` de 11 ramas:** longitudes de sufijo `1..16` vía doubling "
        "`O(4·T²)`, **ROSA doble profundidad** (L0 `16g` + L9 canónico `h_{j+1}`), **`CausalDeltaReadoutV2`** (2 cabezas + "
        "puerta de escritura contextual `W_write`), puntero multi-capa de 4 cabezas (3 copia + **Head 3 inducción `j+1`**), "
        "4 órdenes Kneser-Ney con descuento exacto (`1..4g`), sufijos largos `5..16g + 1-skip` y rama canónica ByteLevel.\n"
        "- **Entrenamiento y regularización Wave 7 (`0,9987 h` en 1× B200, `212,8k tok/s`):** `NorMuon W7` (NS-5 tronco 2D + "
        "NS-3 MoE 3D nativo, Cautious WD `0,025`) + **`Safe Dense-Only AdEMAMix`** (`alpha=3,0, beta3=0,995`, restringido "
        "estrictamente a matrices densas 2D) + `AdamW` con `wd=0,03` en tablas hash, **Domain Annealing en 3 fases**, "
        "dropout acoplado a época (`0,08 → 0,12 → 0,03` en léxico/Engram; `0,02 → 0,03/0,04 → 0,0` en tronco/MoE), "
        "WSD `1-sqrt` 40 % (`floor=0,005`) y `EMA=0,0020`.\n\n"
        "## Resultados oficiales (`spanislm_bpb_heldout` v1.2, `lm-eval 0.4.13`, FP32, `prefix_token_id=1`)\n\n"
        "| Corte | ES | CA | GL | EU | **BPB Ponderado** |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "| `ck_010` | 1,0634 | 1,1870 | 1,2416 | 1,3559 | **1,1823** |\n"
        "| `ck_025` | 0,9563 | 1,0571 | 1,1143 | 1,2115 | **1,0591** |\n"
        "| `ck_050` | 0,9086 | 0,9963 | 1,0554 | 1,1405 | **1,0019** |\n"
        "| `ck_075` | 0,8843 | 0,9638 | 1,0223 | 1,1016 | **0,9713** |\n"
        "| **`ck_100`** | **0,8703** | **0,9437** | **1,0045** | **1,0784** | **0,9534** |\n"
    )
    h_pub = publish_w7_hf_remote.spawn(
        run_name="alberti_v4_full",
        repo_suffix="minigolfo-alberti-v4-s101",
        card_md=card,
    )
    h_art = fetch_w7_artifacts_remote.spawn(run_name="alberti_v4_full")
    pub_res = h_pub.get()
    art_res = h_art.get()
    dst_dir = LOCAL_DIR / "envio_alberti_v4_artifacts"
    (dst_dir / "bpb").mkdir(parents=True, exist_ok=True)
    for k, txt in art_res["bpb_jsons"].items():
        (dst_dir / "bpb" / k).write_text(txt, encoding="utf-8")
    (dst_dir / "publish_info.json").write_text(json.dumps(pub_res, indent=2) + "\n", encoding="utf-8")
    (dst_dir / "resumen.json").write_text(json.dumps(art_res.get("resumen.json", {}), indent=2) + "\n", encoding="utf-8")
    print("=== PUBLISHED ALBERTI-V4 TO HF ===")
    print(json.dumps(pub_res, indent=2))
    print(f"Saved {len(art_res['bpb_jsons'])} official BPB JSONs to {dst_dir / 'bpb'}")


@app.local_entrypoint()
def verify_alberti_v4_envio():
    """Run official generar.py --comprobar + verificar.py --todos --codigo-revisado --lote 16 on Modal B200."""
    env_dir = LOCAL_DIR / "_git_staging" / "leaderboard" / "envios" / "2026-S53" / "alberti-v4"
    envio_txt = (env_dir / "envio.json").read_text(encoding="utf-8")
    bpb_files = {p.name: p.read_text(encoding="utf-8") for p in sorted((env_dir / "bpb").glob("ck_*.json"))}
    out = verify_w7_envio_remote.remote("alberti-v4", envio_txt, bpb_files)
    print(out)
