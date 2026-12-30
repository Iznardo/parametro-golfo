"""Modal runner for Generacion del 27 Parametro Minigolfo contenders (lorca, cernuda, salinas).

Workspace: iznardo | Persistent Volume: minigolfo-27-vol

Usage:
  1) Cache official dataset + frozen eval v1.2 once (~2 min on CPU, ~$0.01):
       modal run modal_app.py::prepare_data

  2) Run parallel 125M-token proxies (~25% of Minigolfo, ~$0.50 each on H200) + official lm-eval:
       modal run modal_app.py::run_bakeoff

  3) Run full 500M-token Minigolfo run + official 5-checkpoint lm-eval (ck_010..ck_100):
       modal run modal_app.py::run_full --preset lorca --smooth-ramp
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "minigolfo-gen27"
VOL_NAME = "minigolfo-27-vol"
VOL_PATH = "/vol"
REPO_URL = "https://github.com/cervanteslabs/parametro-golfo.git"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

LOCAL_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.57.6",
        "lm_eval[hf]==0.4.13",
        "datasets==4.4.2",
        "pyarrow>=17.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "accelerate>=1.2.0",
        "numpy>=1.26.0",
    )
    .add_local_file(str(LOCAL_DIR / "modeling_gen27.py"), "/code/modeling_gen27.py")
    .add_local_file(str(LOCAL_DIR / "optim_gen27.py"), "/code/optim_gen27.py")
    .add_local_file(str(LOCAL_DIR / "flops_audit.py"), "/code/flops_audit.py")
    .add_local_file(str(LOCAL_DIR / "train_gen27.py"), "/code/train_gen27.py")
    .add_local_file(str(LOCAL_DIR / "test_integrity.py"), "/code/test_integrity.py")
)


image_fast = (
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
    .add_local_file(str(LOCAL_DIR / "modeling_gen27.py"), "/code/modeling_gen27.py")
    .add_local_file(str(LOCAL_DIR / "optim_gen27.py"), "/code/optim_gen27.py")
    .add_local_file(str(LOCAL_DIR / "flops_audit.py"), "/code/flops_audit.py")
    .add_local_file(str(LOCAL_DIR / "train_gen27.py"), "/code/train_gen27.py")
    .add_local_file(str(LOCAL_DIR / "test_integrity.py"), "/code/test_integrity.py")
)


@app.function(image=image, volumes={VOL_PATH: vol}, cpu=4, memory=16384, timeout=1800)
def prepare_data_remote():
    sys.path.insert(0, "/code")
    from train_gen27 import ensure_shard_cache, ensure_tokenizer, ensure_val_proxy

    cache_dir = Path(VOL_PATH) / "cache"
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"

    print("1/4 Downloading & verifying official tokenizer...", flush=True)
    tok_path = ensure_tokenizer(cache_dir)
    print(f"    OK: {tok_path}", flush=True)

    print("2/5 Downloading & caching Minigolfo shard 0 (500,000 rows)...", flush=True)
    _, _, _, n0 = ensure_shard_cache(cache_dir, shard=0)
    vol.commit()
    print(f"    OK: shard 0 = {n0} rows", flush=True)

    print("3/5 Downloading & caching shard 1 (500,000 rows for Chinchilla prefix)...", flush=True)
    _, _, _, n1 = ensure_shard_cache(cache_dir, shard=1)
    vol.commit()
    print(f"    OK: shard 1 = {n1} rows (total prefix = {n0 + n1} rows)", flush=True)

    print("4/5 Building zero-contamination val proxy from shard 3 tail...", flush=True)
    vp = ensure_val_proxy(cache_dir, tok_path)
    vol.commit()
    print(f"    OK: val_proxy = {len(vp['tokens'])} rows", flush=True)

    print("5/5 Syncing official frozen evals/bpb_heldout v1.2 from cervanteslabs/parametro-golfo...", flush=True)
    if not (eval_repo / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(eval_repo)], check=True)
    else:
        subprocess.run(["git", "-C", str(eval_repo), "pull", "--ff-only"], check=True)

    vol.commit()
    return {"shard0_rows": n0, "val_proxy_rows": int(len(vp["tokens"])), "eval_repo": str(eval_repo)}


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

    # Validate & score with official bpb_ponderado.py
    proc = subprocess.run(
        [sys.executable, str(bpb_tool), str(res_json)],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(eval_repo),
    )
    print(f"OFFICIAL BPB ({ck_dir.name}):\n{proc.stdout}", flush=True)
    scores = {}
    for line in proc.stdout.strip().splitlines():
        k, v = line.split(":", 1)
        scores[k.strip()] = float(v.strip())
    scores["results_json"] = str(res_json)
    return scores


@app.function(
    image=image,
    volumes={VOL_PATH: vol},
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=7200,
)
def train_and_eval_remote(
    preset: str,
    run_name: str,
    max_rows: int = 125_000,
    batch: int = 32,
    micro: int = 32,
    seed: int = 101,
    cuts: str = "100",
    smooth_ramp: bool = False,
    save_branch_pct: int = 0,
    branch_from: str = "",
    lr_floor: float | None = None,
    ema_rate: float | None = None,
    eval_cuts: str = "100",
    extra_args: list[str] | None = None,
) -> dict:
    sys.path.insert(0, "/code")
    vol.reload()

    out_dir = Path(VOL_PATH) / "runs" / run_name
    cache_dir = Path(VOL_PATH) / "cache"

    cmd = [
        sys.executable,
        "/code/train_gen27.py",
        "--preset", preset,
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(seed),
        "--max-rows", str(max_rows),
        "--batch", str(batch),
        "--micro", str(micro),
        "--cuts", cuts,
        "--eval-proxy",
    ]
    if smooth_ramp:
        cmd.append("--smooth-ramp")
    if save_branch_pct > 0:
        cmd += ["--save-branch-pct", str(save_branch_pct)]
    if branch_from:
        cmd += ["--branch-from", branch_from]
    if lr_floor is not None:
        cmd += ["--lr-floor", str(lr_floor)]
    if ema_rate is not None:
        cmd += ["--ema-rate", str(ema_rate)]
    if extra_args:
        cmd += list(extra_args)

    print("RUNNING:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results = {}
    for pct_s in eval_cuts.split(","):
        pct_s = pct_s.strip()
        if not pct_s:
            continue
        ck_name = f"ck_{int(pct_s):03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name)
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": preset,
        "smooth_ramp": smooth_ramp,
        "tokens": resumen["tokens"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "flops_full_500m": resumen["budget_full_500m"]["flops_reported"],
        "proxy_bpb_exam": (resumen.get("proxy_eval") or {}).get("main", {}).get("proxy_bpb_exam"),
        "official_eval": eval_results,
    }


@app.function(image=image, cpu=4, memory=16384, timeout=600)
def verify_integrity_remote() -> str:
    proc = subprocess.run(
        [sys.executable, "/code/test_integrity.py"],
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"test_integrity.py failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


@app.local_entrypoint()
def verify_and_prepare():
    h_test = verify_integrity_remote.spawn()
    h_data = prepare_data_remote.spawn()
    test_out = h_test.get()
    data_res = h_data.get()
    print("=== INTEGRITY & FLOPS AUDIT ===\n" + test_out)
    print("=== DATA CACHE READY ===\n" + json.dumps(data_res, indent=2))


@app.function(
    image=image,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-write-secret")],
    cpu=4,
    memory=16384,
    timeout=1800,
)
def publish_to_hf_remote(run_name: str, repo_suffix: str, card_md: str) -> dict:
    import os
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
        assert (run_dir / ck / "modeling_gen27.py").is_file(), f"Missing {ck}/modeling_gen27.py"

    (run_dir / "HF_README.md").write_text(card_md, encoding="utf-8")

    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    # Upload README.md + all 5 checkpoints cleanly in one commit
    staging = Path("/tmp/hf_stage") / repo_suffix
    if staging.exists():
        import shutil
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "README.md").write_text(card_md, encoding="utf-8")
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        dst_ck = staging / ck
        dst_ck.mkdir()
        for fname in ("config.json", "model.safetensors", "modeling_gen27.py", "tokenizer.json", "tokenizer_config.json"):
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
    image=image,
    volumes={VOL_PATH: vol},
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=3600,
)
def verify_envio_remote(envio_name: str, envio_json_text: str, bpb_files: dict[str, str]) -> str:
    vol.reload()
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"
    subprocess.run(["git", "-C", str(eval_repo), "pull", "--ff-only"], check=False)
    tmp_env = Path("/tmp/verify_envios") / "2026-S53" / envio_name
    if tmp_env.exists():
        import shutil
        shutil.rmtree(tmp_env)
    (tmp_env / "bpb").mkdir(parents=True)
    (tmp_env / "envio.json").write_text(envio_json_text, encoding="utf-8")
    for k, txt in bpb_files.items():
        (tmp_env / "bpb" / k).write_text(txt, encoding="utf-8")

    # 1) Run official generar.py --comprobar
    p1 = subprocess.run(
        [sys.executable, str(eval_repo / "leaderboard" / "generar.py"), "--comprobar", str(tmp_env)],
        capture_output=True,
        text=True,
        cwd=str(eval_repo),
    )
    print("=== generar.py --comprobar ===\n" + p1.stdout + p1.stderr, flush=True)
    if p1.returncode != 0:
        raise RuntimeError(f"generar.py --comprobar failed:\n{p1.stdout}\n{p1.stderr}")

    # 2) Run official verificar.py --todos --codigo-revisado --lote 16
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


@app.local_entrypoint()
def publish_machado_eco_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# machado-eco (Parámetro Minigolfo · 0,9737 BPB · Wave 6 · 3×500k filas estrictas)\n\n"
        "Modelo causal **Wave 6 multi-época** de **280,91 M parámetros totales / 31,27 M activos** entrenado "
        "estrictamente bajo la nueva regla de Minigolfo: **3,00 vueltas exactas en orden secuencial puro** sobre "
        "las **primeras 500.000 filas** (shard `0` únicamente, sin barajar, `1.500 M` tokens, **`filas_repetidas = 1.000.000`**) "
        "dentro de `2,8144e17 <= 3,0e17` FLOPs (`ext = 2,6675e17`, margen `+6,19 %`) y evaluación honesta a `max_length=1000`:\n\n"
        "- **Tronco 14L × d=384 con atención desacoplada:** atención interna `Q=256 / KV=128` (`GQA 4/2, head_dim=64`), "
        "cabeza LM completa `384 → 16.384`, U-Net skips por canal, **Canon-A/C (`k=8`)**, ValueRes v0, XSA y GatedAttn.\n"
        "- **14/14 capas MoE-48 top-3 + experto compartido con puerta aprendida:** `shared=448 (gated) + 48×256 top-3`, "
        "Spline-KAN C1 de 7 nudos compartida por capa (`F.grouped_mm` BF16 compilado) y **balanceo dual ponderado por "
        "idioma desde el paso 0** (`40/20/20/20 × byte-density^0.35`, `gamma=0,005` al 90 % + `aux_loss=0,005`).\n"
        "- **Memoria léxica `lex_v6` compacta anti-overfitting (10 tablas coprimas `131k × 96` UTF-8 ByteLevel) + PLE rango 40 en todas las capas:** "
        "raw 2g/3g, canónicos 2g/3g/4g/5g, skip-2g, sufijo 3-char, prefijo+sufijo 3-char y sufijo 4-char.\n"
        "- **Recuperación contextual en 2 profundidades y salida adaptativa v5 de 10 ramas:** ROSA crudo 6g en capa 0 + "
        "ROSA canónico/crudo en capa 7 (`h_{j+1}`), puntero multicapa `4×32=128`, 5 sufijos con descuento aprendido `D_k`, "
        "diversidad exacta `U_k/C_k` y entropía `H_k` (14 stats).\n"
        "- **Regularización multi-época Wave 6:** **NorMuon V4** (`NS=5/3`, `lr=0,015`, `wd=0,03`, Cautious WD) + **AdEMAMix** "
        "(`alpha=4,0, beta3=0,999`, `wd_tokens=0,005`) en densos no-Muon + `AdamW` con `wd_pairs=0,005` en las 10 tablas hash, "
        "`B=100` (`15.000` pasos exactos), WSD `1-sqrt` 40 % (`floor=0,005`), EMA `0,002` y Domain Annealing en 2 fases con `global_rw_norm`.\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **0,9737** (`ES 0,8836 · CA 0,9650 · GL 1,0271 · EU 1,1090`) — **`−4,3 mBPB`** vs `alberti-v3` (`0,9780`), ya `< 1,00` en `ck_050` (`0,9962`)!\n"
    )
    res = publish_to_hf_remote.remote("full_machado_eco_s101", "minigolfo-machado-eco-s101", card)
    print("=== PUBLISHED MACHADO ECO TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_alberti_v3_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# alberti-v3 (Parámetro Minigolfo · 0,9780 BPB · Wave 6 · 500k filas estrictas, 0 repetición)\n\n"
        "Modelo causal **Wave 6** de **599,90 M parámetros totales / 91,70 M activos** entrenado estrictamente "
        "sobre las **primeras 500.000 filas en orden secuencial puro** (shard `0`, `500 M` tokens, **0 filas repetidas**, "
        "sin barajar) dentro de `2,9354e17 <= 3,0e17` FLOPs (`6ND = 2,7511e17`, margen `+2,15 %`) y evaluación "
        "honesta a `max_length=1000`:\n\n"
        "- **Tronco 18L × d=640 con atención desacoplada:** atención interna `Q=512 / KV=256` (`GQA 8/4, head_dim=64`), "
        "cabeza LM completa `640 → 16.384`, U-Net skips por canal, **Canon-A/C (`k=8`)**, ValueRes v0, XSA y GatedAttn.\n"
        "- **18/18 capas MoE-32 top-3 + experto compartido con puerta aprendida:** `shared=1024 (gated) + 32×384 top-3`, "
        "Spline-KAN C1 de 7 nudos compartida por capa (`F.grouped_mm` BF16 compilado) y **balanceo dual ponderado por "
        "idioma desde el paso 0** (`40/20/20/20 × byte-density^0.35`, `gamma=0,005` congelado al 90 % + `aux_loss=0,005`).\n"
        "- **Memoria léxica `lex_v6` (10 tablas coprimas `262k × 96` con decodificación UTF-8 ByteLevel) + PLE de bajo rango (`rank=48`) en todas las capas:** "
        "bigrama y trigrama crudos + canónicos `2g/3g/4g/5g` + skip-bigrama `(t-2,t)` + bigrama de sufijo morfológico 3-char + "
        "prefijo+sufijo 3-char + **bigrama de sufijo morfológico 4-char**.\n"
        "- **Recuperación contextual en 2 profundidades y salida adaptativa v5 de 10 ramas:** ROSA crudo hasta 6-grama en capa 0 + "
        "ROSA canónico/crudo en capa 9 inyectando estado contextual `h_{j+1}`; puntero neuronal multicapa de 4 cabezas (`4×32=128`: "
        "2 finales + 1 intermedia + 1 cruzada `final-Q × mid-K`, 32 buckets de distancia, frecuencia causal, bono léxico `1..3g` y null-key); "
        "5 ramas de sufijo con **descuento absoluto aprendido `D_k`**, diversidad exacta `U_k/C_k` y entropía exacta `H_k` (14 estadísticas).\n"
        "- **Optimización Wave 6:** **NorMuon V4** (`NS=5` tronco, `NS=3` quíntico expertos, Cautious WD) + **AdEMAMix** (`alpha=4,0, beta3=0,999`) "
        "en parámetros densos no-Muon (`tokens`, `head`, `pointer`, `PLE`, puertas, 1D) + `AdamW (wd=0)` en las 10 tablas dispersas, "
        "`B=50` (`10.000` pasos), WSD `1-sqrt` 40 % (`floor=0,005`), EMA `0,002`, `z_loss` atenuada en cooldown y *Domain Annealing* en 2 fases con `global_rw_norm`.\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **0,9780** (`ES 0,8918 · CA 0,9702 · GL 1,0278 · EU 1,1083`) — **`−13,2 mBPB`** vs `alberti-v2` (`0,9912`), ya `< 1,00` en `ck_075` (`0,9992`)!\n"
    )
    res = publish_to_hf_remote.remote("full_alberti_v3_s101", "minigolfo-alberti-v3-s101", card)
    print("=== PUBLISHED ALBERTI V3 TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_machado_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# machado (Parámetro Minigolfo · 0,9393 BPB · Wave 5 · 1.888M tokens)\n\n"
        "Modelo causal **Wave 5** de **330,43 M parámetros totales / 25,90 M activos** entrenado en el prefijo "
        "secuencial estricto de **1.888 M tokens** (shards `0+1+2+3`, sin repetición ni barajado) dentro de "
        "`2,9342e17 <= 3,0e17` FLOPs y evaluación honesta a `max_length=1000`:\n\n"
        "- **Tronco con atención desacoplada:** `14L × d=320`, atención interna `Q=256 / KV=128` (`GQA 4/2, head_dim=64`), "
        "cabeza LM completa `320 → 16.384`, U-Net skips por canal, Canon-A/C (`k=4`), ValueRes v0, XSA y GatedAttn.\n"
        "- **MoE-48 top-3 + experto compartido con puerta aprendida:** `shared=448 (gated) + 48×256 top-3` en las 14 capas, "
        "Spline-KAN C1 de 7 nudos compartida por capa, balanceo dual (`gamma=0,005` al 90 % + `aux_loss=0,005`) y `F.grouped_mm` BF16 compilado.\n"
        "- **Memoria léxica `lex_v5` (8 tablas coprimas `262k × 96` con decodificación UTF-8 ByteLevel) + PLE de bajo rango (`rank=32`) en todas las capas:** "
        "bigrama y trigrama crudos + canónicos 2g/3g/4g + skip-bigrama `(t-2,t)` + bigrama de sufijo morfológico 3-char + prefijo+sufijo morfológico 3-char.\n"
        "- **Recuperación contextual de 2 profundidades y salida adaptativa v5 de 10 ramas:** ROSA crudo hasta 6-grama en capa 0 + "
        "ROSA canónico/crudo en capa 7 inyectando estado contextual `h_{j+1}`; puntero neuronal multicapa de 4 cabezas (`4×32=128`: 2 finales + 1 intermedia + 1 cruzada final-Q×mid-K) "
        "con temperaturas, 32 buckets de distancia, frecuencia causal, bono léxico `1..3g` y null-key; 5 ramas de sufijo con **descuento absoluto aprendido `D_k`**, "
        "diversidad exacta de continuaciones `U_k/C_k` y entropía empírica exacta `H_k` (14 estadísticas al router).\n"
        "- **Optimización y *Domain Annealing* en 2 fases:** NorMuon V4 (`NS=5`/`NS=3`, `B=128`, `14.750` pasos, solo `7,72 PF` de optimizador) + "
        "WSD `1-sqrt` 40 % (`floor=0,005`), EMA `0,002`, `z_loss` atenuada en cooldown y rampa en 2 fases `(0,60/0,50/1,60) → (0,85/0,70/2,80)` con `global_rw_norm`.\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **0,9393** (`ES 0,8592 · CA 0,9302 · GL 0,9842 · EU 1,0638`)\n"
    )
    res = publish_to_hf_remote.remote("full_machado_s101", "minigolfo-machado-s101", card)
    print("=== PUBLISHED MACHADO TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_diego_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# diego (Parámetro Minigolfo · 0,9491 BPB · Chinchilla MoE-32 a 1.500M tokens)\n\n"
        "Modelo causal **Chinchilla MoE-32 extremo** de **231,11 M parámetros totales / 31,76 M activos** "
        "(12L × d=384, GQA 6/3, 12/12 capas MoE fino `shared=512 + 32×448 top-2` con balanceo dual `gamma=0,005` "
        "congelado al 90 % + `aux_loss=0,005`, `F.grouped_mm` BF16 compilado sin cortes de grafo), **memoria léxica "
        "dispersa `lex_v4` de 6 tablas coprimas** (`131k × 96`: bigrama crudo + canónico 2g/3g/4g + skip-bigrama "
        "canónico `(t-2,t)` + bigrama de sufijo morfológico de 3 caracteres + re-inyección gated en capa `L/2`), "
        "Spline-KAN cuadrática C1 de 7 nudos compartida por capa, ROSA 4-grama en capa 0, Canon-A/C (`k=4`), "
        "Value Residual v0, U-Net skips por canal, XSA, GatedAttn, y **salida adaptativa v4 de 10 ramas** "
        "(puntero neuronal de 4 cabezas `4×32=128` con temperaturas por cabeza, 32 buckets logarítmicos de distancia, "
        "frecuencia causal, bono léxico `1..3-grama` y null-key + 5 ramas de sufijo incl. `5-6g+1skip` + 6 estadísticas "
        "de coincidencia), entrenado con NorMuon V4 (`NS=5` tronco, `NS=3` quíntico en los 32 expertos, `lr=0,016`, "
        "WSD `1-sqrt` 40 %, EMA `0,0025`, `B=64`, 23.437 pasos) + `global_rw_norm` sobre el prefijo secuencial estricto "
        "de **1.500 M tokens** (shards `0+1+2`, sin repetir ni barajar; `2,9343e17` FLOPs conservadores incluyendo "
        "atención causal `T*(T-1)`, puntero completo, Canon `6N`, reserva ROSA, NorMuon NS y EMA; `6ND = 2,8587e17`; "
        "evaluación honesta a `max_length=1000`).\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **0,9491** (`ES 0,8660 · CA 0,9410 · GL 0,9961 · EU 1,0766`)\n"
    )
    res = publish_to_hf_remote.remote("full_diego_s101", "minigolfo-diego-s101", card)
    print("=== PUBLISHED DIEGO TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_aleixandre_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# aleixandre (Parámetro Minigolfo · 0,9863 BPB · Chinchilla MoE-32 a 928M tokens)\n\n"
        "Modelo causal **Chinchilla MoE-32** de **272,90 M parámetros totales / 52,70 M activos** "
        "(14L × d=512, GQA 8/2, 14/14 capas MoE fino `shared=512 + 32×512 top-2` con balanceo *aux-loss-free*, "
        "Spline-KAN cuadrática C1 de 5 nudos compartida con `grouped_mm` fusionado, lector causal de trigramas ROSA "
        "en capa 0, Canon-A/C `k=4`, Value Residual v0, U-Net skips, XSA, Gated Attention, doble tabla coprima de "
        "bigramas `wd=0`, puntero neuronal de 2 cabezas con temperaturas aprendidas + 32 buckets de distancia + "
        "frecuencia causal + null-key, y mezcla adaptativa de salida en 7 ramas con recencia aprendida), entrenado "
        "con NorMuon V4 (`NS=5` tronco, `NS=3` en los 32 expertos, `B=64`, 14.500 pasos) + Cautious WD + rampa "
        "progresiva suave idioma/dominio sobre el prefijo secuencial estricto de **928 M tokens** (shards 0+1 de "
        "`rubenfb23/parametro-golfo-train`, `2,9740e17` FLOPs extendidos incluyendo atención causal, puntero completo, "
        "ROSA, Canon, NorMuon NS y EMA; `6ND = 2,9343e17`; evaluación honesta a `max_length=1000`).\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **0,9863** (`ES 0,8971 · CA 0,9773 · GL 1,0372 · EU 1,1229`)\n"
    )
    res = publish_to_hf_remote.remote("full_aleixandre_fast_s101", "minigolfo-aleixandre-s101", card)
    print("=== PUBLISHED ALEIXANDRE TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_alberti_v2_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# alberti-v2 (Parámetro Minigolfo · 0,9912 BPB en 500M tokens estrictos)\n\n"
        "Primer modelo legítimo **sub-1,00 BPB** en Parámetro Minigolfo (`max_length=1000`, 500 M tokens estrictos, "
        "sin benchmaxing de contexto). Evolución directa de `alberti` (PR #109, `1,0108` BPB): arquitectura causal "
        "MoE fino en las **16/16 capas** (`16L × d=640`, GQA 10/5, `shared=1152 + 16×576 top-2` con balanceo dual "
        "`router_gamma=0,01` congelado al 90 % + `aux_loss=0,01`, **257,91 M parámetros totales / 92,76 M activos**), "
        "Spline-KAN cuadrática C1 de 5 nudos compartida con `grouped_mm` fusionado, lector causal de trigramas ROSA "
        "en capa 0, Canon-A/C (`k=4`), Value Residual v0, U-Net skips, XSA, Gated Attention, doble tabla coprima de "
        "bigramas (`wd=0`), puntero neuronal de **4 cabezas (`4×32=128`)** con temperaturas aprendidas por cabeza + "
        "32 buckets de distancia + frecuencia causal + null-key, y mezcla adaptativa de salida en **9 ramas** "
        "(`gen + 4 ptr + 4 sufijos` con recencia aprendida), entrenado con NorMuon V4 (`NS=5` tronco, `NS=3` quintico "
        "completo en expertos, cooldown WSD 1-sqrt `decay_frac=0,38`, `B=40`, 12.500 pasos) + Cautious WD + rampa "
        "progresiva suave idioma/dominio sobre **500 M tokens estrictos** (`2,9615e17` FLOPs extendidos incluyendo "
        "atención causal, puntero completo de 4 cabezas, ROSA, Canon, NorMuon NS y EMA; `6ND = 2,7828e17`).\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **0,9912** (`ES 0,9006 · CA 0,9819 · GL 1,0417 · EU 1,1311`)\n"
    )
    res = publish_to_hf_remote.remote("full_alberti_v2_s101", "minigolfo-alberti-v2-s101", card)
    print("=== PUBLISHED ALBERTI V2 TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_alberti_hf():
    card = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# alberti (Parámetro Minigolfo · 1,0108 BPB en 500M tokens estrictos)\n\n"
        "Modelo causal híbrido denso/MoE de **136,07 M parámetros totales / 96,53 M activos** "
        "(16L × d=640, GQA 10/5, 8 capas densas `f=2432` + 8 capas MoE fino `shared=1280 + 8×640 top-2` "
        "con balanceo *aux-loss-free*, Spline-KAN cuadrática C1 de 5 nudos por canal, lector causal de trigramas "
        "ROSA en capa 0, Canon-A/C, Value Residual v0, U-Net skips, XSA, Gated Attention, doble tabla coprima de bigramas, "
        "puntero neuronal de 2 cabezas con temperaturas aprendidas + 32 buckets de distancia + frecuencia causal + null-key, "
        "y mezcla adaptativa de salida en 7 ramas con recencia aprendida), entrenado con NorMuon V4 (`NS=5` denso, `NS=3` expertos) "
        "+ Cautious WD (`wd=0` en tablas léxicas) + rampa progresiva suave idioma/dominio sobre **500 M tokens estrictos** "
        "(`2,976e17` FLOPs incluyendo atención causal, puntero completo, ROSA, Canon, NorMuon NS y EMA; `max_length=1000`).\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **1,0108** (`ES 0,9178 · CA 1,0032 · GL 1,0626 · EU 1,1525`)\n"
    )
    res = publish_to_hf_remote.remote("full_alberti_s101", "minigolfo-alberti-s101", card)
    print("=== PUBLISHED ALBERTI TO HUGGING FACE ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def verify_single_envio(envio_name: str, envios_root: str):
    d = Path(envios_root) / envio_name
    env_txt = (d / "envio.json").read_text(encoding="utf-8")
    bpb_map = {f.name: f.read_text(encoding="utf-8") for f in sorted((d / "bpb").glob("*.json"))}
    out = verify_envio_remote.remote(envio_name, env_txt, bpb_map)
    print(f"\n=== VERIFIED {envio_name} ===\n{out}")


@app.local_entrypoint()
def publish_both_hf():
    card_pure = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# lorca (Parámetro Minigolfo · 1,0235 BPB puro)\n\n"
        "Modelo causal denso de 97,64 M parámetros (16L × d=640, GQA 10/5, Spline-KAN C1 por canal, "
        "Canon-A/C, Value Residual v0, U-Net skips, XSA, Gated Attention, doble tabla coprima de bigramas, "
        "mezcla adaptativa de salida en 6 ramas con recencia aprendida y puntero con distancia relativa y frecuencia causal), "
        "entrenado con NorMuon V4 + Cautious WD y `wd=0` en tablas léxicas sobre 500 M tokens sin reponderado "
        "(`2,948e17` FLOPs).\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **1,0235** (`ES 0,9212 · CA 1,0220 · GL 1,0759 · EU 1,1775`)\n"
    )
    card_ramp = (
        "---\nlicense: apache-2.0\ntags:\n- parametro-golfo\n- minigolfo\n- spanislm\n---\n\n"
        "# lorca-suave (Parámetro Minigolfo · 1,0203 BPB)\n\n"
        "Misma arquitectura y optimizador que `lorca` (97,64 M parámetros, 16L × d=640, GQA 10/5, Spline-KAN C1 por canal, "
        "mezcla adaptativa de salida en 6 ramas y puntero con distancia/frecuencia, NorMuon V4 + Cautious WD), "
        "añadiendo rampa progresiva suave de pérdida por idioma y dominio (`0 → 1` en el 55 % inicial, ratio ~2,4×, "
        "media normalizada a 1,0, orden secuencial intacto) sobre 500 M tokens (`2,948e17` FLOPs).\n\n"
        "- BPB ponderado v1.2 (`ck_100`): **1,0203** (`ES 0,9269 · CA 1,0137 · GL 1,0724 · EU 1,1618`)\n"
    )
    h1 = publish_to_hf_remote.spawn("full_lorca_pure_s101", "minigolfo-lorca-s101", card_pure)
    h2 = publish_to_hf_remote.spawn("full_lorca_ramp_s101", "minigolfo-lorca-suave-s101", card_ramp)
    r1 = h1.get()
    r2 = h2.get()
    print("=== PUBLISHED BOTH TO HUGGING FACE ===")
    print(json.dumps({"lorca": r1, "lorca-suave": r2}, indent=2))


@app.local_entrypoint()
def verify_both_envios(envios_root: str):
    root = Path(envios_root)
    handles = []
    for name in ("lorca", "lorca-suave"):
        d = root / name
        env_txt = (d / "envio.json").read_text(encoding="utf-8")
        bpb_map = {f.name: f.read_text(encoding="utf-8") for f in sorted((d / "bpb").glob("*.json"))}
        handles.append((name, verify_envio_remote.spawn(name, env_txt, bpb_map)))
    for name, h in handles:
        out = h.get()
        print(f"\n=== VERIFIED {name} ===\n{out}")


@app.local_entrypoint()
def prepare_data():
    res = prepare_data_remote.remote()
    print("PREPARE DATA DONE:", json.dumps(res, indent=2))


@app.local_entrypoint()
def run_bakeoff(max_rows: int = 125_000, seed: int = 101):
    """Launch lorca, cernuda, and salinas in PARALLEL at 125M tokens (25% Minigolfo)."""
    jobs = [
        ("lorca", f"bakeoff_lorca_{max_rows // 1000}m_s{seed}"),
        ("cernuda", f"bakeoff_cernuda_{max_rows // 1000}m_s{seed}"),
        ("salinas", f"bakeoff_salinas_{max_rows // 1000}m_s{seed}"),
    ]
    handles = [
        train_and_eval_remote.spawn(
            preset=p,
            run_name=rn,
            max_rows=max_rows,
            seed=seed,
            cuts="100",
            eval_cuts="100",
        )
        for p, rn in jobs
    ]
    results = [h.get() for h in handles]
    print("\n================ BAKEOFF RESULTS ================")
    for r in sorted(results, key=lambda x: x["official_eval"].get("ck_100", {}).get("ponderado", 99.0)):
        ck = r["official_eval"].get("ck_100", {})
        print(
            f"{r['preset']:8s} | BPB={ck.get('ponderado', -1):.4f} "
            f"(ES {ck.get('es', -1):.4f} CA {ck.get('ca', -1):.4f} GL {ck.get('gl', -1):.4f} EU {ck.get('eu', -1):.4f}) | "
            f"tok/s={r['tokens_por_s']:.0f} | h={r['horas_gpu']:.3f} | 500M_FLOPs={r['flops_full_500m']/1e17:.4f}e17"
        )
    print(json.dumps(results, indent=2))


@app.function(
    image=image_fast,
    volumes={VOL_PATH: vol},
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=14400,
)
def run_aleixandre_fast_remote(seed: int = 101, max_rows: int = 928_000, smooth_ramp: bool = True) -> dict:
    import torch
    sys.path.insert(0, "/code")
    vol.reload()

    # 1) Quick verification that grouped_mm is active & matches eager loop on H200
    from modeling_gen27 import _grouped_mm_fn
    gmm = _grouped_mm_fn()
    print(f"PyTorch {torch.__version__} | grouped_mm={gmm}", flush=True)
    assert gmm is not None, "Expected grouped_mm in PyTorch 2.8!"

    # Also pass full integrity suite before training
    subprocess.run([sys.executable, "/code/test_integrity.py"], check=True)

    run_name = f"full_aleixandre_fast_s{seed}"
    out_dir = Path(VOL_PATH) / "runs" / run_name
    cache_dir = Path(VOL_PATH) / "cache"

    cmd = [
        sys.executable,
        "/code/train_gen27.py",
        "--preset", "aleixandre",
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(seed),
        "--max-rows", str(max_rows),
        "--batch", "64",
        "--micro", "64",
        "--cuts", "10,25,50,75,100",
        "--eval-proxy",
        "--save-branch-pct", "75",
    ]
    if smooth_ramp:
        cmd.append("--smooth-ramp")

    print("RUNNING FAST ALEIXANDRE:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results = {}
    for pct in (10, 25, 50, 75, 100):
        ck_name = f"ck_{pct:03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name)
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": "aleixandre",
        "tokens": resumen["tokens"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "flops_reported": resumen["budget_run"]["flops_reported"],
        "official_eval": eval_results,
    }


@app.local_entrypoint()
def run_aleixandre_fast(seed: int = 101, max_rows: int = 928_000):
    res = run_aleixandre_fast_remote.remote(seed=seed, max_rows=max_rows, smooth_ramp=True)
    print("\n=== ALEIXANDRE FAST DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.function(
    image=image_fast,
    volumes={VOL_PATH: vol},
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=10800,
)
def run_alberti_v2_remote(seed: int = 101, max_rows: int = 500_000, smooth_ramp: bool = True) -> dict:
    import torch
    sys.path.insert(0, "/code")
    vol.reload()

    from modeling_gen27 import _grouped_mm_fn
    gmm = _grouped_mm_fn()
    print(f"PyTorch {torch.__version__} | grouped_mm={gmm}", flush=True)
    assert gmm is not None, "Expected grouped_mm in PyTorch 2.8!"

    subprocess.run([sys.executable, "/code/test_integrity.py"], check=True)

    run_name = f"full_alberti_v2_s{seed}"
    out_dir = Path(VOL_PATH) / "runs" / run_name
    cache_dir = Path(VOL_PATH) / "cache"

    cmd = [
        sys.executable,
        "/code/train_gen27.py",
        "--preset", "alberti_v2",
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(seed),
        "--max-rows", str(max_rows),
        "--batch", "40",
        "--micro", "40",
        "--cuts", "10,25,50,75,100",
        "--eval-proxy",
        "--save-branch-pct", "75",
    ]
    if smooth_ramp:
        cmd.append("--smooth-ramp")

    print("RUNNING ALBERTI V2:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results = {}
    for pct in (10, 25, 50, 75, 100):
        ck_name = f"ck_{pct:03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name)
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": "alberti_v2",
        "tokens": resumen["tokens"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "flops_reported": resumen["budget_run"]["flops_reported"],
        "official_eval": eval_results,
    }


@app.function(image=image, volumes={VOL_PATH: vol}, cpu=4, memory=16384, timeout=1800)
def prepare_shard2_remote():
    sys.path.insert(0, "/code")
    vol.reload()
    from train_gen27 import ensure_shard_cache
    cache_dir = Path(VOL_PATH) / "cache"
    print("Caching Minigolfo shard 2 (rows 1,000,000..1,499,999 for 1.5B Chinchilla)...", flush=True)
    _, _, _, n2 = ensure_shard_cache(cache_dir, shard=2)
    vol.commit()
    print(f"OK: shard 2 = {n2} rows", flush=True)
    return {"shard2_rows": n2}


@app.local_entrypoint()
def prepare_w4_and_verify():
    h_test = verify_integrity_remote.spawn()
    h_s2 = prepare_shard2_remote.spawn()
    test_out = h_test.get()
    s2_res = h_s2.get()
    print("=== WAVE 4 INTEGRITY & FLOPS AUDIT ===\n" + test_out)
    print("=== SHARD 2 READY ===\n" + json.dumps(s2_res, indent=2))


@app.function(
    image=image_fast,
    volumes={VOL_PATH: vol},
    gpu="B200",
    cpu=8,
    memory=32768,
    timeout=10800,
)
def run_wave4_remote(
    preset: str,
    run_name: str,
    max_rows: int,
    batch: int = 64,
    micro: int = 64,
    seed: int = 101,
    cuts: str = "100",
    eval_cuts: str = "100",
    save_branch_pct: int = 0,
    smooth_ramp: bool = True,
    wrap_rows: int = 0,
) -> dict:
    import torch
    sys.path.insert(0, "/code")
    vol.reload()

    from modeling_gen27 import _grouped_mm_fn
    gmm = _grouped_mm_fn()
    print(f"GPU={torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | grouped_mm={gmm}", flush=True)
    assert gmm is not None, "Expected grouped_mm in PyTorch 2.8!"

    out_dir = Path(VOL_PATH) / "runs" / run_name
    cache_dir = Path(VOL_PATH) / "cache"

    cmd = [
        sys.executable,
        "/code/train_gen27.py",
        "--preset", preset,
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(seed),
        "--max-rows", str(max_rows),
        "--batch", str(batch),
        "--micro", str(micro),
        "--cuts", cuts,
        "--global-rw-norm",
    ]
    if wrap_rows > 0:
        cmd += ["--wrap-rows", str(wrap_rows)]
    if (wrap_rows > 0 and wrap_rows <= 500_000) or max_rows <= 1_900_000:
        cmd.append("--eval-proxy")
    if smooth_ramp:
        cmd.append("--smooth-ramp")
    if save_branch_pct > 0:
        cmd += ["--save-branch-pct", str(save_branch_pct)]

    print(f"RUNNING WAVE 4 ({preset}):", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results = {}
    for pct_s in eval_cuts.split(","):
        pct_s = pct_s.strip()
        if not pct_s:
            continue
        ck_name = f"ck_{int(pct_s):03d}"
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name)
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": preset,
        "tokens": resumen["tokens"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "flops_reported": resumen["budget_run"]["flops_reported"],
        "proxy_bpb_exam": (resumen.get("proxy_eval") or {}).get("main", {}).get("proxy_bpb_exam"),
        "official_eval": eval_results,
    }


@app.local_entrypoint()
def run_wave4_bakeoff(seed: int = 101):
    """Exact Iso-FLOP (20% = ~5.87e16 FLOPs) parallel head-to-head on 2x B200:
      - guillen : 12L d=512 MoE-24 (47.0M act) @ 200M tokens (20% of 1.0B)
      - diego   : 12L d=384 MoE-32 (31.8M act) @ 300M tokens (20% of 1.5B)
    """
    h_g = run_wave4_remote.spawn(
        preset="guillen",
        run_name=f"bakeoff_fast_guillen_200m_s{seed}",
        max_rows=200_000,
        batch=64,
        micro=64,
        seed=seed,
        cuts="100",
        eval_cuts="100",
        smooth_ramp=True,
    )
    h_d = run_wave4_remote.spawn(
        preset="diego",
        run_name=f"bakeoff_fast_diego_300m_s{seed}",
        max_rows=300_000,
        batch=64,
        micro=64,
        seed=seed,
        cuts="100",
        eval_cuts="100",
        smooth_ramp=True,
    )
    rg = h_g.get()
    rd = h_d.get()
    print("\n================ WAVE 4 ISO-FLOP BAKEOFF (20%) ================")
    for r in sorted([rg, rd], key=lambda x: x["official_eval"].get("ck_100", {}).get("ponderado", 99.0)):
        ck = r["official_eval"].get("ck_100", {})
        print(
            f"{r['preset']:8s} ({r['tokens']/1e6:5.0f}M tok) | BPB={ck.get('ponderado', -1):.4f} "
            f"(ES {ck.get('es', -1):.4f} CA {ck.get('ca', -1):.4f} GL {ck.get('gl', -1):.4f} EU {ck.get('eu', -1):.4f}) | "
            f"tok/s={r['tokens_por_s']:.0f} | h={r['horas_gpu']:.3f} | FLOPs={r['flops_reported']/1e16:.3f}e16"
        )
    print(json.dumps([rg, rd], indent=2))


@app.local_entrypoint()
def run_wave5_bakeoff(seed: int = 101):
    """Exact Iso-FLOP (20% = ~5.85e16 FLOPs) parallel head-to-head on 2x B200:
      - machado : 14L d=320 Q=256 MoE-48 top-3 + full head 320 @ 377.6M tokens (B=128, micro=64)
      - prados  : 14L d=320 Q=256 MoE-64 top-3 + bottleneck head 256 + shared=544 @ 377.6M tokens
    """
    h_m = run_wave4_remote.spawn(
        preset="machado",
        run_name=f"bakeoff_machado_378m_s{seed}",
        max_rows=377_600,
        batch=128,
        micro=64,
        seed=seed,
        cuts="100",
        eval_cuts="100",
        smooth_ramp=True,
    )
    h_p = run_wave4_remote.spawn(
        preset="prados",
        run_name=f"bakeoff_prados_378m_s{seed}",
        max_rows=377_600,
        batch=128,
        micro=64,
        seed=seed,
        cuts="100",
        eval_cuts="100",
        smooth_ramp=True,
    )
    rm = h_m.get()
    rp = h_p.get()
    print("\n================ WAVE 5 ISO-FLOP BAKEOFF (20%) ================")
    for r in sorted([rm, rp], key=lambda x: x["official_eval"].get("ck_100", {}).get("ponderado", 99.0)):
        ck = r["official_eval"].get("ck_100", {})
        print(
            f"{r['preset']:8s} ({r['tokens']/1e6:5.1f}M tok) | BPB={ck.get('ponderado', -1):.4f} "
            f"(ES {ck.get('es', -1):.4f} CA {ck.get('ca', -1):.4f} GL {ck.get('gl', -1):.4f} EU {ck.get('eu', -1):.4f}) | "
            f"tok/s={r['tokens_por_s']:.0f} | h={r['horas_gpu']:.3f} | FLOPs={r['flops_reported']/1e16:.3f}e16"
        )
    print(json.dumps([rm, rp], indent=2))


@app.function(
    image=image_fast,
    volumes={VOL_PATH: vol},
    gpu="B200",
    cpu=8,
    memory=32768,
    timeout=3600,
)
def run_machado_coof_branch_remote(seed: int = 101) -> dict:
    import shutil
    import torch
    sys.path.insert(0, "/code")
    vol.reload()

    src_dir = Path(VOL_PATH) / "runs" / f"full_machado_s{seed}"
    branch_pt = src_dir / "branch_75" / "state.pt"
    assert branch_pt.is_file(), f"Missing branch snapshot: {branch_pt}"

    run_name = f"full_machado_coof_s{seed}"
    out_dir = Path(VOL_PATH) / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy identical prefix checkpoints ck_010..ck_075 so folder is 100% self-contained
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075"):
        dst_ck = out_dir / ck
        if not dst_ck.exists() and (src_dir / ck).is_dir():
            shutil.copytree(src_dir / ck, dst_ck)

    cmd = [
        sys.executable,
        "/code/train_gen27.py",
        "--preset", "machado",
        "--out", str(out_dir),
        "--cache-dir", str(Path(VOL_PATH) / "cache"),
        "--seed", str(seed),
        "--max-rows", "1888000",
        "--batch", "128",
        "--micro", "64",
        "--cuts", "100",
        "--branch-from", str(branch_pt),
        "--smooth-ramp",
        "--global-rw-norm",
        "--cool-lang-alpha", "1.00",
        "--cool-byte-beta", "0.95",
        "--cool-wiki-boost", "3.20",
        "--lr-floor", "0.0",
        "--ema-rate", "0.004",
        "--save-raw-ck100",
        "--eval-proxy",
    ]
    print(f"GPU={torch.cuda.get_device_name(0)} | RUNNING MACHADO CO-OFFICIAL BRANCH:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results = {}
    for ck_name in ("ck_100", "ck_100_raw"):
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name)
    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "run_name": run_name,
        "preset": "machado",
        "tokens": resumen["tokens"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "flops_reported": resumen["budget_run"]["flops_reported"],
        "official_eval": eval_results,
    }


@app.local_entrypoint()
def run_machado_coof_branch(seed: int = 101):
    res = run_machado_coof_branch_remote.remote(seed=seed)
    print("\n=== MACHADO CO-OFFICIAL BRANCH DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_machado_eco(seed: int = 101):
    """Wave 6 Multi-Epoch Flagship (100% COMPLIANT with new 500k-distinct-row rule!):
    EXACTLY 3.00 epochs in strict sequential order over rows[0..499_999] (1.500M tokens, filas_repetidas=1_000_000).
    14L d=384 Q256/KV128 MoE-48 top-3 + shared=448 gated (~31.9M act / ~322M tot) + wRouter + Canon8 + lex_v6(131k) + PLE40 + AdEMAMix.
    """
    res = run_wave4_remote.remote(
        preset="machado_eco",
        run_name=f"full_machado_eco_s{seed}",
        max_rows=1_500_000,
        batch=100,
        micro=50,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        save_branch_pct=75,
        smooth_ramp=True,
        wrap_rows=500_000,
    )
    print("\n=== MACHADO ECO (WAVE 6 · 3x500K STRICT WRAP) DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_machado_v2(seed: int = 101):
    """Wave 6 Unrestricted Flagship · 1.9968M fresh tokens (strict sequential prefix shards 0..3, 0 epochs).
    14L d=320 Q256/KV128 MoE-64 top-3 + shared=256 gated (~475M tot / ~24.4M act) + wRouter + Canon8 + lex_v6 + PLE40 + AdEMAMix.
    """
    res = run_wave4_remote.remote(
        preset="machado_v2",
        run_name=f"full_machado_v2_s{seed}",
        max_rows=1_996_800,
        batch=128,
        micro=64,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        save_branch_pct=75,
        smooth_ramp=True,
    )
    print("\n=== MACHADO V2 (WAVE 6 · 1.997B FRESH) DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_alberti_v3(seed: int = 101, batch: int = 50, micro: int = 50):
    """Wave 6 Flagship for strict 500M tokens (shard 0 pure prefix, 500,000 rows, max_length=1000).
    Fuses ALL Wave 4 + Wave 5 + Wave 6 breakthroughs on 1x B200 (~30 min total + 5-cut lm-eval).
    """
    res = run_wave4_remote.remote(
        preset="alberti_v3",
        run_name=f"full_alberti_v3_s{seed}",
        max_rows=500_000,
        batch=batch,
        micro=micro,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        save_branch_pct=75,
        smooth_ramp=True,
    )
    print("\n=== ALBERTI V3 (WAVE 6 · 500M STRICT) DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_wave5_full(preset: str = "machado", seed: int = 101):
    res = run_wave4_remote.remote(
        preset=preset,
        run_name=f"full_{preset}_s{seed}",
        max_rows=1_888_000,
        batch=128,
        micro=64,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        save_branch_pct=75,
        smooth_ramp=True,
    )
    print(f"\n=== WAVE 5 FULL ({preset}) DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_wave4_full(preset: str = "guillen", seed: int = 101):
    max_rows = 1_500_000 if preset == "diego" else 1_000_000
    res = run_wave4_remote.remote(
        preset=preset,
        run_name=f"full_{preset}_s{seed}",
        max_rows=max_rows,
        batch=64,
        micro=64,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        save_branch_pct=75,
        smooth_ramp=True,
    )
    print(f"\n=== WAVE 4 FULL ({preset}) DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_alberti_v2(seed: int = 101, max_rows: int = 500_000):
    res = run_alberti_v2_remote.remote(seed=seed, max_rows=max_rows, smooth_ramp=True)
    print("\n=== ALBERTI V2 DONE ===\n" + json.dumps(res, indent=2), flush=True)


@app.local_entrypoint()
def run_wave2(seed: int = 101):
    """Launch Wave 2 full Minigolfo contenders in parallel on 2x H200:
      - alberti    : 500M tokens strict (B=32, 8 MoE + 8 dense, NorMuon V4, smooth ramp)
      - aleixandre : 880M tokens Chinchilla MoE (B=64, 14L 32-expert top-2, NorMuon V4, smooth ramp)
    Both strictly <= 3e17 FLOPs (incl. optimizer NS) and evaluated at max_length=1000 FP32.
    """
    h_alberti = train_and_eval_remote.spawn(
        preset="alberti",
        run_name=f"full_alberti_s{seed}",
        max_rows=500_000,
        batch=32,
        micro=32,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        smooth_ramp=True,
        save_branch_pct=75,
    )
    h_aleixandre = train_and_eval_remote.spawn(
        preset="aleixandre",
        run_name=f"full_aleixandre_s{seed}",
        max_rows=928_000,
        batch=64,
        micro=32,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        smooth_ramp=True,
        save_branch_pct=75,
    )
    r_alb = h_alberti.get()
    print("\n=== ALBERTI (500M) DONE ===\n" + json.dumps(r_alb, indent=2), flush=True)
    r_ale = h_aleixandre.get()
    print("\n=== ALEIXANDRE (880M) DONE ===\n" + json.dumps(r_ale, indent=2), flush=True)


@app.local_entrypoint()
def run_top1_push(seed: int = 101):
    """Run salinas 125M (fixed) + full 500M lorca (pure + smooth-ramp) in parallel on 3x H200."""
    h_salinas = train_and_eval_remote.spawn(
        preset="salinas",
        run_name=f"bakeoff_salinas_125m_s{seed}",
        max_rows=125_000,
        seed=seed,
        cuts="100",
        eval_cuts="100",
    )
    h_lorca_pure = train_and_eval_remote.spawn(
        preset="lorca",
        run_name=f"full_lorca_pure_s{seed}",
        max_rows=500_000,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        smooth_ramp=False,
        save_branch_pct=75,
    )
    h_lorca_ramp = train_and_eval_remote.spawn(
        preset="lorca",
        run_name=f"full_lorca_ramp_s{seed}",
        max_rows=500_000,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        smooth_ramp=True,
        save_branch_pct=75,
    )
    res_salinas = h_salinas.get()
    print("\n=== SALINAS 125M DONE ===\n" + json.dumps(res_salinas, indent=2), flush=True)
    res_pure = h_lorca_pure.get()
    print("\n=== LORCA 500M PURE DONE ===\n" + json.dumps(res_pure, indent=2), flush=True)
    res_ramp = h_lorca_ramp.get()
    print("\n=== LORCA 500M RAMP DONE ===\n" + json.dumps(res_ramp, indent=2), flush=True)


@app.local_entrypoint()
def run_full(
    preset: str = "lorca",
    run_name: str = "",
    seed: int = 101,
    smooth_ramp: bool = False,
    save_branch_pct: int = 75,
    branch_from: str = "",
    lr_floor: float = -1.0,
    ema_rate: float = -1.0,
):
    rn = run_name or f"full_{preset}_{'ramp' if smooth_ramp else 'pure'}_s{seed}"
    res = train_and_eval_remote.remote(
        preset=preset,
        run_name=rn,
        max_rows=500_000,
        seed=seed,
        cuts="10,25,50,75,100",
        eval_cuts="10,25,50,75,100",
        smooth_ramp=smooth_ramp,
        save_branch_pct=save_branch_pct,
        branch_from=branch_from,
        lr_floor=(None if lr_floor < 0 else lr_floor),
        ema_rate=(None if ema_rate < 0 else ema_rate),
    )
    print("FULL RUN DONE:", json.dumps(res, indent=2))
