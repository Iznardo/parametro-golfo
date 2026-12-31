"""Self-contained Wave 8 trainer (`alberti-v5`: 4-stream mHC + ><-former + Apical MoE) for Minigolfo <=500k rule."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w8 import MINIGOLFO_CAP, audit_flops_w8
from modeling_w8 import Gen27W8ForCausalLM, build_tokenizer_tables, make_w8_config
from optim_w8 import NorMuonW8Optim

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SEQ_LEN = 1000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
        return tok_path
    tmp = tok_path.with_name(f"tokenizer.{os.getpid()}.tmp")
    urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    if sha256_file(tmp) != TOKENIZER_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError("Tokenizer SHA256 mismatch")
    os.replace(tmp, tok_path)
    return tok_path


def ensure_shard_cache(cache_dir: Path, shard: int = 0):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        return tok_f, lang_f, wiki_f, int(json.loads(ready.read_text(encoding="utf-8"))["num_rows"])

    p = Path(hf_hub_download(DATA_REPO, f"data/train-{shard:05d}-of-00004.parquet", repo_type="dataset", revision=DATA_REV))
    if shard in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[shard]:
        raise ValueError(f"Shard {shard} SHA mismatch")
    avail = set(pq.ParquetFile(p).schema_arrow.names)
    cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
    tbl = pq.read_table(p, columns=cols)
    toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, SEQ_LEN + 1).astype(np.uint16)
    n = toks.shape[0]
    lids = np.zeros(n, dtype=np.int8)
    is_w = np.zeros(n, dtype=np.uint8)
    lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
    if "lang" in cols:
        for idx, l in enumerate(tbl.column("lang").combine_chunks().to_pylist()):
            lids[idx] = lmap.get(str(l).lower(), 0)
    if "source" in cols:
        for idx, src in enumerate(tbl.column("source").combine_chunks().to_pylist()):
            if "wiki" in str(src).lower():
                is_w[idx] = 1
    pid = os.getpid()
    for arr, dst in ((toks, tok_f), (lids, lang_f), (is_w, wiki_f)):
        tmp = dst.with_name(dst.name + f".{pid}.tmp")
        arr.tofile(tmp)
        os.replace(tmp, dst)
    r_tmp = ready.with_name(ready.name + f".{pid}.tmp")
    r_tmp.write_text(json.dumps({"shard": shard, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_shard0_prefix(cache_dir: Path, distinct_rows: int):
    assert distinct_rows <= 500_000
    tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=0)
    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
    return tok_mm, np.array(l_mm[:distinct_rows], dtype=np.int8), np.array(w_mm[:distinct_rows], dtype=np.uint8)


def slice_wrap_2d(mm: np.memmap, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return np.asarray(mm[s0:e0], dtype=np.int64)
    parts = [np.asarray(mm[s0:wrap_rows], dtype=np.int64)]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(np.asarray(mm[0:take], dtype=np.int64))
        rem -= take
    return np.concatenate(parts, axis=0)


def slice_wrap_1d(arr: np.ndarray, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return arr[s0:e0]
    parts = [arr[s0:wrap_rows]]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(arr[0:take])
        rem -= take
    return np.concatenate(parts, axis=0)


def compute_row_weights(lids: np.ndarray, is_w: np.ndarray, lang_alpha: float, byte_lang_beta: float, wiki_boost: float) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array([((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta) for l in idx_to_lang], dtype=np.float32)
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


def load_val_proxy_if_exists(cache_dir: Path) -> dict | None:
    vp = cache_dir / "val_proxy_v1.npz"
    if not vp.is_file():
        return None
    z = np.load(vp)
    return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


@torch.no_grad()
def eval_val_proxy_w8(net: Gen27W8ForCausalLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 16) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = val_bundle["tokens"], val_bundle["lids"], val_bundle["is_wiki"], val_bundle["row_bytes"]
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.no_grad():
            _, tok_nll, _ = net.objective(ids_in, y_tg, use_grouped_mm=True)
        nll_sums[pos:end] = (tok_nll * (y_tg > 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)
    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, float(row_bytes[m].sum()))), 6)
        out["exam_mix"][lang] = round(0.824 * out["wiki"][lang] + 0.176 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def save_hf_checkpoint_w8(net: Gen27W8ForCausalLM, state_dict: dict, tok_path: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    (tmp / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<bos>", "eos_token": "<eos>", "clean_up_tokenization_spaces": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(SCRIPT_DIR / "modeling_w8.py", tmp / "modeling_w8.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_w8.Gen27W8Config",
        "AutoModelForCausalLM": "modeling_w8.Gen27W8ForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: Gen27W8ForCausalLM, ema: dict | None, opt):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None),
        "opt": opt.state_dict(),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net: Gen27W8ForCausalLM, ema: dict | None, opt, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(device))
    opt.load_state_dict(payload["opt"], device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0))


def dropout_schedule(frac: float, epoch2_start: float = 0.56) -> tuple[float, float, float, float]:
    """Epoch-coupled dropout schedule: (lex_drop, engram_drop, resid_drop, routed_drop)."""
    if frac < epoch2_start:
        return 0.08, 0.08, 0.02, 0.02
    if frac < 0.88:
        return 0.13, 0.13, 0.03, 0.04
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    return 0.13 * (1.0 - p) + 0.03 * p, 0.13 * (1.0 - p) + 0.03 * p, 0.03 * (1.0 - p), 0.04 * (1.0 - p)


def main():
    ap = argparse.ArgumentParser(description="Train Wave 8 alberti-v5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/vol/cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--target-pf", type=float, default=295.5, help="Auto-fit steps to exact honest PF <= 300 PF!")
    ap.add_argument("--wrap-rows", type=int, default=500_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--ema-rate", type=float, default=0.0020)
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    tok_path = ensure_tokenizer(args.cache_dir)
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    tok_tables = build_tokenizer_tables(vocab)

    torch.manual_seed(args.seed)
    cfg = make_w8_config(int(tok_tables["morph_vocab_size"]), int(tok_tables["morph_nnz"]))
    net = Gen27W8ForCausalLM(cfg).to(device).train()
    net.load_tokenizer_tables(tok_tables)
    opt = NorMuonW8Optim(net, batch=args.batch, use_ademamix=True)

    # Probe exact honest FLOPs per step -> auto-fit steps to target_pf (<= 296 PF, >1.3% margin!)
    probe = audit_flops_w8(net, opt, batch=args.batch, micro=args.micro, steps=1000, seq_len=SEQ_LEN, device=device, use_ema=True)
    flops_per_step = probe["flops_reported"] / 1000.0
    steps = int((args.target_pf * 1e15) // flops_per_step)
    total_rows = steps * args.batch
    distinct_rows = min(total_rows, int(args.wrap_rows))
    filas_repetidas = max(0, total_rows - distinct_rows)
    epochs = total_rows / float(distinct_rows)

    budget_run = audit_flops_w8(net, opt, batch=args.batch, micro=args.micro, steps=steps, seq_len=SEQ_LEN, device=device, use_ema=True)
    print("BUDGET_W8_RUN:", json.dumps(budget_run), flush=True)
    if not budget_run["within_minigolfo_cap"]:
        raise ValueError(f"Wave 8 exceeds 3e17 cap: {budget_run['flops_reported']}")

    tok_mm, lids, is_wiki = open_shard0_prefix(args.cache_dir, distinct_rows)
    rw_p1 = compute_row_weights(lids, is_wiki, 0.60, 0.50, 1.60)
    rw_p2 = compute_row_weights(lids, is_wiki, 0.90, 0.78, 4.50)
    rw_p3 = compute_row_weights(lids, is_wiki, 0.98, 0.90, 6.20)
    rbw_all = compute_row_weights(lids, is_wiki, 1.0, 0.70, 1.0)
    val_bundle = load_val_proxy_if_exists(args.cache_dir) if args.eval_proxy else None

    ema = {k: v.clone() for k, v in net.state_dict().items()}
    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    epoch2_start = min(0.60, max(0.50, (distinct_rows / float(total_rows)) - 0.03))

    use_compile = (not args.no_compile) and device.startswith("cuda")
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective

    meta = {
        "preset": "alberti_v5",
        "optimizer": "normuon_w8+safe_ademamix",
        "seed": args.seed,
        "batch": args.batch,
        "micro": args.micro,
        "steps": steps,
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": round(epochs, 4),
        "epoch2_drop_start": round(epoch2_start, 4),
        "ema_rate": args.ema_rate,
        "budget_run": budget_run,
        "config": cfg.to_dict(),
    }
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys]
    t0 = time.monotonic()
    last_save = t0

    z_scale_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    lex_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    eng_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    res_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    rt_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, steps):
            step = i + 1
            frac = step / float(steps)
            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            bal_loads_acc = torch.zeros((cfg.num_hidden_layers, cfg.moe_experts), device=device, dtype=torch.float32)
            unw_acc = 0.0

            s_idx, e_idx = i * args.batch, step * args.batch
            tok_np = slice_wrap_2d(tok_mm, s_idx, e_idx, wrap_rows=distinct_rows)
            lid_np = slice_wrap_1d(lids, s_idx, e_idx, wrap_rows=distinct_rows)
            rbw_np = slice_wrap_1d(rbw_all, s_idx, e_idx, wrap_rows=distinct_rows)

            if frac <= 0.60:
                p = frac / 0.60
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) + p * w1).astype(np.float32)
            elif frac <= 0.85:
                p = (frac - 0.60) / 0.25
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w1 + p * w2).astype(np.float32)
            else:
                p = min(1.0, (frac - 0.85) / 0.15)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                w3 = slice_wrap_1d(rw_p3, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w2 + p * w3).astype(np.float32)

            z_scale_t.fill_(1.0 - 0.5 * max(0.0, (frac - 0.60) / 0.40))
            ld, ed, rd, rtd = dropout_schedule(frac, epoch2_start=epoch2_start)
            lex_drop_t.fill_(ld)
            eng_drop_t.fill_(ed)
            res_drop_t.fill_(rd)
            rt_drop_t.fill_(rtd)

            for m0 in range(0, args.batch, args.micro):
                m1 = m0 + args.micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                b_rbw = torch.from_numpy(rbw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                    part, tok_nll, b_loads = obj_fn(
                        b_tok[:, :-1], b_tok[:, 1:],
                        row_weights=b_rw, global_rw_norm=True,
                        z_loss_scale=z_scale_t, router_row_weights=b_rbw,
                        lex_drop=lex_drop_t, engram_drop=eng_drop_t, resid_drop=res_drop_t, routed_drop=rt_drop_t,
                        use_grouped_mm=True,
                    )
                    scaled = part * (args.micro / args.batch)
                scaled.backward()
                loss_acc += scaled.detach()
                bal_loads_acc += b_loads
                rn = tok_nll.mean(dim=-1).cpu().numpy()
                unw_acc += float(rn.mean()) * (args.micro / args.batch)
                for lv, nv in zip(lid_np[m0:m1], rn):
                    lang_sum[int(lv)] += float(nv)
                    lang_cnt[int(lv)] += 1

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            f_i = i / max(1, steps - 1)
            gamma = 0.005 if f_i < 0.85 else (0.005 * (0.90 - f_i) / 0.05 if f_i < 0.90 else 0.0)
            net.apply_router_bias_update(bal_loads_acc, gamma)
            torch._foreach_lerp_(ema_vals, params, max(1.0 / step, args.ema_rate))

            if step <= 3 or step % 100 == 0 or step in cuts or step == steps:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "steps": steps,
                    "tokens": step * args.batch * SEQ_LEN,
                    "loss": round(float(loss_acc), 5),
                    "unw_nll": round(unw_acc, 5),
                    "lang_nll": {l: round(lang_sum[k] / max(1, lang_cnt[k]), 5) for k, l in enumerate(("es", "ca", "gl", "eu"))},
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
                    "drops": [round(ld, 3), round(ed, 3), round(rd, 3), round(rtd, 3)],
                    "sec": round(elapsed, 1),
                    "vram_gib": round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
                }
                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                line = json.dumps(rec)
                print(line, file=stream)
                print(line, flush=True)
                if step < steps and (time.monotonic() - last_save) >= 600.0:
                    save_snapshot(resume_file, step, elapsed, net, ema, opt)
                    last_save = time.monotonic()

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                save_hf_checkpoint_w8(net, ema, tok_path, args.out / ck_name)
                if args.save_raw_ck100 and cuts[step] == 100:
                    save_hf_checkpoint_w8(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                print(f"Saved HF checkpoint {ck_name}", flush=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_sec = elapsed_prev + (time.monotonic() - t0)
    proxy_res = None
    if val_bundle is not None:
        proxy_res = {
            "main": eval_val_proxy_w8(net, ema, val_bundle, device),
            "raw": eval_val_proxy_w8(net, net.state_dict(), val_bundle, device),
        }
        print("PROXY_EVAL:", json.dumps(proxy_res), flush=True)
    if resume_file.is_file():
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    resumen = {
        "preset": "alberti_v5",
        "optimizer": "normuon_w8+safe_ademamix",
        "tokens": total_rows * SEQ_LEN,
        "steps": steps,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": round(epochs, 4),
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round((total_rows * SEQ_LEN) / max(1e-6, total_sec), 1),
        "vram_max_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0, 2),
        "budget_run": budget_run,
        "proxy_eval": proxy_res,
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN_W8:", json.dumps(resumen), flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
