"""Strict PR #149 integrity, causality, HF reload, and 100% honest FLOPs audit for Wave 8 (`alberti-v5`)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w8 import MINIGOLFO_CAP, audit_flops_w8
from modeling_w8 import Gen27W8Config, Gen27W8ForCausalLM, build_tokenizer_tables, make_w8_config
from optim_w8 import NorMuonW8Optim


def _make_synth_vocab(v: int = 256) -> dict[str, int]:
    vocab = {"<bos>": 0, "<eos>": 1}
    words = ["hola", "Hola", "casa", "casas", "niño", "Niño", "árbol", "Árbol", "es", "en", "de", "la", "el", "ción", "mente"]
    for i in range(2, v):
        vocab[f"{words[(i - 2) % len(words)]}{i}"] = i
    return vocab


def test_pr149():
    print("=== Wave 8 (`alberti-v5`) Integrity + PR #149 Audit ===", flush=True)
    tables = build_tokenizer_tables(_make_synth_vocab(256))
    cfg = Gen27W8Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        layer_widths=[128, 96, 96, 128],
        attn_dim=96,
        head_dim=32,
        num_kv_heads=1,
        mhc_streams=4,
        mhc_sinkhorn_iters=6,
        moe_experts=8,
        layer_moe_topk=[1, 2, 2, 3],
        layer_moe_expert_dim=[48, 64, 64, 80],
        layer_moe_shared_dim=[96, 112, 112, 144],
        readout_layers=(1, 2),
        backout_layer=2,
        value_embeds=1,
        lex_tables=10,
        lex_buckets=512,
        lex_dim=16,
        lex_ple_rank=16,
        engram_layers=(1, 2),
        engram_post=True,
        engram_tables=6,
        engram_buckets=256,
        engram_dim=8,
        morph_dim=16,
        morph_vocab_size=int(tables["morph_vocab_size"]),
        morph_nnz=int(tables["morph_nnz"]),
        mos_rank=16,
        delta_dim=32,
        delta_heads=2,
        pointer_dim=32,
        pointer_heads=4,
        max_position_embeddings=64,
    )
    torch.manual_seed(42)
    net = Gen27W8ForCausalLM(cfg)
    net.load_tokenizer_tables(tables)
    with torch.no_grad():
        for p in net.parameters():
            if p.abs().max().item() < 1e-6:
                p.normal_(0.0, 0.2)
    net.eval()

    seq_a = torch.randint(2, 256, (2, 32))
    seq_b = seq_a.clone()
    seq_b[:, 18:] = torch.randint(2, 256, (2, 14))
    with torch.no_grad():
        la, lb = net(seq_a).logits, net(seq_b).logits
    assert (la[:, :18] - lb[:, :18]).abs().max().item() < 1e-5
    print(f"  [PASS] Future causality:    {(la[:, :18] - lb[:, :18]).abs().max().item():.2e}", flush=True)

    pat = torch.tensor([10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20], dtype=torch.long)
    adv_a = torch.cat([pat, torch.tensor([1]), pat, torch.tensor([60, 70, 80, 90, 10, 20, 30])]).unsqueeze(0)
    adv_b = adv_a.clone()
    adv_b[0, :12] = torch.tensor([99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88])
    with torch.no_grad():
        aa, ab = net(adv_a).logits, net(adv_b).logits
    assert (aa[:, 12:] - ab[:, 12:]).abs().max().item() < 1e-5
    print(f"  [PASS] Adversarial <eos>:   {(aa[:, 12:] - ab[:, 12:]).abs().max().item():.2e}", flush=True)

    bin_x = torch.randint(2, 256, (4, 32))
    with torch.no_grad():
        o4, o1 = net(bin_x).logits, net(bin_x[:1]).logits
    assert (o4[:1] - o1).abs().max().item() < 1e-5
    assert o4.logsumexp(-1).abs().max().item() < 1e-5
    print(f"  [PASS] Batch indep / lse:   {(o4[:1] - o1).abs().max().item():.2e} / {o4.logsumexp(-1).abs().max().item():.2e}", flush=True)

    y_tg = torch.randint(2, 256, (2, 32))
    with torch.no_grad():
        _, tok_nll, _ = net.objective(seq_a, y_tg, use_grouped_mm=False)
        nll_fwd = -la.gather(-1, y_tg.unsqueeze(-1)).squeeze(-1)
    assert (tok_nll - nll_fwd).abs().max().item() < 1e-5
    print(f"  [PASS] objective==forward:  {(tok_nll - nll_fwd).abs().max().item():.2e}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        net.save_pretrained(td_p, safe_serialization=True)
        (td_p / "modeling_w8.py").write_text((SCRIPT_DIR / "modeling_w8.py").read_text(encoding="utf-8"), encoding="utf-8")
        cdict = json.loads((td_p / "config.json").read_text(encoding="utf-8"))
        cdict["auto_map"] = {"AutoConfig": "modeling_w8.Gen27W8Config", "AutoModelForCausalLM": "modeling_w8.Gen27W8ForCausalLM"}
        (td_p / "config.json").write_text(json.dumps(cdict, indent=2) + "\n", encoding="utf-8")
        reloaded = AutoModelForCausalLM.from_pretrained(td_p, trust_remote_code=True).eval()
        with torch.no_grad():
            lr = reloaded(seq_a).logits
        assert (la - lr).abs().max().item() < 1e-6
    print(f"  [PASS] HF save/reload:      {(la - lr).abs().max().item():.2e}", flush=True)

    net.train()
    opt = NorMuonW8Optim(net, batch=4, use_ademamix=True)
    for si in range(3):
        net.zero_grad(set_to_none=True)
        loss, _, bl = net.objective(
            seq_a, y_tg, row_weights=torch.tensor([0.8, 1.2]), router_row_weights=torch.tensor([0.8, 1.2]),
            z_loss_scale=torch.tensor(0.9), lex_drop=torch.tensor(0.10), engram_drop=torch.tensor(0.10),
            resid_drop=torch.tensor(0.03), routed_drop=torch.tensor(0.04), use_grouped_mm=False,
        )
        assert torch.isfinite(loss)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(si, 10)
        net.apply_router_bias_update(bl, 0.005)
    print(f"  [PASS] 3 train steps finite (loss={loss.item():.4f}, grad={gn.item():.4f})", flush=True)


def test_full_scale_flops():
    print("\n=== Full-Scale 100% Honest FLOPs Audit (`alberti-v5`, target=295.5 PF, B=64) ===", flush=True)
    tok_p = Path("/vol/cache/tokenizer.json")
    tables = build_tokenizer_tables(json.loads(tok_p.read_text(encoding="utf-8"))["model"]["vocab"]) if tok_p.is_file() else None
    m_v = int(tables["morph_vocab_size"]) if tables else 20334
    m_n = int(tables["morph_nnz"]) if tables else 249261
    cfg = make_w8_config(m_v, m_n)
    net = Gen27W8ForCausalLM(cfg)
    if tables:
        net.load_tokenizer_tables(tables)
    opt = NorMuonW8Optim(net, batch=64, use_ademamix=True)
    probe = audit_flops_w8(net, opt, batch=64, micro=32, steps=1000, seq_len=1000, device="cpu", use_ema=True)
    steps = int((295.5e15) // (probe["flops_reported"] / 1000.0))
    res = audit_flops_w8(net, opt, batch=64, micro=32, steps=steps, seq_len=1000, device="cpu", use_ema=True)
    p, bd = res["parametros"], res["breakdown"]
    print(
        f"  [alberti-v5] tokens={res['tokens']/1e6:.2f}M ({res['tokens']/500e6:.3f} ep) | steps={steps} x B=64\n"
        f"    N_tot={p['totales']/1e6:.2f}M | N_act={p['activos']/1e6:.2f}M\n"
        f"    6*N_act*D      = {res['flops_6nd_active']/1e15:.2f} PF\n"
        f"    Extended causal= {res['flops_extended_causal']/1e15:.2f} PF "
        f"(model+attn={bd['model_and_attn']/1e15:.2f}, canon={bd['canon_6n']/1e15:.2f}, "
        f"rosa={bd['rosa_reserve']/1e15:.2f}, opt={bd['optimizer']/1e15:.2f}, ema={bd['ema']/1e15:.2f})\n"
        f"    REPORTED       = {res['flops_reported']/1e15:.2f} PF | margin={res['margin_pct']:+.2f}% | within_cap={res['within_minigolfo_cap']}",
        flush=True,
    )
    assert res["within_minigolfo_cap"]


if __name__ == "__main__":
    test_pr149()
    test_full_scale_flops()
    print("\nALL WAVE 8 INTEGRITY & HONEST FLOPS CHECKS PASSED!", flush=True)
