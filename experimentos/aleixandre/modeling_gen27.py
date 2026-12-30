"""Self-contained Hugging Face causal LM for the Generacion del 27 Minigolfo contenders.

Wave 1 presets:
- lorca    : 16L x d=640 dense, GQA 10/5, 1-knot Spline-KAN, 6-branch adaptive output
             (1.0235 BPB pure / 1.0203 BPB smooth-ramp -> #1 at max_length=1000).
- cernuda  : Dense 16L x d=640 (f=2624) for Grouped SOAP.
- salinas  : Hybrid dense/MoE-4 for Grouped SOAP.

Wave 2 presets (combining Lorca + PR #97 fine-grained MoE + PR #100 2-head copy, multi-knot KAN, ROSA):
- alberti    : 500M tokens strict. 16L x d=640, GQA 10/5, 8 dense (f=2432) + 8 MoE layers
               (shared=1280 + 8x640 top-2, aux-loss-free), 5-knot C1 quadratic Spline-KAN,
               Layer-0 causal trigram ROSA reader, 2-head neural pointer (learned per-head
               temp + 32 distance buckets + causal freq + null-key) + 7-branch adaptive output,
               NorMuon V4 (NS=5 dense, NS=3 experts). ~136M tot / ~96.5M act.
- aleixandre : Chinchilla MoE (~880-900M tokens, shards 0+1 strict prefix, Issue #17).
               14L x d=512, GQA 8/2, 14 MoE layers (shared=512 + 32x512 top-2, aux-loss-free),
               full Wave-2 arsenal (5-knot Spline-KAN, ROSA, Canon-A/C, ValRes, U-Net, XSA,
               dual coprime bigrams, 2-head pointer + 7-branch adaptive output), NorMuon V4
               (B=64, NS=3 experts). ~269M tot / ~52.7M act, strict FLOPs+NS <= 2.95e17.

Strictly causal, zero persistent cross-call state, self-contained for lm-eval 0.4.13
(prefix_token_id=1, max_position_embeddings=1000, trust_remote_code=True).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class Gen27Config(PretrainedConfig):
    model_type = "gen27_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 16,
        intermediate_size: int = 2560,
        moe_intermediate_size: int = 0,  # if >0, used as total active FFN width on MoE layers
        head_dim: int = 64,
        num_kv_heads: int = 5,
        # Attention & residual connections
        xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_skips: bool = True,
        intra_doc_mask: bool = True,
        canon_conv: bool = True,
        canon_kernel: int = 4,
        # FFN activation: "splinekan" (1-knot) | "splinekan5" (5-knot C1) | "xielu" | "relu2"
        ffn_act: str = "splinekan",
        # Lexical input memory
        lag2: bool = True,
        dual_bigrams: bool = True,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        pair_dim: int = 64,
        rosa_layer0: bool = False,  # Causal trigram/bigram ROSA reader at layer 0 (0 matmul FLOPs)
        # Output pointer & suffix branches
        pointer: int = 64,
        pointer_heads: int = 1,     # 1 or 2 heads (total dim = pointer)
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_dist_buckets: int = 32,
        pointer_freq_bias: bool = True,
        adaptive_suffix_branches: bool = True,
        suffix_recency_decay: float = 0.0,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Fine-grained MoE
        moe_layers: tuple[int, ...] = (),
        moe_experts: int = 4,
        moe_topk: int = 1,
        moe_shared: bool = True,
        moe_shared_dim: int = 0,    # explicit shared FFN width (0 -> auto)
        moe_expert_dim: int = 0,    # explicit per-expert FFN width (0 -> auto)
        moe_shared_spline: bool = False,  # share 1 spline coeff table across experts per layer (enables fused grouped_mm!)
        moe_bias_balance: bool = True,
        moe_aux_with_bias: bool = False,
        moe_aux_weight: float = 0.001,
        # Standard HF fields
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.head_dim = head_dim
        self.num_attention_heads = hidden_size // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.xsa = xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_skips = unet_skips
        self.intra_doc_mask = intra_doc_mask
        self.canon_conv = canon_conv
        self.canon_kernel = canon_kernel
        self.ffn_act = ffn_act
        self.lag2 = lag2
        self.dual_bigrams = dual_bigrams
        self.dual_pair_p1 = dual_pair_p1
        self.dual_pair_p2 = dual_pair_p2
        self.pair_dim = pair_dim
        self.rosa_layer0 = rosa_layer0
        self.pointer = pointer
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_null_key = pointer_null_key
        self.pointer_dist_buckets = pointer_dist_buckets
        self.pointer_freq_bias = pointer_freq_bias
        self.adaptive_suffix_branches = adaptive_suffix_branches
        self.suffix_recency_decay = suffix_recency_decay
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.moe_layers = tuple(int(x) for x in moe_layers)
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_shared = moe_shared
        self.moe_shared_dim = moe_shared_dim
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_spline = moe_shared_spline
        self.moe_bias_balance = moe_bias_balance
        self.moe_aux_with_bias = moe_aux_with_bias
        self.moe_aux_weight = moe_aux_weight
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_spline_kan(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """C1 quadratic spline per channel:
    - 3 coeffs (1-knot at 0): z * (a + b*relu(z) + c*relu(-z))
    - 7 coeffs (5-knot at 0, +-1.0, +-2.5):
      a*z + b*relu(z)^2 - c*relu(-z)^2
      + d1*relu(z-1)^2 + d2*relu(z-2.5)^2 - e1*relu(-z-1)^2 - e2*relu(-z-2.5)^2
    Exact ReLU^2 at init ([0, 1, 0, ...]), exact C1 continuity everywhere.
    """
    z = x.float()
    if coeff.size(0) == 3:
        a, b, c = coeff.float().unbind(dim=0)
        return (z * (a + b * z.relu() + c * (-z).relu())).to(x.dtype)
    a, b, c, d1, d2, e1, e2 = coeff.float().unbind(dim=0)
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = out + d1 * (z - 1.0).relu().square() + d2 * (z - 2.5).relu().square()
    out = out - e1 * (-z - 1.0).relu().square() - e2 * (-z - 2.5).relu().square()
    return out.to(x.dtype)


def _init_spline_param(h: int, act: str) -> nn.Parameter:
    n_c = 7 if act == "splinekan5" else 3
    init = torch.zeros((n_c, h), dtype=torch.float32)
    init[1] = 1.0  # Exact ReLU^2 at step 0
    return nn.Parameter(init)


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=4, identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class XIELU(nn.Module):
    def __init__(self, alpha_p_init: float = 0.8, alpha_n_init: float = 0.8, beta: float = 0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p_init))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n_init))))
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.alpha_p).to(x.dtype)
        an = F.softplus(self.alpha_n).to(x.dtype)
        pos = ap * x * x + self.beta * x
        neg = an * torch.expm1(x.clamp(min=-10.0, max=0.0)) - an * x + self.beta * x
        return torch.where(x > 0, pos, neg)


class DenseFFN(nn.Module):
    def __init__(self, d: int, h: int, act: str = "splinekan"):
        super().__init__()
        self.act_name = act
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        if act in ("splinekan", "splinekan5"):
            self.spline_coeff = _init_spline_param(h, act)
            self.xielu = None
        elif act == "xielu":
            self.spline_coeff = None
            self.xielu = XIELU()
        else:
            self.spline_coeff = None
            self.xielu = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.up(z)
        if self.spline_coeff is not None:
            h = apply_spline_kan(h, self.spline_coeff)
        elif self.xielu is not None:
            h = self.xielu(h)
        else:
            h = F.relu(h).square()
        return self.down(h)


def _grouped_mm_fn():
    if hasattr(F, "grouped_mm"):
        return F.grouped_mm
    if hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm
    return None


def _moe_dispatch_eager(
    x: torch.Tensor,
    flat_idx: torch.Tensor,
    flat_x: torch.Tensor,
    flat_w: torch.Tensor,
    n_tok: int,
    k: int,
    d: int,
    n_experts: int,
    expand: nn.ModuleList,
    reduce: nn.ModuleList,
    expert_splines: nn.ParameterList | None,
    shared_spline: nn.Parameter | None = None,
):
    load = torch.bincount(flat_idx, minlength=n_experts)
    order = flat_idx.argsort()
    sorted_x = flat_x[order]

    gmm = _grouped_mm_fn()
    if (
        gmm is not None
        and sorted_x.is_cuda
        and sorted_x.dtype == torch.bfloat16
        and expert_splines is None
    ):
        # Single fused CUDA grouped GEMM for all experts (zero Python loop, zero CPU-GPU sync!)
        offs = load.cumsum(0, dtype=torch.int32)
        w_up = torch.stack([m.weight for m in expand], dim=0).to(sorted_x.dtype)  # [E, H, D]
        w_dn = torch.stack([m.weight for m in reduce], dim=0).to(sorted_x.dtype)  # [E, D, H]
        h_mid = gmm(sorted_x, w_up.transpose(-1, -2), offs=offs)
        if shared_spline is not None:
            h_mid = apply_spline_kan(h_mid, shared_spline).to(sorted_x.dtype)
        else:
            h_mid = F.relu(h_mid).square().to(sorted_x.dtype)
        sorted_y = gmm(h_mid, w_dn.transpose(-1, -2), offs=offs).to(sorted_x.dtype)
    else:
        chunks = sorted_x.split(load.tolist())
        outs = []
        for ei, (t_c, up_m, dn_m) in enumerate(zip(chunks, expand, reduce)):
            if t_c.numel() == 0:
                outs.append(t_c.new_empty((0, d)))
            else:
                h_mid = up_m(t_c)
                if expert_splines is not None:
                    h_mid = apply_spline_kan(h_mid, expert_splines[ei])
                elif shared_spline is not None:
                    h_mid = apply_spline_kan(h_mid, shared_spline)
                else:
                    h_mid = F.relu(h_mid).square()
                outs.append(dn_m(h_mid))
        sorted_y = torch.cat(outs, dim=0)

    unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
    weighted = unsorted * flat_w[:, None]
    out = weighted.view(n_tok, k, d).sum(dim=1) if k > 1 else weighted
    return out, load


# Keep only the dynamic split/dispatch eager so torch.compile compiles 90%+ of the MoE model!
if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _moe_dispatch_eager = torch.compiler.disable(_moe_dispatch_eager)


class Gen27Block(nn.Module):
    def __init__(self, c: Gen27Config, layer_idx: int):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.d = d
        self.head_dim = c.head_dim
        self.heads = d // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0

        self.xsa = c.xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.qkv = nn.Linear(d, d + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        self.canon_a = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None

        self.is_moe = layer_idx in set(c.moe_layers)
        self.moe_topk = c.moe_topk
        self.moe_experts = c.moe_experts
        self.moe_shared = c.moe_shared
        self.moe_bias_balance = c.moe_bias_balance
        self.moe_aux_with_bias = c.moe_aux_with_bias
        self.ffn_act = c.ffn_act

        if self.is_moe:
            if c.moe_expert_dim > 0:
                exp_h = c.moe_expert_dim
                sh_h = c.moe_shared_dim if c.moe_shared_dim > 0 else exp_h
            else:
                h_eff = c.moe_intermediate_size if c.moe_intermediate_size > 0 else h
                live = c.moe_topk + (1 if c.moe_shared else 0)
                assert h_eff % live == 0, f"moe width {h_eff} must be divisible by live={live}"
                exp_h = h_eff // live
                sh_h = exp_h
            self.router = nn.Linear(d, c.moe_experts, bias=False)
            if c.moe_bias_balance:
                self.register_buffer("router_bias", torch.zeros(c.moe_experts))
            self.expand = nn.ModuleList(nn.Linear(d, exp_h, bias=False) for _ in range(c.moe_experts))
            self.reduce = nn.ModuleList(nn.Linear(exp_h, d, bias=False) for _ in range(c.moe_experts))
            if c.ffn_act in ("splinekan", "splinekan5"):
                if c.moe_shared_spline:
                    self.expert_splines = None
                    self.moe_spline_coeff = _init_spline_param(exp_h, c.ffn_act)
                else:
                    self.expert_splines = nn.ParameterList(
                        _init_spline_param(exp_h, c.ffn_act) for _ in range(c.moe_experts)
                    )
                    self.moe_spline_coeff = None
            else:
                self.expert_splines = None
                self.moe_spline_coeff = None
            self.shared_ffn = DenseFFN(d, sh_h, c.ffn_act) if c.moe_shared else None
            self.ffn = None
        else:
            self.router = None
            self.shared_ffn = None
            self.expert_splines = None
            self.moe_spline_coeff = None
            self.ffn = DenseFFN(d, h, c.ffn_act)

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ):
        b, t, d = z.shape
        qkv = self.qkv(z)
        q, k, v = qkv.split([d, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.xsa:
            u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, d)), v0_out

    def _route_moe(self, z: torch.Tensor):
        x = z.flatten(0, 1)
        n_tok = x.size(0)
        scores = self.router(x).float()
        sel_scores = scores + self.router_bias if self.moe_bias_balance else scores
        k = self.moe_topk

        if k == 1:
            _, idx = sel_scores.max(-1)
            raw_val = scores.gather(-1, idx[:, None]).squeeze(-1)
            flat_idx = idx
            flat_x = x
            flat_w = (2.0 * raw_val.sigmoid()).to(x.dtype)
        else:
            _, top_idx = sel_scores.topk(k, dim=-1)
            raw_top = scores.gather(-1, top_idx)
            # Sigmoid normalized top-k gating (DeepSeek-V3 / GLM-4-MoE style)
            raw_sig = raw_top.sigmoid()
            top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            flat_x = x.repeat_interleave(k, dim=0)
            flat_w = top_w.reshape(-1)

        out, load = _moe_dispatch_eager(
            x,
            flat_idx,
            flat_x,
            flat_w,
            n_tok,
            k,
            self.d,
            self.moe_experts,
            self.expand,
            self.reduce,
            self.expert_splines,
            self.moe_spline_coeff,
        )

        if self.moe_bias_balance and self.training:
            self._last_load = load.detach()
        if (not self.moe_bias_balance) or self.moe_aux_with_bias:
            balance = (
                scores.softmax(-1).mean(0)
                * (self.moe_experts * load.float() / max(1, flat_idx.numel()))
            ).sum()
        else:
            balance = x.new_zeros((), dtype=torch.float32)
        return out.view_as(z), balance

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)
        x = x + a_out

        zn = rms_norm(x)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        if self.router is None:
            return x + self.ffn(zn), v0_out, x.new_zeros((), dtype=torch.float32)
        out = self.shared_ffn(zn) if self.shared_ffn is not None else 0.0
        extra, bal = self._route_moe(zn)
        return x + out + extra, v0_out, bal


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


class Gen27ForCausalLM(PreTrainedModel):
    config_class = Gen27Config
    _supports_sdpa = True

    def __init__(self, config: Gen27Config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None
        self.layers = nn.ModuleList(Gen27Block(c, i) for i in range(c.num_hidden_layers))
        self.head = nn.Linear(d, c.vocab_size, bias=False)

        assert c.pointer % c.pointer_heads == 0
        self.ptr_heads = c.pointer_heads
        self.ptr_head_dim = c.pointer // c.pointer_heads
        self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
        if self.ptr_heads > 1:
            self.ptr_log_temp = nn.Parameter(torch.zeros(self.ptr_heads))
        else:
            self.ptr_log_temp = None

        # Output branch router: [gen, ptr_0..ptr_{H-1}, suf_1..suf_4] (or 1+H+1 if fixed suffix)
        n_suf = 4 if c.adaptive_suffix_branches else 1
        n_branches = 1 + self.ptr_heads + n_suf
        self.gate = nn.Linear(d, n_branches, bias=False)

        if c.unet_skips:
            self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))

        if c.dual_bigrams:
            half_pd = c.pair_dim // 2
            self.pairs_a = nn.Embedding(c.dual_pair_p1, half_pd)
            self.pairs_b = nn.Embedding(c.dual_pair_p2, c.pair_dim - half_pd)
            self.lexproj = nn.Linear(c.pair_dim, d, bias=False)
            self.lexgate_a = nn.Linear(d, 1, bias=False)
            self.lexgate_b = nn.Linear(d, 1, bias=False)

        if c.rosa_layer0:
            # Zero-matmul Layer-0 causal trigram/bigram ROSA reader injected into residual
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_scale = None
            self.rosa_gate = None

        if c.pointer_dist_buckets > 0:
            shape = (self.ptr_heads, c.pointer_dist_buckets) if self.ptr_heads > 1 else (c.pointer_dist_buckets,)
            self.ptr_dist_bias = nn.Parameter(torch.zeros(shape))
        else:
            self.ptr_dist_bias = None

        if c.pointer_freq_bias:
            shape = (self.ptr_heads,) if self.ptr_heads > 1 else ()
            self.ptr_freq_scale = nn.Parameter(torch.zeros(shape))
        else:
            self.ptr_freq_scale = None

        if c.adaptive_suffix_branches and c.suffix_recency_decay > 0.0:
            init_dec = math.log(math.expm1(c.suffix_recency_decay))
            self.suf_recency = nn.Parameter(torch.full((4,), init_dec))
        else:
            self.suf_recency = None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Non-persistent buffers so safetensors contains only learned parameters (plus tiny MoE router_bias)
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        if c.pointer_dist_buckets > 0:
            self.register_buffer(
                "dist_buckets",
                _build_log_dist_buckets(max_len, c.pointer_dist_buckets),
                persistent=False,
            )

        init_b = [0.0] + [-2.0] * self.ptr_heads
        init_b += ([-3.2, -2.6, -2.2, -1.8] if c.adaptive_suffix_branches else [-2.0])
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def get_input_embeddings(self):
        return self.tokens

    def set_input_embeddings(self, value):
        self.tokens = value

    def get_output_embeddings(self):
        return self.head

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if c.dual_bigrams:
            nn.init.zeros_(self.lexgate_a.weight)
            nn.init.zeros_(self.lexgate_b.weight)
        if self.rosa_scale is not None:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        if self.ptr_dist_bias is not None:
            nn.init.zeros_(self.ptr_dist_bias)
        if self.ptr_freq_scale is not None:
            nn.init.zeros_(self.ptr_freq_scale)
        if self.ptr_log_temp is not None:
            nn.init.zeros_(self.ptr_log_temp)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            if layer.ffn is not None:
                nn.init.normal_(layer.ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn is not None:
                nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.is_moe:
                for m in layer.reduce:
                    nn.init.normal_(m.weight, 0.0, res_std)

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.001):
        if gamma <= 0.0:
            return
        for layer in self.layers:
            if layer.is_moe and layer.moe_bias_balance and hasattr(layer, "_last_load"):
                load = layer._last_load.float()
                expected = load.mean()
                layer.router_bias.add_(gamma * torch.sign(expected - load))

    def _causal_suffix_masks(self, ids: torch.Tensor, allowed: torch.Tensor):
        t = ids.size(1)
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        m1 = (ids[:, :, None] == ids[:, None, :]) & strict_prev

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(m1) & same_prev_doc
        m3 = m2 & shift_diag(m2) & same_prev_doc
        m4 = m3 & shift_diag(m3) & same_prev_doc
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return m1, m2, m3, m4, cont_toks

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        cont_toks: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-matmul Layer-0 causal ROSA reader (trigram match, fallback to bigram).

        Selects the MOST RECENT earlier same-doc position j < t matching the 3-gram
        (or 2-gram fallback) ending at t, and injects the embedding of ids[j+1] (<= t!).
        """
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        # Prefer trigram match (weighted > t) over bigram match, breaking ties by most recent j
        prio = m3.long() * ((t + 2) + pos_idx) + m2.long() * pos_idx
        best_val, best_j = prio.max(dim=-1)  # [B, T]
        has_rosa = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
        pred_tok = cont_toks.gather(-1, best_j)
        rosa_emb = rms_norm(self.tokens(pred_tok))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _suffix_continuations_per_order(
        self, m1: torch.Tensor, m2: torch.Tensor, m3: torch.Tensor, m4: torch.Tensor, t: int, device: torch.device
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if self.suf_recency is not None:
            pos = torch.arange(t, device=device, dtype=torch.float32)
            dist = (pos[:, None] - pos[None, :]).clamp_min(0.0) / float(max(1, t))
            decays = F.softplus(self.suf_recency.float())

        weights_list: list[torch.Tensor] = []
        has_match_list: list[torch.Tensor] = []
        for idx_k, mk in enumerate((m1, m2, m3, m4)):
            wk = mk.float()
            if self.suf_recency is not None:
                wk = wk * torch.exp(-decays[idx_k] * dist)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            weights_list.append(wk)
            has_match_list.append(has_k)
        return weights_list, has_match_list

    def distributions(self, ids: torch.Tensor, aux: bool = False):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id

        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        m1, m2, m3, m4, cont_toks = self._causal_suffix_masks(ids, allowed)

        x = rms_norm(self.tokens(ids))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        if c.dual_bigrams:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            u_idx = (65599 * ids + prev1) % c.dual_pair_p1
            v_idx = (32771 * prev1 + ids) % c.dual_pair_p2
            ea = rms_norm(self.pairs_a(u_idx)) * torch.sigmoid(self.lexgate_a(x) - 1.5)
            eb = rms_norm(self.pairs_b(v_idx)) * torch.sigmoid(self.lexgate_b(x) - 1.5)
            x = x + self.lexproj(torch.cat((ea, eb), dim=-1))

        if self.rosa_scale is not None:
            x = self._rosa_layer0_inject(ids, x, m2, m3, cont_toks)

        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []

        for idx_l, layer in enumerate(self.layers):
            if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]
            h, v0, bl = layer(h, start, cos, sin, v0, attn_mask, doc)
            if c.unet_skips and idx_l < half_l:
                enc_skips.append(h)
            if layer.is_moe:
                balance = balance + bl
                n_moe += 1

        x = rms_norm(h)

        # Neural copy pointer (1 or 2 heads, strictly causal, reset across <eos>)
        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * (ids != eos).unsqueeze(-1).to(pcurr.dtype)

        tok_freq = None
        if self.ptr_freq_scale is not None:
            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())  # [B, T]

        copy_list: list[torch.Tensor] = []
        null_list: list[torch.Tensor | None] = []
        if self.ptr_heads == 1:
            score = (rms_norm(pq) @ rms_norm(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.pointer))
            if self.ptr_dist_bias is not None:
                score = score + self.ptr_dist_bias[self.dist_buckets[:t, :t]].float().unsqueeze(0)
            if tok_freq is not None:
                score = score + self.ptr_freq_scale.float() * tok_freq.unsqueeze(1)
            score = score.masked_fill(~allowed, float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
                full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
                copy_list.append(full_copy[..., :-1])
                null_list.append(full_copy[..., -1])
            else:
                copy_list.append(score.softmax(-1))
                null_list.append(None)
        else:
            pq_h = pq.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)      # [B, H, T, Dh]
            pk_h = pkey.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)    # [B, H, T, Dh]
            temps = (c.pointer_scale / math.sqrt(self.ptr_head_dim)) * torch.exp(
                self.ptr_log_temp.float().clamp(-2.0, 2.0)
            )
            scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
            if self.ptr_dist_bias is not None:
                # ptr_dist_bias: [H, Bkts], dist_buckets: [T, T] -> [1, H, T, T]
                scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
            if tok_freq is not None:
                scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]
            scores_h = scores_h.masked_fill(~allowed.unsqueeze(1), float("-inf"))
            for hi in range(self.ptr_heads):
                sc = scores_h[:, hi]
                if c.pointer_null_key:
                    null_col = torch.zeros((b, t, 1), device=sc.device, dtype=torch.float32)
                    fc = torch.cat([sc, null_col], dim=-1).softmax(-1)
                    copy_list.append(fc[..., :-1])
                    null_list.append(fc[..., -1])
                else:
                    copy_list.append(sc.softmax(-1))
                    null_list.append(None)

        logits = self.head(x).float()
        if c.logit_calib:
            logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        r_logits = self.gate(x).float() + self.router_bias_init
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)

        if c.adaptive_suffix_branches:
            w_list, has_list = self._suffix_continuations_per_order(m1, m2, m3, m4, t, ids.device)
            branch_mask = torch.stack([no_mask] * (1 + self.ptr_heads) + [~hk for hk in has_list], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)
            suffix_pkg = (w_list, cont_toks)
        else:
            w = m1.float() + 7.0 * m2.float() + 56.0 * m3.float() + 448.0 * m4.float()
            denom = w.sum(dim=-1, keepdim=True)
            has_match = denom.squeeze(-1) > 0.0
            cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1e-12), torch.zeros_like(w))
            branch_mask = torch.stack([no_mask] * (1 + self.ptr_heads) + [~has_match], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)
            suffix_pkg = ([cont_w], cont_toks)

        if aux:
            return logits, copy_list, mix_probs, null_list, suffix_pkg, balance / max(1, n_moe)
        return logits, copy_list, mix_probs, null_list, suffix_pkg

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
    ):
        logits, copy_list, mix_probs, null_list, suffix_pkg, balance = self.distributions(ids, aux=True)
        w_list, cont_toks = suffix_pkg
        log_z = logits.logsumexp(-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm
            p_non_gen = p_non_gen + w_h * (cpy * id_eq).sum(-1)

        suf_off = 1 + self.ptr_heads
        for idx_k, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., suf_off + idx_k] * (wk * cont_eq).sum(-1)

        log_p_gen = w_gen.clamp_min(1e-30).log() - ce
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if row_weights is not None:
            rw = row_weights.float()
            main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if (
            self.config.moe_layers
            and (self.config.moe_aux_with_bias or not self.config.moe_bias_balance)
            and self.config.moe_aux_weight > 0.0
        ):
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + self.config.z_loss_weight * log_z.square().mean()
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        logits, copy_list, mix_probs, null_list, suffix_pkg = self.distributions(input_ids, aux=False)
        w_list, cont_toks = suffix_pkg
        t = input_ids.size(1)

        w_gen = mix_probs[..., 0:1]
        cpy_w_total = None
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm.unsqueeze(-1)
            term = w_h * cpy
            cpy_w_total = term if cpy_w_total is None else (cpy_w_total + term)

        probs = w_gen * logits.softmax(-1)
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_w_total)

        suf_off = 1 + self.ptr_heads
        suf_w_total = mix_probs[..., suf_off : suf_off + 1] * w_list[0]
        for idx_k in range(1, len(w_list)):
            suf_w_total = suf_w_total + mix_probs[..., suf_off + idx_k : suf_off + idx_k + 1] * w_list[idx_k]
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), suf_w_total)

        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


Gen27Config.register_for_auto_class()
Gen27ForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_preset_config(name: str) -> Gen27Config:
    """Presets for Generacion del 27 Minigolfo contenders (Wave 1 & Wave 2)."""
    name = name.lower()
    if name == "lorca":
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2560,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_heads=1,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(),
        )
    if name == "cernuda":
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2624,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_heads=1,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(),
        )
    if name == "salinas":
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2560,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_heads=1,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(1, 3, 5, 7, 9, 11, 13, 15),
            moe_experts=4,
            moe_topk=1,
            moe_shared=True,
            moe_bias_balance=True,
        )
    if name == "alberti":
        # Wave 2 · 500M tokens strict (0 rule risk):
        # 16L x d=640, 8 dense (f=2432) + 8 MoE (shared=1280 + 8x640 top-2, aux-loss-free),
        # 5-knot C1 Spline-KAN, Layer-0 ROSA trigram reader, 2-head pointer + 7-branch output.
        # ~136.4M total / ~96.9M active -> strictly <= 2.95e17 FLOPs (incl. NorMuon NS-3 experts!)
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2432,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan5",
            rosa_layer0=True,
            pointer=64,
            pointer_heads=2,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            suffix_recency_decay=0.5,
            moe_layers=(1, 3, 5, 7, 9, 11, 13, 15),
            moe_experts=8,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=1280,
            moe_expert_dim=640,
            moe_bias_balance=True,
        )
    if name == "alberti_v2":
        # Wave 3 · 500M tokens strict (upgraded alberti + PR #108 findings):
        # 16L x d=640, GQA 10/5, ALL 16 layers MoE (shared=1152 + 16x576 top-2),
        # dual router balancing (bias gamma=0.01 freeze 90% + aux_loss=0.01),
        # 5-knot C1 Spline-KAN (shared across experts -> fused CUDA grouped_mm),
        # Layer-0 ROSA trigram reader, 4-head neural pointer (4x32=128) + 9-branch adaptive output.
        # ~257.9M total / ~92.7M active -> strictly <= 2.97e17 FLOPs at B=40 (12,500 steps)!
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2304,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan5",
            rosa_layer0=True,
            pointer=128,
            pointer_heads=4,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(16)),
            moe_experts=16,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=1152,
            moe_expert_dim=576,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.01,
        )
    if name == "aleixandre":
        # Wave 2 · Chinchilla MoE (~928M tokens, shards 0+1 strict prefix, max_length=1000):
        # 14L x d=512, GQA 8/2, ALL 14 layers MoE (shared=512 + 32x512 top-2, aux-loss-free),
        # moe_shared_spline=True enables fused CUDA grouped_mm (~6x faster on H200!).
        # ~273M total / ~52.7M active -> strict FLOPs+NS <= 2.97e17!
        return Gen27Config(
            hidden_size=512,
            num_hidden_layers=14,
            intermediate_size=1536,
            head_dim=64,
            num_kv_heads=2,
            ffn_act="splinekan5",
            rosa_layer0=True,
            pointer=64,
            pointer_heads=2,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(14)),
            moe_experts=32,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=512,
            moe_expert_dim=512,
            moe_shared_spline=True,
            moe_bias_balance=True,
        )
    raise ValueError(f"Unknown Gen-27 preset: {name!r}.")
