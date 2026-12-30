"""Self-contained Hugging Face causal LM for the Generacion del 27 Minigolfo contenders.

Architectures supported via Gen27Config:
- lorca   : 16L x d=640 dense, GQA 10/5, per-channel C1 Spline-KAN, Canon-A/C (k=4),
            Value Residual v0, U-Net skips, XSA + Gated Attention, untied embeddings,
            dual coprime bigrams (65521x32 + 65519x32), adaptive 6-branch output mixture
            (gen / neural pointer with log-distance + causal freq + null-key / 1..4-gram
            causal suffix continuation), intra-doc <eos> masking.
- cernuda : Same dense frontier backbone sized for Grouped Two-Sided SOAP + WSD 1-sqrt->0
            (reinvesting optimizer FLOP savings into wider FFN / capacity).
- salinas : 16L x d=640 hybrid dense/MoE (8 dense + 8 fine-grained MoE layers with shared
            expert + 4 routed top-1 experts, aux-loss-free bias balancing, per-channel
            Spline-KAN), designed for Grouped SOAP on all experts.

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
        # FFN activation: "splinekan" | "xielu" | "relu2"
        ffn_act: str = "splinekan",
        # Lexical input memory
        lag2: bool = True,
        dual_bigrams: bool = True,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        pair_dim: int = 64,
        # Output pointer & suffix branches
        pointer: int = 64,
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_dist_buckets: int = 32,
        pointer_freq_bias: bool = True,
        adaptive_suffix_branches: bool = True,  # 6-branch: gen, pointer, suf1, suf2, suf3, suf4
        suffix_recency_decay: float = 0.0,      # optional learned recency per suffix order
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Optional fine-grained MoE (Salinas)
        moe_layers: tuple[int, ...] = (),
        moe_experts: int = 4,
        moe_topk: int = 1,
        moe_shared: bool = True,
        moe_bias_balance: bool = True,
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
        self.pointer = pointer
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
        self.moe_bias_balance = moe_bias_balance
        self.moe_aux_weight = moe_aux_weight
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_spline_kan(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """C1 quadratic spline per channel: z * (a + b * relu(z) + c * relu(-z)).

    Initialized to [0, 1, 0], which equals exact ReLU^2 at step 0 and generalizes
    linear skip, asymmetric negative slope, and per-channel quadratic gating.
    """
    a, b, c = coeff.float().unbind(dim=0)
    z = x.float()
    return (z * (a + b * z.relu() + c * (-z).relu())).to(x.dtype)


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
        if act == "splinekan":
            init = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)[:, None].repeat(1, h)
            self.spline_coeff = nn.Parameter(init)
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
        self.ffn_act = c.ffn_act

        if self.is_moe:
            live = c.moe_topk + (1 if c.moe_shared else 0)
            assert h % live == 0, f"intermediate_size={h} must be divisible by live={live}"
            sub_h = h // live
            self.router = nn.Linear(d, c.moe_experts, bias=False)
            if c.moe_bias_balance:
                self.register_buffer("router_bias", torch.zeros(c.moe_experts))
            self.expand = nn.ModuleList(nn.Linear(d, sub_h, bias=False) for _ in range(c.moe_experts))
            self.reduce = nn.ModuleList(nn.Linear(sub_h, d, bias=False) for _ in range(c.moe_experts))
            if c.ffn_act == "splinekan":
                init = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)[:, None].repeat(1, sub_h)
                self.expert_splines = nn.ParameterList(
                    nn.Parameter(init.clone()) for _ in range(c.moe_experts)
                )
            else:
                self.expert_splines = None
            self.shared_ffn = DenseFFN(d, sub_h, c.ffn_act) if c.moe_shared else None
            self.ffn = None
        else:
            self.router = None
            self.shared_ffn = None
            self.expert_splines = None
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
            top_w = (k * raw_top.softmax(-1)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            flat_x = x.repeat_interleave(k, dim=0)
            flat_w = top_w.reshape(-1)

        load = torch.bincount(flat_idx, minlength=self.moe_experts)
        order = flat_idx.argsort()
        sorted_x = flat_x[order]
        chunks = sorted_x.split(load.tolist())
        outs = []
        for ei, (t_c, up_m, dn_m) in enumerate(zip(chunks, self.expand, self.reduce)):
            if t_c.numel() == 0:
                outs.append(t_c.new_empty((0, self.d)))
            else:
                h_mid = up_m(t_c)
                if self.expert_splines is not None:
                    h_mid = apply_spline_kan(h_mid, self.expert_splines[ei])
                else:
                    h_mid = F.relu(h_mid).square()
                outs.append(dn_m(h_mid))
        sorted_y = torch.cat(outs, dim=0)

        unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
        weighted = unsorted * flat_w[:, None]
        out = weighted.view(n_tok, k, self.d).sum(dim=1) if k > 1 else weighted

        if self.moe_bias_balance:
            balance = x.new_zeros((), dtype=torch.float32)
            if self.training:
                self._last_load = load.detach()
        else:
            balance = (
                scores.softmax(-1).mean(0)
                * (self.moe_experts * load.float() / max(1, flat_idx.numel()))
            ).sum()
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
    """Deterministic causal relative distance bucket table [T, T] in 0..num_buckets-1.

    Exact buckets for distances 0..7, then log-spaced buckets up to max_len-1.
    """
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    # Map dist >= exact smoothly onto [exact, num_buckets - 1]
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
        self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)

        # Output branch router:
        #   adaptive_suffix_branches=True  -> 6 branches: [gen, pointer, suf1, suf2, suf3, suf4]
        #   adaptive_suffix_branches=False -> 3 branches: [gen, pointer, suf_fixed]
        n_branches = 6 if c.adaptive_suffix_branches else 3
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

        if c.pointer_dist_buckets > 0:
            self.ptr_dist_bias = nn.Parameter(torch.zeros(c.pointer_dist_buckets))
        else:
            self.ptr_dist_bias = None

        if c.pointer_freq_bias:
            self.ptr_freq_scale = nn.Parameter(torch.zeros(()))
        else:
            self.ptr_freq_scale = None

        if c.adaptive_suffix_branches and c.suffix_recency_decay > 0.0:
            # 4 learned log-decay rates (one per suffix order 1..4)
            init_dec = math.log(math.expm1(c.suffix_recency_decay))
            self.suf_recency = nn.Parameter(torch.full((4,), init_dec))
        else:
            self.suf_recency = None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Non-persistent buffers so safetensors only contains learned parameters (zero verification mismatch!)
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
        if c.adaptive_suffix_branches:
            # Start favoring generation slightly, with longer suffixes given mild prior boost
            self.register_buffer(
                "router_bias_init",
                torch.tensor([0.0, -2.0, -3.2, -2.6, -2.2, -1.8], dtype=torch.float32),
                persistent=False,
            )
        else:
            self.register_buffer(
                "router_bias_init",
                torch.tensor([0.0, -2.0, -2.0], dtype=torch.float32),
                persistent=False,
            )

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
        if self.ptr_dist_bias is not None:
            nn.init.zeros_(self.ptr_dist_bias)
        if self.ptr_freq_scale is not None:
            nn.init.zeros_(self.ptr_freq_scale)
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
        for layer in self.layers:
            if layer.is_moe and layer.moe_bias_balance and hasattr(layer, "_last_load"):
                load = layer._last_load.float()
                expected = load.mean()
                layer.router_bias.add_(gamma * torch.sign(expected - load))

    def _suffix_continuations_per_order(
        self, ids: torch.Tensor, allowed: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Strictly causal exact 1..4-gram suffix continuations within the same document.

        At query position t, matches earlier same-doc positions j < t where
        ids[t-k+1..t] == ids[j-k+1..j] (all in the same doc), predicting ids[j+1] (<= t!).
        Returns:
          weights_list: list of 4 normalized weight matrices [B, T, T] for orders k=1..4
          has_match_list: list of 4 boolean masks [B, T] indicating >=1 match for order k
          cont_toks: [B, T] continuation token ids (ids[:, j+1] padded with 0 at end)
        """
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
        if self.suf_recency is not None:
            pos = torch.arange(t, device=ids.device, dtype=torch.float32)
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
        return weights_list, has_match_list, cont_toks

    def _suffix_continuation_fixed(
        self, ids: torch.Tensor, allowed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        w = m1.float() + 7.0 * m2.float() + 56.0 * m3.float() + 448.0 * m4.float()
        denom = w.sum(dim=-1, keepdim=True)
        has_match = denom.squeeze(-1) > 0.0
        cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1.0), torch.zeros_like(w))
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return cont_w, cont_toks, has_match

    def distributions(self, ids: torch.Tensor, aux: bool = False):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id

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

        start = x
        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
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

        # Neural copy pointer (strictly causal, same-doc, reset across <eos> boundary)
        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        score = (rms_norm(pq) @ rms_norm(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.pointer))

        if self.ptr_dist_bias is not None:
            score = score + self.ptr_dist_bias[self.dist_buckets[:t, :t]].float().unsqueeze(0)

        if self.ptr_freq_scale is not None:
            # Causal count of how many times token ids[:, j] has appeared in same doc up to j (strictly <= j <= t!)
            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed  # [B, j, k<=j]
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())       # [B, T], depends only on <= j
            score = score + self.ptr_freq_scale.float() * tok_freq.unsqueeze(1)

        score = score.masked_fill(~allowed, float("-inf"))
        if c.pointer_null_key:
            null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
            full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
            copy = full_copy[..., :-1]
            null_mass = full_copy[..., -1]
        else:
            copy = score.softmax(-1)
            null_mass = None

        logits = self.head(x).float()
        if c.logit_calib:
            logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        r_logits = self.gate(x).float() + self.router_bias_init

        if c.adaptive_suffix_branches:
            w_list, has_list, cont_toks = self._suffix_continuations_per_order(ids, allowed)
            no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
            branch_mask = torch.stack([no_mask, no_mask] + [~hk for hk in has_list], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)  # [B, T, 6]
            suffix_pkg = (w_list, cont_toks)
        else:
            cont_w, cont_toks, has_match = self._suffix_continuation_fixed(ids, allowed)
            no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
            branch_mask = torch.stack([no_mask, no_mask, ~has_match], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)  # [B, T, 3]
            suffix_pkg = ([cont_w], cont_toks)

        if aux:
            return logits, copy, mix_probs, null_mass, suffix_pkg, balance / max(1, n_moe)
        return logits, copy, mix_probs, null_mass, suffix_pkg

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
    ):
        logits, copy, mix_probs, null_mass, suffix_pkg, balance = self.distributions(ids, aux=True)
        w_list, cont_toks = suffix_pkg
        log_z = logits.logsumexp(-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        match_copy = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        w_cpy = mix_probs[..., 1]
        if null_mass is not None:
            w_gen = w_gen + w_cpy * null_mass

        p_non_gen = w_cpy * match_copy
        for idx_k, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., 2 + idx_k] * (wk * cont_eq).sum(-1)

        log_p_gen = w_gen.clamp_min(1e-30).log() - ce
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if row_weights is not None:
            rw = row_weights.float()
            main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if self.config.moe_layers and not self.config.moe_bias_balance:
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + self.config.z_loss_weight * log_z.square().mean()
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        logits, copy, mix_probs, null_mass, suffix_pkg = self.distributions(input_ids, aux=False)
        w_list, cont_toks = suffix_pkg
        t = input_ids.size(1)

        w_gen = mix_probs[..., 0:1]
        w_cpy = mix_probs[..., 1:2]
        if null_mass is not None:
            w_gen = w_gen + w_cpy * null_mass.unsqueeze(-1)

        probs = w_gen * logits.softmax(-1)
        probs.scatter_add_(
            -1,
            input_ids.unsqueeze(1).expand(-1, t, -1),
            w_cpy * copy,
        )
        # Combine all suffix branch weight matrices into a single scatter_add_ for speed!
        suf_w_total = mix_probs[..., 2:3] * w_list[0]
        for idx_k in range(1, len(w_list)):
            suf_w_total = suf_w_total + mix_probs[..., 2 + idx_k : 3 + idx_k] * w_list[idx_k]
        probs.scatter_add_(
            -1,
            cont_toks.unsqueeze(1).expand(-1, t, -1),
            suf_w_total,
        )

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
    """Presets for the 3 Generacion del 27 Minigolfo contenders."""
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
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(),
        )
    if name == "cernuda":
        # Reinvests ~10 PF saved by Grouped SOAP into wider FFN (2624) within 3e17 FLOPs
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2624,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(),
        )
    if name == "salinas":
        # 8 dense + 8 fine-grained MoE layers (shared=1280 + 4x1280 top-1, aux-loss-free)
        # ~137M total params / ~97.6M active params, designed for Grouped SOAP on all experts
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2560,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(1, 3, 5, 7, 9, 11, 13, 15),
            moe_experts=4,
            moe_topk=1,
            moe_shared=True,
            moe_bias_balance=True,
        )
    raise ValueError(f"Unknown Gen-27 preset: {name!r}. Choose from 'lorca', 'cernuda', 'salinas'.")
