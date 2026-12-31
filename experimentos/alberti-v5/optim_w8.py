"""Wave 8 optimizer (`NorMuonW8Optim`) for heterogeneous ><-former + Apical MoE + 4-stream mHC + Safe Dense AdEMAMix."""
from __future__ import annotations

import math
import torch


def lr_wsd_scale(i: int, steps: int, warmup: int, decay_frac: float, decay_shape: str, floor: float) -> float:
    u = i / max(1, steps - 1)
    warm = min((i + 1) / max(1, warmup), 1.0)
    start_d = 1.0 - decay_frac
    if u <= start_d:
        return warm
    prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, decay_frac)))
    if decay_shape == "sqrt":
        dec = floor + (1.0 - floor) * (1.0 - math.sqrt(prog))
    elif decay_shape == "cosine":
        dec = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        dec = floor + (1.0 - floor) * (1.0 - prog)
    return min(warm, dec)


def _is_sparse_hash_param(name: str) -> bool:
    return name.startswith("lex_embs.") or (name.startswith("engrams.") and ".embs." in name) or name == "morph_emb.weight"


def _is_value_emb_param(name: str) -> bool:
    return name.startswith("value_emb_tables.")


def _is_gate_or_router_param(name: str) -> bool:
    return (
        name.endswith("router.weight")
        or name.endswith("shared_gate.weight")
        or name.endswith(".gate_proj.weight")
        or name.endswith(".write_proj.weight")
        or ".mhc_" in name
        or name in ("lex_gates.weight", "lex_mid_gates.weight", "rosa_gate.weight", "rosa_mid_gate.weight", "mos_gate.weight")
        or name.startswith("lex_ple_gates.")
    )


def _is_conv_or_spline_param(name: str) -> bool:
    return ".canon_" in name or ".conv.weight" in name or ".spline_coeff" in name or ".moe_spline_coeff" in name


class SafeAdEMAMixOptim:
    def __init__(self, param_groups: list[dict], beta1: float = 0.9, beta2: float = 0.98, beta3: float = 0.995, alpha: float = 3.0, eps: float = 1e-8, t_alpha_beta3_frac: float = 0.25):
        self.param_groups = [dict(g) for g in param_groups]
        self.beta1, self.beta2, self.beta3, self.alpha, self.eps, self.t_frac = beta1, beta2, beta3, alpha, eps, t_alpha_beta3_frac
        self.step_count = 0
        self._params_flat = [p for g in self.param_groups for p in g["params"]]
        self.state = {
            idx: {"m1": torch.zeros_like(p, dtype=torch.float32), "m2": torch.zeros_like(p, dtype=torch.float32), "v": torch.zeros_like(p, dtype=torch.float32)}
            for idx, p in enumerate(self._params_flat)
        }

    def num_params(self) -> int:
        return sum(p.numel() for p in self._params_flat)

    def state_dict(self) -> dict:
        return {"step_count": self.step_count, "state": {idx: {k: v.detach().cpu() for k, v in st.items()} for idx, st in self.state.items()}}

    def load_state_dict(self, sd: dict, device: str):
        self.step_count = int(sd["step_count"])
        for idx, st in sd["state"].items():
            ii = int(idx)
            for k, v in st.items():
                self.state[ii][k].copy_(v.to(device))

    @torch.no_grad()
    def step(self, total_steps: int):
        self.step_count += 1
        t = self.step_count
        r = min(1.0, t / float(max(1, int(round(total_steps * self.t_frac)))))
        alpha_t = self.alpha * r
        if r >= 1.0:
            beta3_t = self.beta3
        elif r <= 0.0:
            beta3_t = self.beta1
        else:
            lb1, lb3 = math.log(self.beta1), math.log(self.beta3)
            beta3_t = math.exp((lb1 * lb3) / ((1.0 - r) * lb3 + r * lb1))
        bc1, bc2 = 1.0 - self.beta1 ** t, 1.0 - self.beta2 ** t
        idx = 0
        for g in self.param_groups:
            lr, wd = float(g["lr"]), float(g["weight_decay"])
            for p in g["params"]:
                st = self.state[idx]
                idx += 1
                if p.grad is None:
                    continue
                grad = p.grad.float()
                st["m1"].mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                st["m2"].mul_(beta3_t).add_(grad, alpha=1.0 - beta3_t)
                st["v"].mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
                denom = (st["v"] / bc2).sqrt_().add_(self.eps)
                upd = (st["m1"] / bc1 + alpha_t * st["m2"]) / denom
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)


class NorMuonW8Optim:
    """Wave 8 NorMuon supporting heterogeneous ><-former & Apical MoE shapes + Safe Dense AdEMAMix + AdamW."""

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 64,
        lr_matrix: float = 0.0125,
        lr_tokens: float = 0.008,
        lr_pairs: float = 0.008,
        lr_head: float = 0.0016,
        lr_scalar: float = 0.006,
        wd_matrix: float = 0.025,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.03,
        wd_head: float = 0.015,
        wd_ve: float = 0.01,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        normuon_power: float = 0.25,
        warmup: int = 30,
        ramp: int = 600,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        cautious_wd: bool = True,
        use_ademamix: bool = True,
        ademamix_alpha: float = 3.0,
        ademamix_beta3: float = 0.995,
    ):
        self.lr_matrix, self.wd_matrix = lr_matrix, wd_matrix
        self.ns_iters, self.expert_ns_iters = ns_iters, expert_ns_iters
        self.normuon_power = normuon_power
        self.warmup, self.ramp, self.decay_frac, self.decay_shape, self.floor = warmup, ramp, decay_frac, decay_shape, floor
        self.cautious_wd = cautious_wd

        cfg = model.config
        self.q_dim = cfg.attn_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        beta2 = 0.96 ** (batch / 100.0)
        is_cuda = next(model.parameters()).is_cuda

        muon_2d: list[tuple[str, torch.nn.Parameter]] = []
        muon_3d: list[tuple[str, torch.nn.Parameter]] = []
        buckets: dict[tuple[float, float, bool], list[torch.nn.Parameter]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 3 and name.startswith("layers.") and (name.endswith(".w_up") or name.endswith(".w_down")):
                muon_3d.append((name, p))
                continue
            if p.ndim == 2 and name.startswith("layers.") and not _is_gate_or_router_param(name) and not _is_conv_or_spline_param(name) and min(p.shape) >= 32:
                muon_2d.append((name, p))
                continue

            if p.ndim != 2 or _is_conv_or_spline_param(name):
                lr, wd, to_amix = lr_scalar, 0.0, False
            elif _is_sparse_hash_param(name):
                lr, wd, to_amix = lr_pairs, wd_pairs, False
            elif _is_value_emb_param(name):
                lr, wd, to_amix = lr_tokens, wd_ve, False
            elif _is_gate_or_router_param(name):
                lr, wd, to_amix = lr_head, 0.0, False
            elif name == "tokens.weight":
                lr, wd, to_amix = lr_tokens, wd_tokens, use_ademamix
            else:
                lr, wd, to_amix = lr_head, wd_head, use_ademamix
            buckets.setdefault((lr, wd, to_amix), []).append(p)

        amix_groups = [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd, am), g in buckets.items() if am]
        adam_groups = [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd, am), g in buckets.items() if not am]
        self.ademamix = SafeAdEMAMixOptim(amix_groups, beta1=0.9, beta2=beta2, beta3=ademamix_beta3, alpha=ademamix_alpha) if (use_ademamix and amix_groups) else None
        self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, beta2), fused=is_cuda) if adam_groups else None

        self.groups_2d: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_2d:
            role = "qkv" if name.endswith("qkv.weight") else ("up" if ".up.weight" in name else "std")
            self.groups_2d.setdefault((p.shape[0], p.shape[1], role), []).append(p)

        self.buf_2d = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups_2d.items()]
        self.rv_2d = [
            ps[0].new_zeros(len(ps), 1, n) if role == "up" else ps[0].new_zeros(len(ps), m, 1)
            for (m, n, role), ps in self.groups_2d.items()
        ]

        self.groups_3d: dict[tuple[int, int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_3d:
            role = "exp_up" if name.endswith(".w_up") else "exp_down"
            self.groups_3d.setdefault((p.shape[0], p.shape[1], p.shape[2], role), []).append(p)

        self.buf_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]
        self.rv_3d = [
            ps[0].new_zeros(len(ps) * e, 1, n) if role == "exp_up" else ps[0].new_zeros(len(ps) * e, m, 1)
            for (e, m, n, role), ps in self.groups_3d.items()
        ]

    def total_flops(self, steps: int) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        per_step = 0
        for (m, n, role), ps in self.groups_2d.items():
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                per_step += len(ps) * (2 * ns_cost(self.q_dim // 2, n, self.ns_iters) + 2 * ns_cost(self.kv_dim, n, self.ns_iters))
            else:
                per_step += len(ps) * ns_cost(m, n, self.ns_iters)
        for (e, m, n, _), ps in self.groups_3d.items():
            per_step += len(ps) * e * ns_cost(m, n, self.expert_ns_iters)
        if self.ademamix is not None:
            per_step += 8 * self.ademamix.num_params()
        return per_step * steps

    def _ortho(self, mat: torch.Tensor, iters: int) -> torch.Tensor:
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        for k_it in range(iters):
            a_c, b_c, c_c = (1.875, -1.25, 0.375) if (iters >= 5 and k_it == iters - 1) else (3.4445, -4.775, 2.0315)
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def state_dict(self) -> dict:
        return {
            "kind": "normuon_w8",
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "ademamix": self.ademamix.state_dict() if self.ademamix is not None else None,
            "buf_2d": [b.detach().cpu() for b in self.buf_2d],
            "rv_2d": [b.detach().cpu() for b in self.rv_2d],
            "buf_3d": [b.detach().cpu() for b in self.buf_3d],
            "rv_3d": [b.detach().cpu() for b in self.rv_3d],
        }

    def load_state_dict(self, state: dict, device: str):
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])
        if self.ademamix is not None and state.get("ademamix") is not None:
            self.ademamix.load_state_dict(state["ademamix"], device)
        for dst, src in zip(self.buf_2d, state["buf_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_2d, state["rv_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.buf_3d, state["buf_3d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_3d, state["rv_3d"], strict=True):
            dst.copy_(src.to(device))

    def _compute_normuon_update(self, grad: torch.Tensor, w_stack: torch.Tensor, buf: torch.Tensor, rv: torch.Tensor, role: str, beta: float, lr: float, iters: int, is_exp: bool):
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None
        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
        upd_in = grad.lerp(buf, mom)

        if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
            qg, kg, vg = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
            q1, q2 = qg.chunk(2, dim=-2)
            update = torch.cat((self._ortho(q1, iters), self._ortho(q2, iters), self._ortho(kg, iters), self._ortho(vg, iters)), dim=-2)
        else:
            update = self._ortho(upd_in, iters)

        step_scale = lr * max(1.0, math.sqrt(m / n))
        if role in ("up", "exp_up"):
            stat = grad.square().mean(dim=-2, keepdim=True)
            floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
        else:
            stat = grad.square().mean(dim=-1, keepdim=True)
            floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
        new_rv = rv.lerp(stat, 0.05)
        rv.copy_(torch.where(active, new_rv, rv) if active is not None else new_rv)

        target = update.norm(dim=(-2, -1), keepdim=True)
        if step_scale > 0.0:
            limit = w_stack.norm(dim=(-2, -1), keepdim=True) * (0.02 / step_scale)
            target = torch.where(limit > 0, target.minimum(limit), target)
        update = update / rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
        update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        if active is not None:
            update = torch.where(active, update, torch.zeros_like(update))
        return update, step_scale, active

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["lr"] = g["peak"] * scale
            self.adam.step()
        if self.ademamix is not None:
            for g in self.ademamix.param_groups:
                g["lr"] = g["peak"] * scale
            self.ademamix.step(steps)

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_matrix * scale

        for buf, rv, ((m, n, role), ps) in zip(self.buf_2d, self.rv_2d, self.groups_2d.items(), strict=True):
            grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
            w_stack = torch.stack([p.detach() for p in ps])
            update, step_scale, _ = self._compute_normuon_update(grad, w_stack, buf, rv, role, beta, lr, self.ns_iters, False)
            if self.cautious_wd and self.wd_matrix > 0.0:
                torch._foreach_add_(ps, (w_stack * ((update * w_stack) > 0).to(w_stack.dtype)).unbind(), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)

        for buf, rv, ((e, m, n, role), ps) in zip(self.buf_3d, self.rv_3d, self.groups_3d.items(), strict=True):
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            w_stack = torch.cat([p.detach() for p in ps], dim=0)
            update, step_scale, active = self._compute_normuon_update(grad, w_stack, buf, rv, role, beta, lr, self.expert_ns_iters, True)
            if self.cautious_wd and self.wd_matrix > 0.0:
                torch._foreach_add_(ps, (w_stack * (((update * w_stack) > 0) & active).to(w_stack.dtype)).chunk(len(ps), dim=0), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.chunk(len(ps), dim=0), alpha=-step_scale)
        return lr
