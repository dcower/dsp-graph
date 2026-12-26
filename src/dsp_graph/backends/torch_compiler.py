"""Zero-switch PyTorch/MPS compiler backend for `DspGraph`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dsp_graph.core.expr_lower import eval_val_torch
from dsp_graph.core.graph import DspGraph, DspNode
from dsp_graph.core.registry import get_op_handler
from dsp_graph.kernels.bounded_param import BoundedParamModule
from dsp_graph.kernels.freqz import next_fft_size
from dsp_graph.ops.base import TorchLowerContext
from dsp_graph.passes.env_batching import (
    BatchedEnvPlan,
    batch_parallel_env_followers,
)
from dsp_graph.passes.lti_fusion import FusedLTIPlan, fuse_lti_chains
from dsp_graph.spec.models import DspPluginSpec


class CompiledDspModule(BoundedParamModule):
    """Compiled differentiable PyTorch/MPS `BoundedParamModule` synthesized from a `DspGraph`."""

    def __init__(
        self,
        graph: DspGraph,
        *,
        sr: int = 44100,
        device: torch.device | str = "cpu",
        fuse_lti: bool = True,
        batch_env: bool = True,
        fft_pad: int = 2048,
        ar_backend: str = "auto",
        rail_overrides: Mapping[str, tuple[float, float] | tuple[float, float, float]]
        | None = None,
        fixed_params: Mapping[str, float] | None = None,
        u_eps: float | None = None,
        use_oversampling: bool = True,
        max_os_factor: int | None = None,
    ) -> None:
        super().__init__()
        self.graph = graph
        self.sr = int(sr)
        self.fuse_lti = bool(fuse_lti)
        self.batch_env = bool(batch_env)
        self.fft_pad = int(fft_pad)
        self.ar_backend = str(ar_backend)
        self.use_oversampling = bool(use_oversampling)
        self.max_os_factor = None if max_os_factor is None else int(max_os_factor)
        self.spec: DspPluginSpec = graph.to_plugin_spec()
        self.fusion_plan: FusedLTIPlan = fuse_lti_chains(graph, enabled=self.fuse_lti)
        self.env_plan: BatchedEnvPlan = batch_parallel_env_followers(
            graph, self.fusion_plan, enabled=self.batch_env
        )
        pmap = graph.param_map()
        fp_map = {str(k): float(v) for k, v in (fixed_params or {}).items()}
        ov_map = dict(rail_overrides or {})
        unknown_fp = sorted(set(fp_map) - set(pmap))
        if unknown_fp:
            raise KeyError(f"{graph.name}: unknown fixed_params key(s): {unknown_fp}")
        unknown_ov = sorted(set(ov_map) - set(pmap))
        if unknown_ov:
            raise KeyError(f"{graph.name}: unknown rail_overrides key(s): {unknown_ov}")
        overlap = sorted(set(fp_map) & set(ov_map))
        if overlap:
            raise ValueError(
                f"{graph.name}: keys in both fixed_params and rail_overrides: {overlap}"
            )
        self._fixed_params: dict[str, float] = fp_map
        active_rails: list[tuple[str, float, float, float]] = []
        tol = 1e-6
        for key, lo, hi, init in graph.to_rails():
            if key in fp_map:
                continue
            p = pmap[key]
            if key in ov_map:
                ov = ov_map[key]
                if len(ov) == 2:
                    o_lo, o_hi = float(ov[0]), float(ov[1])
                    o_init = max(o_lo, min(o_hi, float(init)))
                elif len(ov) == 3:
                    o_lo, o_hi, o_init = float(ov[0]), float(ov[1]), float(ov[2])
                else:
                    raise ValueError(
                        f"{graph.name}: rail_overrides[{key!r}] must have len 2 or 3, got {ov!r}"
                    )
                if o_lo > o_hi:
                    raise ValueError(f"{graph.name}: rail_overrides[{key!r}] lo={o_lo} > hi={o_hi}")
                if o_lo < float(p.lo) - tol or o_hi > float(p.hi) + tol:
                    raise ValueError(
                        f"{graph.name}: rail_overrides[{key!r}] [{o_lo}, {o_hi}] exceeds [{p.lo}, {p.hi}]"
                    )
                if not (o_lo - tol <= o_init <= o_hi + tol):
                    raise ValueError(
                        f"{graph.name}: rail_overrides[{key!r}] init={o_init} outside [{o_lo}, {o_hi}]"
                    )
                active_rails.append((key, o_lo, o_hi, o_init))
            else:
                active_rails.append((key, float(lo), float(hi), float(init)))
        eff_eps = float(graph.u_eps if u_eps is None else u_eps)
        self._init_rails(active_rails, torch.device(device), u_eps=eff_eps)
        self._static_H_cache: dict[tuple[str, int, str], torch.Tensor] = {}
        self._supports_batched_params: bool = self._check_batched_support(graph)

    @staticmethod
    def _check_batched_support(graph: DspGraph) -> bool:
        def _nodes_ok(nodes: Sequence[DspNode]) -> bool:
            for n in nodes:
                handler = get_op_handler(n.op)
                if not getattr(handler, "supports_batched_params", True):
                    return False
                if n.op == "Oversample":
                    sub = n.attr_dict().get("sub_nodes", ())
                    if not _nodes_ok(sub):
                        return False
            return True

        return _nodes_ok(graph.nodes)

    def _assemble_params(
        self,
        device: torch.device,
        param_overrides: Mapping[str, torch.Tensor | float] | None = None,
        *,
        flat_bs: int | None = None,
        b_sz: int | None = None,
        s_sz: int | None = None,
    ) -> dict[str, torch.Tensor]:
        params = self.decode()
        for k, v in self._fixed_params.items():
            params[k] = torch.tensor(v, dtype=torch.float32, device=device)
        if param_overrides:
            for k, raw_v in param_overrides.items():
                t = torch.as_tensor(raw_v, dtype=torch.float32, device=device)
                if (
                    b_sz is not None
                    and s_sz is not None
                    and t.ndim == 2
                    and tuple(t.shape) == (b_sz, s_sz)
                ):
                    t = t.reshape(b_sz * s_sz, 1, 1)
                elif flat_bs is not None and t.ndim == 1:
                    if t.shape[0] not in (1, flat_bs):
                        raise ValueError(
                            f"{self.graph.name}: param_overrides[{k!r}] shape {tuple(t.shape)} incompatible with BS={flat_bs}"
                        )
                    t = t.reshape(t.shape[0], 1, 1)
                params[k] = t
        return params

    def _compute_derived(
        self,
        params: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        derived: dict[str, torch.Tensor] = {}
        sr_f = float(self.sr)
        for key, expr in self.graph.derived:
            derived[key] = eval_val_torch(expr, params, derived, sr_f, device)
        return derived

    def _eval_node_h(self, node: DspNode, ctx: TorchLowerContext) -> torch.Tensor:
        handler = get_op_handler(node.op)
        is_stat = handler.is_static_lti(node) and ctx.sr_override is None
        ck = (node.id, int(ctx.n_fft), str(ctx.device))
        if is_stat:
            cached = ctx.static_h_cache.get(ck)
            if cached is not None:
                return cached
        h_resp = handler.torch_freqz(node, ctx.n_fft, ctx, sr_override=ctx.sr_override)
        if is_stat:
            ctx.static_h_cache[ck] = h_resp
        return h_resp

    def _eval_chain_h(self, nodes: Sequence[DspNode], ctx: TorchLowerContext) -> torch.Tensor:
        if len(nodes) == 1:
            return self._eval_node_h(nodes[0], ctx)
        all_stat = ctx.sr_override is None and all(
            get_op_handler(n.op).is_static_lti(n) for n in nodes
        )
        ck = ("chain:" + ">".join(n.id for n in nodes), int(ctx.n_fft), str(ctx.device))
        if all_stat:
            cached = ctx.static_h_cache.get(ck)
            if cached is not None:
                return cached
        h_acc = self._eval_node_h(nodes[0], ctx)
        for node in nodes[1:]:
            h_acc = h_acc * self._eval_node_h(node, ctx)
        if all_stat:
            ctx.static_h_cache[ck] = h_acc
        return h_acc

    def forward(
        self,
        x: torch.Tensor,
        key: torch.Tensor | None = None,
        param_overrides: Mapping[str, torch.Tensor | float] | None = None,
    ) -> torch.Tensor:
        is_4d = x.ndim == 4
        b_sz: int | None = None
        s_sz: int | None = None
        if is_4d:
            b_sz, s_sz, c_sz, n_samps = x.shape
            x3 = x.reshape(b_sz * s_sz, c_sz, n_samps)
            key3 = key.reshape(b_sz * s_sz, c_sz, n_samps) if key is not None else None
        else:
            x3 = x
            key3 = key
        bs, _c, n_samps = x3.shape
        dev = x3.device
        params = self._assemble_params(dev, param_overrides, flat_bs=int(bs), b_sz=b_sz, s_sz=s_sz)
        has_batched_ov = bool(
            param_overrides
            and bs > 1
            and any(params[k].ndim >= 1 and params[k].shape[0] == bs for k in param_overrides)
        )
        if has_batched_ov and not self._supports_batched_params:
            ys: list[torch.Tensor] = []
            for i in range(int(bs)):
                ov_i = {
                    k: (
                        params[k][i].reshape(())
                        if params[k].ndim >= 1 and params[k].shape[0] == bs
                        else params[k].reshape(())
                    )
                    for k in (param_overrides or ())
                }
                ki = key3[i : i + 1] if key3 is not None else None
                ys.append(self.forward(x3[i : i + 1], key=ki, param_overrides=ov_i))
            y_out = torch.cat(ys, dim=0)
            if b_sz is not None and s_sz is not None:
                return y_out.reshape(b_sz, s_sz, c_sz, n_samps)
            return y_out
        ov_tensors = {k: params[k] for k in param_overrides} if param_overrides else None
        derived = self._compute_derived(params, dev)
        ctx = TorchLowerContext(
            graph=self.graph,
            x_in=x3,
            key_in=key3,
            sr=float(self.sr),
            batch_size=int(bs),
            n_samples=int(n_samps),
            n_fft=next_fft_size(n_samps, self.fft_pad),
            device=dev,
            params=params,
            derived=derived,
            ar_backend=self.ar_backend,
            fusion_plan=self.fusion_plan,
            static_h_cache=self._static_H_cache,
            use_oversampling=self.use_oversampling,
            max_os_factor=self.max_os_factor,
            param_overrides=ov_tensors,
        )
        extra_tail = max(
            (get_op_handler(n.op).extra_fft_tail(n, ctx) for n in self.graph.nodes),
            default=0,
        )
        if extra_tail > 0:
            ctx.n_fft = next_fft_size(n_samps + int(extra_tail), 1024)

        plan = self.fusion_plan
        env_plan = self.env_plan
        for node in env_plan.exec_order:
            if node.id in plan.absorbed or node.id in env_plan.absorbed:
                continue
            handler = get_op_handler(node.op)
            if node.id in plan.chains and handler.is_lti_chainable(node):
                chain = plan.chains[node.id]
                src_sig = node.inputs[0]
                if len(chain) == 1 and handler.should_bypass_lti(node, ctx):
                    ctx.set_out(node, ctx.get_sig(src_sig))
                else:
                    x_spec = ctx.get_rfft(src_sig)
                    h_chain = self._eval_chain_h(chain, ctx)
                    y_chain = torch.fft.irfft(x_spec * h_chain, n=ctx.n_fft, dim=-1)[..., :n_samps]
                    ctx.set_out(chain[-1], y_chain)
            elif node.id in env_plan.groups:
                handler.lower_torch_batch(env_plan.groups[node.id], ctx)
            else:
                handler.lower_torch(node, ctx)

        y_out = ctx.get_sig(self.graph.output)
        if y_out.shape != x3.shape:
            raise RuntimeError(
                f"{self.graph.name}: output shape {tuple(y_out.shape)} != input shape {tuple(x3.shape)}"
            )
        if b_sz is not None and s_sz is not None:
            return y_out.reshape(b_sz, s_sz, c_sz, n_samps)
        return y_out

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            params = self._assemble_params(self.lo.device)
            kw = {
                param.key: round(float(params[param.key].item()), 4) for param in self.graph.params
            }
            return self.spec.pack_sliders(**kw)

    def to_recipe_op(self, track: int = 0, custom_name: str | None = None) -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": self.spec.js_path,
            "sliders": self.to_sliders(),
            "custom_name": custom_name or f"AlchemistGen:{self.graph.name}",
        }


def compile_torch_module(
    graph: DspGraph,
    *,
    sr: int = 44100,
    device: torch.device | str = "cpu",
    fuse_lti: bool = True,
    batch_env: bool = True,
    fft_pad: int = 2048,
    ar_backend: str = "auto",
    rail_overrides: Mapping[str, tuple[float, float] | tuple[float, float, float]] | None = None,
    fixed_params: Mapping[str, float] | None = None,
    u_eps: float | None = None,
    use_oversampling: bool = True,
    max_os_factor: int | None = None,
) -> CompiledDspModule:
    """Compile a `DspGraph` into a fast differentiable PyTorch/MPS `CompiledDspModule`."""
    return CompiledDspModule(
        graph,
        sr=sr,
        device=device,
        fuse_lti=fuse_lti,
        batch_env=batch_env,
        fft_pad=fft_pad,
        ar_backend=ar_backend,
        rail_overrides=rail_overrides,
        fixed_params=fixed_params,
        u_eps=u_eps,
        use_oversampling=use_oversampling,
        max_os_factor=max_os_factor,
    )
