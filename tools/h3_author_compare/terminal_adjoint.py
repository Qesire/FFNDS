"""Offline directional control for H3. The deployed sparse forward is unchanged.

A separate VJP is needed per role. We differentiate the remaining dense blocks
and output heads with native PyTorch operators. The immediately following CSR
block uses a continuous masked-softmax derivative reconstructed from deployed
LSE and BF16 head outputs. Neither this surrogate nor native mixed-precision
autograd differentiates discrete rounding decisions.
"""

import torch

from . import cli
from .calibrator import _BlockInput, _project, _shadow_block
from .joint_replay import load_block
from .joint_runtime import _now
from .kernels import prepare_plan, sparse_attention
from .velocity import output_heads, project_velocity


def _capture(w):
    """Compute the original CSR head output and natural-log row partitions."""
    heads, logz = [], []
    for i in range(0, len(w.rq), w.chunk):
        sl = slice(i, i + w.chunk)
        plan = prepare_plan(w.ids, w.next_mask[sl], device=w.dev)
        h, z = sparse_attention(w.rq[sl], w.k[sl], w.v[sl], plan, return_lse=True)
        heads.append(h)
        logz.append(z)
    z = torch.cat(logz)
    if not torch.isfinite(z).all():
        raise ValueError("every successor query must have a finite partition")
    return torch.cat(heads), z


@torch.no_grad()
def actor_vjp(q, k, v, heads, logz, grad, mask, ids, rows, *, chunk=4):
    """Masked attention adjoints restricted to perturbed token rows.

    Every query can affect a changed key/value. Changed query rows can attend
    to every allowed key. These rectangles suffice because pre-attention
    normalization, projections and rotary operations do not mix token rows.
    """
    if chunk < 1 or rows.ndim != 1 or len(rows) == 0:
        raise ValueError("need actor rows and a positive head chunk")
    scale = q.shape[-1] ** -0.5
    actor_ids = ids.index_select(0, rows)
    dq, dk, dv = [], [], []
    for i in range(0, len(q), chunk):
        sl = slice(i, i + chunk)
        x, y, z, upstream = (a[sl].float() for a in (q, k, v, grad))
        bias = (upstream * heads[sl].float()).sum(-1, keepdim=True)
        partition = logz[sl].unsqueeze(-1)
        # d(score_ij) = p_ij * dO_i dot (V_j - O_i).
        keep = mask[sl].index_select(2, actor_ids).index_select(1, ids)
        p = torch.bmm(x, y[:, rows].transpose(1, 2))
        p.mul_(scale).sub_(partition).masked_fill_(~keep, -torch.inf).exp_()
        dv.append(torch.bmm(p.transpose(1, 2), upstream))
        ds = torch.bmm(upstream, z[:, rows].transpose(1, 2))
        ds.sub_(bias).mul_(p).mul_(scale)
        dk.append(torch.bmm(ds.transpose(1, 2), x))
        del keep, p, ds

        keep = mask[sl].index_select(1, actor_ids).index_select(2, ids)
        p = torch.bmm(x[:, rows], y.transpose(1, 2))
        p.mul_(scale).sub_(partition[:, rows]).masked_fill_(~keep, -torch.inf).exp_()
        ds = torch.bmm(upstream[:, rows], z.transpose(1, 2))
        ds.sub_(bias[:, rows]).mul_(p).mul_(scale)
        dq.append(torch.bmm(ds, y))
        del keep, p, ds
    return tuple(torch.cat(items).to(q.dtype) for items in (dq, dk, dv))


def _successor(block, w, ctx, heads, logz, expected, upstream, rows):
    """Pull back the direct residual and QKV paths separately."""
    x = ctx.hidden.detach().requires_grad_()
    qkv = _project(block, x, ctx, w.rotary, need_query=True)
    if not all(torch.equal(a, b) for a, b in zip(qkv, (w.rq, w.k, w.v), strict=True)):
        raise RuntimeError("reloaded successor QKV differ from deployed forward")
    selected = tuple(t.index_select(1, rows) for t in qkv)
    h = heads.detach().requires_grad_()
    z = _shadow_block(block, ctx, h, hidden=x)
    if not torch.equal(z, expected):
        raise RuntimeError("successor recomputation differs from deployed forward")
    ids = w.ids.to(w.dev)
    mask = w.next_mask.to(w.dev)
    out = {}
    for i, (role, grad) in enumerate(upstream.items()):
        retain = i + 1 != len(upstream)
        direct, dh = torch.autograd.grad(z, (x, h), grad, retain_graph=retain)
        partial = actor_vjp(*qkv, heads, logz, dh, mask, ids, rows)
        (back,) = torch.autograd.grad(selected, x, partial, retain_graph=retain)
        out[role] = direct[0, rows].float() + back[0, rows].float()
    return out


def _reverse(block, ctx, before, after, upstream):
    """One recomputed layer's graph, shared by the two adjoint seeds."""
    x = before.detach().requires_grad_()
    y = block(x, ctx.temb, ctx.indices, ctx.rope)
    # Some attention dispatchers select a different implementation with
    # gradients enabled. Measure any difference instead of accumulating it
    # into the next layer's input. Always linearize at the saved states.
    drift = (y.detach().float() - after.float()).norm() / after.float().norm().clamp_min(1e-30)
    out = {}
    for i, (role, seed) in enumerate(upstream.items()):
        (out[role],) = torch.autograd.grad(y, x, seed, retain_graph=i + 1 < len(upstream))
    return out, float(drift)


def _seed(heads, ctx, hidden, targets, modalities, error, expected):
    x = hidden.detach().requires_grad_()
    velocity = project_velocity(heads, x, ctx, targets, modalities)
    result = {}
    for i, (role, v) in enumerate(velocity.items()):
        if expected is not None and not torch.equal(v, expected[role].to(v.device)):
            raise RuntimeError(f"adjoint forward changed the {role} base velocity")
        e = error[role].detach().to(v).clone()
        if e.shape != v.shape or not torch.isfinite(e).all():
            raise ValueError("terminal residual must match complete target rows")
        (result[role],) = torch.autograd.grad(v, x, e, retain_graph=i + 1 < len(velocity))
    return result


def _directions(rows, changes, gradients):
    linear = {k: [] for k in gradients}
    for indices, delta in changes:
        where = torch.searchsorted(rows, indices.to(rows.device))
        if not torch.isin(indices.to(rows.device), rows).all() or len(where.unique()) != len(where):
            raise ValueError("need unique actor rows for each perturbation")
        if delta.ndim == 3 and delta.size(0) == 1:
            delta = delta[0]
        for role, g in gradients.items():
            d = g[where]
            if d.shape != delta.shape:
                raise ValueError("delta must retain the selected rows and hidden channels")
            # Sign convention is an increase of unnormalised squared loss.
            linear[role].append(2 * (d.double() * delta.to(d.device).double()).sum())
    values = {k: torch.stack(v) for k, v in linear.items()}
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise RuntimeError("nonfinite linear estimate")
    return {k: v.tolist() for k, v in values.items()}


@torch.inference_mode(False)
def evaluate(root, layer, w, targets, actor_deltas, error, *, expected=None):
    """Approximate 2 e^T J delta_y for a list of (rows, delta_y) pairs.

    root points at transformer_ref. w.y is the full current-block output.
    error contains signed base minus teacher velocity by role [targets, channels].
    With expected supplied, verify the baseline velocity before the reverse sweep.
    Timings include loading modules and both role adjoints. This resets the
    CUDA peak-memory counters for this device.
    """
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM

    if not actor_deltas or set(error) != {"audio", "video"} or set(targets) != set(error):
        raise ValueError("need actor perturbations and both target roles")
    dev = w.y.device
    start = _now(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        baseline = torch.cuda.memory_allocated(dev)
    else:
        baseline = 0
    cfg = cli.read_json(root / "config.json")
    suffix = range(layer + 2, cfg["num_layers"])
    if layer < 0 or not suffix:
        raise ValueError("expected a nonempty dense suffix")
    # All values passed from the inference harness may be inference tensors.
    # Reload one normal module at a time, never requesting parameter gradients.
    with torch.no_grad():
        ctx = _BlockInput(
            w.y.detach().clone(),
            w.ctx.temb.clone(),
            w.ctx.indices.clone(),
            tuple(x.clone() for x in w.ctx.rope),
        )
        targets = {r: t.to(dev).clone() for r, t in targets.items()}
        rows = torch.cat([t.to(dev) for t, _ in actor_deltas]).unique(sorted=True)
        heads, logz = _capture(w)
        checkpoints = [_shadow_block(w.nxt, ctx, heads)]
        for i in suffix:
            block = load_block(root, i).requires_grad_(False)
            checkpoints.append(block(checkpoints[-1], ctx.temb, ctx.indices, ctx.rope))
            del block
    forward_end = _now(dev)
    with torch.enable_grad():
        output = output_heads(root, cfg).requires_grad_(False)
        upstream = _seed(output, ctx, checkpoints[-1], targets, MINIMAX_H3_MODALITY_NUM, error, expected)
        del output
        drift = []
        for i in reversed(suffix):
            block = load_block(root, i).requires_grad_(False)
            upstream, diff = _reverse(block, ctx, checkpoints[-2], checkpoints[-1], upstream)
            checkpoints.pop()
            drift.append(diff)
            del block
        dense_end = _now(dev)
        block = load_block(root, layer + 1).requires_grad_(False)
        gradients = _successor(block, w, ctx, heads, logz, checkpoints[0], upstream, rows)
    linear = _directions(rows, actor_deltas, gradients)
    end = _now(dev)
    peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0
    return dict(
        method="native dense VJPs, actor-restricted continuous sparse softmax VJP using CSR outputs and LSE",
        linear_change=linear,
        expected_exact=expected is not None,
        dense_recompute_max_rel_l2=max(drift),
        dense_recompute_changed=sum(x > 0 for x in drift),
        dense_blocks=len(suffix),
        actor_rows=len(rows),
        elapsed_s=end - start,
        forward_s=forward_end - start,
        dense_reverse_s=dense_end - forward_end,
        successor_reverse_s=end - dense_end,
        peak_allocated_bytes=peak,
        peak_extra_bytes=peak - baseline,
    )
