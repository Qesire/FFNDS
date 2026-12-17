"""Original-row block-sparse attention planning and a Triton forward entry.

The attention kernel reads post-normalization, post-RoPE Q/K directly at their
original token indices.  Geometry and routing are immutable index tensors, so
an unchanged plan can be reused without repacking Q/K/V or scanning a dense
mask.  Plan construction is deliberately outside the cached-kernel timing.

The GPU path uses FlashAttention-style online softmax: FP32 QK accumulation,
FP32 normalizer/output accumulator, and input-dtype exponential values for
tensor-core PV.  It is a numerical implementation of the masked attention
operator, not bitwise reproduction of native BF16 normalized-probability
rounding.  ``reference_attention`` exposes both comparison oracles.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class SparsePlan:
    """Owned index tensors for one fixed head group and original token layout.

    Treat these tensors as immutable.  Rebuild after changing the logical
    mask/layout; a request-level cache owns that invalidation policy.  Empty
    supports are legal and produce zero output with negative-infinite LSE.
    Logical blocks themselves must contain between 1 and 64 real tokens.
    """

    row_indices: torch.Tensor       # [tiles, 64], int64 original-token indices
    counts: torch.Tensor            # [tiles], int32 valid rows
    row_ptr: torch.Tensor           # [heads * tiles + 1], int64 CSR offsets
    col_indices: torch.Tensor       # [selected_tiles], int32 key-tile indices
    n_tokens: int
    n_heads: int
    n_blocks: int
    selected_pairs: int
    selected_tiles: int
    tile_size: int = 64

    @property
    def device(self):
        return self.row_indices.device

    def to(self, device) -> "SparsePlan":
        """Transfer only route/layout indices; preserve host metadata."""
        device = torch.device(device)
        if device == self.device:
            return self
        return replace(self, **{name: getattr(self, name).to(device=device)
                               for name in ("row_indices", "counts", "row_ptr", "col_indices")})

    def metadata(self) -> dict:
        """Python-only work counters; reading these performs no CUDA sync."""
        dense = self.n_heads * self.n_tokens * self.n_tokens
        index_bytes = sum(t.numel() * t.element_size() for t in
                          (self.row_indices, self.counts, self.row_ptr, self.col_indices))
        return {
            "n_tokens": self.n_tokens, "n_heads": self.n_heads,
            "n_blocks": self.n_blocks, "tile_size": self.tile_size,
            "selected_pairs": self.selected_pairs, "dense_pairs": dense,
            "pair_density": self.selected_pairs / dense,
            "selected_tiles": self.selected_tiles,
            "dense_tiles": self.n_heads * self.n_blocks * self.n_blocks,
            "padded_pairs": self.selected_tiles * self.tile_size * self.tile_size,
            "index_bytes": index_bytes,
        }


def prepare_plan(block_id, block_mask, *, device=None, tile_size=64) -> SparsePlan:
    """Validate/compact a logical mask once, preserving original token order.

    This is a CPU planning operation (CUDA inputs are copied to CPU).  Each
    selected tile is represented once in a real CSR key list; absent tiles
    never enter the QK/PV loop.  The resulting plan owns its index tensors.
    ``device`` defaults to the input mask's device.
    """
    ids_input, mask_input = torch.as_tensor(block_id), torch.as_tensor(block_mask)
    if tile_size != 64:
        raise ValueError("the baseline kernel uses 64-token logical tiles")
    if ids_input.ndim != 1 or ids_input.numel() == 0:
        raise ValueError("block_id must be a nonempty vector")
    if ids_input.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("block_id must contain integer block indices")
    if (mask_input.dtype != torch.bool or mask_input.ndim != 3 or
            mask_input.shape[0] == 0 or mask_input.shape[1] == 0 or
            mask_input.shape[1] != mask_input.shape[2]):
        raise ValueError("block_mask must be boolean [heads, tiles, tiles]")
    target = mask_input.device if device is None else torch.device(device)
    ids = ids_input.detach().to(device="cpu", dtype=torch.int64).contiguous()
    mask = mask_input.detach().to(device="cpu").contiguous()
    heads, tiles, _ = mask.shape
    if int(ids.min()) < 0 or int(ids.max()) >= tiles:
        raise ValueError("block_id indices must lie in the mask's tile range")
    counts64 = torch.bincount(ids, minlength=tiles)
    if bool((counts64 < 1).any()) or bool((counts64 > tile_size).any()):
        raise ValueError("every logical tile must contain 1..64 original tokens")
    order = torch.argsort(ids, stable=True)
    starts = counts64.cumsum(0) - counts64
    offsets = torch.arange(tile_size)[None, :]
    positions = starts[:, None] + torch.minimum(offsets, counts64[:, None] - 1)
    rows = order[positions].contiguous()
    lengths = mask.reshape(heads * tiles, tiles).sum(-1, dtype=torch.int64)
    row_ptr = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    columns = mask.nonzero(as_tuple=False)[:, -1].to(torch.int32).contiguous()
    selected_per_query = mask.to(torch.int64) @ counts64
    pairs = int((selected_per_query * counts64[None]).sum())
    plan = SparsePlan(rows, counts64.to(torch.int32), row_ptr, columns,
                      len(ids), heads, tiles, pairs, len(columns), tile_size)
    return plan.to(target)


def _check_inputs(q, k, v, plan):
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("Q/K/V must have matching [heads, tokens, head_dim] shapes")
    if q.shape[:2] != (plan.n_heads, plan.n_tokens):
        raise ValueError("Q/K/V shape does not match this sparse plan")
    if q.device != k.device or q.device != v.device or q.device != plan.device:
        raise ValueError("Q/K/V and the sparse plan must be on the same device")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q/K/V must share one dtype")
    if any(any(s < 0 for s in x.stride()) for x in (q, k, v)):
        raise ValueError("negative Q/K/V strides are unsupported")


def sparse_attention(q, k, v, plan: SparsePlan, *, return_lse=False, out=None, lse=None):
    """Run one fused forward kernel, with no dense mask or QKV pack buffer.

    FP16/BF16, head dimensions 64/128, inference only.  Allocation and launch
    occur here; supply ``out`` (and ``lse`` if requested) to benchmark the launch
    without output allocations. Compiling/planning are separate stages.
    There is deliberately no automatic fallback to a different backend.
    ``TRITON_INTERPRET=1`` enables explicit CPU/FP16 interpreter validation.
    """
    import os
    _check_inputs(q, k, v, plan)
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if q.device.type != "cuda" and not (interpret and q.device.type == "cpu"):
        raise RuntimeError("the dedicated kernel requires CUDA; CPU validation uses TRITON_INTERPRET=1")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("the dedicated kernel supports FP16/BF16 Q/K/V")
    if interpret and q.dtype == torch.bfloat16:
        raise ValueError("Triton's CPU interpreter does not validate BF16 arithmetic; use FP16")
    if q.shape[-1] not in (64, 128):
        raise ValueError("the baseline supports head dimensions 64 and 128")
    if any(x.requires_grad for x in (q, k, v)):
        raise ValueError("the dedicated baseline is forward-only; pass detached inference tensors")
    for name, buffer, shape, dtype in (("out", out, q.shape, q.dtype),
                                      ("lse", lse, q.shape[:2], torch.float32)):
        if buffer is None:
            continue
        if (buffer.shape != shape or buffer.dtype != dtype or buffer.device != q.device or
                not buffer.is_contiguous() or buffer.requires_grad):
            raise ValueError(f"{name} must be a contiguous, detached {dtype} buffer with shape {tuple(shape)}")
        if any(buffer.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in (q, k, v)):
            raise ValueError(f"{name} must not share storage with Q/K/V")
    if lse is not None and not return_lse:
        raise ValueError("an LSE buffer requires return_lse=True")
    if out is not None and lse is not None and out.untyped_storage().data_ptr() == lse.untyped_storage().data_ptr():
        raise ValueError("output and LSE buffers must not share storage")
    try:
        from ._triton import launch
    except ImportError as exc:
        raise RuntimeError("install Triton in the CUDA environment to use this backend") from exc
    return launch(q, k, v, plan, return_lse=return_lse, out=out, lse=lse)


def reference_attention(q, k, v, plan: SparsePlan, *, mode="fp32", return_lse=False):
    """Slow row-gather oracle, separate from production execution/timing.

    ``fp32`` evaluates the mathematical masked operator using FP32 QK/PV.
    ``native`` uses the author's input-dtype QK, scaled logits and normalized
    probability cast before PV.  Neither is silently substituted for Triton.
    """
    _check_inputs(q, k, v, plan)
    if mode not in ("fp32", "native"):
        raise ValueError("reference mode must be fp32 or native")
    cpu = plan.to("cpu")
    counts = cpu.counts.tolist()
    ptr, columns = cpu.row_ptr.tolist(), cpu.col_indices.tolist()
    groups = [cpu.row_indices[i, :size].to(q.device) for i, size in enumerate(counts)]
    out = torch.zeros_like(q)
    lse = torch.full(q.shape[:2], -float("inf"), dtype=torch.float32, device=q.device)
    scale = q.shape[-1] ** -0.5
    for h in range(plan.n_heads):
        for tile, query_rows in enumerate(groups):
            row = h * plan.n_blocks + tile
            selected = columns[ptr[row]:ptr[row + 1]]
            if not selected:
                continue
            key_rows = torch.cat([groups[j] for j in selected])
            qh, kh, vh = q[h, query_rows], k[h, key_rows], v[h, key_rows]
            if mode == "fp32":
                logits = (qh.float() @ kh.float().T) * scale
                value = logits.softmax(-1) @ vh.float()
            else:
                logits = (qh @ kh.T) * scale
                value = logits.float().softmax(-1).to(q.dtype) @ vh
            out[h, query_rows] = value.to(q.dtype)
            lse[h, query_rows] = logits.float().logsumexp(-1)
    return (out, lse) if return_lse else out
