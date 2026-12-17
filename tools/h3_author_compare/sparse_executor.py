"""Original-layout tile skipping for the author's M5 mask.

Gather is an actual sparse work reference, not a speed claim. FlexAttention
is the optional fused GPU backend. Both skip absent tiles and preserve token
identities; neither is bitwise equivalent to the author's BF16 probability
cast. The runner applies the same execution backend to both sparse arms.
"""
from __future__ import annotations

import inspect
import types

import torch


def _check(q, k, v, mask, ids):
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("expected matching [heads, tokens, head_dim] tensors")
    if mask.ndim != 3 or mask.shape[0] != q.shape[0] or mask.shape[1] != mask.shape[2]:
        raise ValueError("expected [heads, tiles, tiles] mask")
    if ids.shape != (q.shape[1],) or mask.dtype != torch.bool:
        raise ValueError("invalid block layout")
    if not bool(mask.any(-1).all()):
        raise ValueError("empty query support")


def gathered_attention(q, k, v, block_mask, block_id, row_chunk=2048):
    """Only selected key rows enter QK/PV; preserve the native softmax cast."""
    _check(q, k, v, block_mask, block_id)
    device = q.device
    ids = block_id.to(device)
    mask_cpu = block_mask.cpu()
    order = torch.argsort(ids, stable=True)
    counts = torch.bincount(ids, minlength=block_mask.shape[-1]).cpu().tolist()
    groups = list(order.split(counts))
    out = torch.empty_like(v)
    scale = q.shape[-1] ** -0.5
    for h in range(q.shape[0]):
        for tile, rows in enumerate(groups):
            selected = torch.where(mask_cpu[h, tile])[0].tolist()
            keys = torch.cat([groups[j] for j in selected])
            kh, vh = k[h, keys], v[h, keys]
            for qr in rows.split(row_chunk):
                logits = q[h, qr] @ kh.T * scale
                out[h, qr] = logits.float().softmax(-1).to(q.dtype) @ vh
    return out


def packed_layout(ids, tiles, tile_size=64):
    """Pack arbitrary original tile membership; pad ragged tiles, never re-RoPE."""
    ids = ids.long()
    order = torch.argsort(ids, stable=True)
    counts = torch.bincount(ids, minlength=tiles)
    if bool((counts <= 0).any()) or int(counts.max()) > tile_size:
        raise ValueError("logical tiles must have 1..tile_size original tokens")
    starts = counts.cumsum(0) - counts
    offsets = torch.arange(tile_size, device=ids.device)[None]
    valid = offsets < counts[:, None]
    gather = order[(starts[:, None] + offsets.clamp_max(counts[:, None] - 1))]
    return gather.flatten(), valid.flatten()


_flex = None


def flex_block_attention(q, k, v, block_mask, block_id, row_chunk=2048):
    """True fused sparse execution, using PyTorch's BlockMask tile indices.

    Padding keys are excluded by mask_mod. Padded queries are evaluated but
    discarded; real positions and already-applied RoPE are never changed.
    Full tiles are given separately so the kernel can bypass element masking.
    """
    del row_chunk
    _check(q, k, v, block_mask, block_id)
    if q.device.type != "cuda":
        raise RuntimeError("flex backend requires a CUDA device; use gather for CPU validation")
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    global _flex
    if _flex is None:
        _flex = torch.compile(flex_attention, dynamic=False)
    tiles = block_mask.shape[-1]
    tile_size = 64
    gather, valid = packed_layout(block_id.to(q.device), tiles, tile_size)
    real = valid.view(tiles, tile_size).all(-1)
    full = block_mask & real[None, None, :]
    partial = block_mask & ~real[None, None, :]

    def ordered(mask):
        n = mask.sum(-1, dtype=torch.int32).unsqueeze(0).contiguous()
        indices = torch.argsort(mask.to(torch.int32), dim=-1, descending=True, stable=True)
        return n, indices.to(torch.int32).unsqueeze(0).contiguous()

    pc, pi = ordered(partial)
    fc, fi = ordered(full)

    def padding_mask(b, h, qi, ki):
        return valid[ki]

    kwargs = {"BLOCK_SIZE": (tile_size, tile_size), "mask_mod": padding_mask}
    parameters = inspect.signature(BlockMask.from_kv_blocks).parameters
    if "seq_lengths" in parameters:
        kwargs["seq_lengths"] = (len(gather), len(gather))
    if "compute_q_blocks" in parameters:
        kwargs["compute_q_blocks"] = False
    mask = BlockMask.from_kv_blocks(pc, pi, fc, fi, **kwargs)
    pq, pk, pv = (x[:, gather].contiguous()[None] for x in (q, k, v))
    packed = _flex(pq, pk, pv, block_mask=mask)[0]
    out = torch.empty_like(v)
    out[:, gather[valid]] = packed[:, valid]
    return out


class SparseExecution:
    """Request-scoped override: original routing/density, alternative executor.

    The external package is not modified on disk. Only the original instance's
    sparse attend call is wrapped, so the calibrator's native teacher/replay
    stays on the author's original masked backend.
    """

    def __init__(self, sparse, backend):
        import h3attn.sparse as module
        if backend not in ("gather", "flex"):
            raise ValueError("backend must be gather or flex")
        self.sparse, self.backend, self.module = sparse, backend, module
        self.executor = gathered_attention if backend == "gather" else flex_block_attention
        self.original = sparse.attend
        self.had = "attend" in sparse.__dict__
        self.old = sparse.__dict__.get("attend")
        self.group_calls = 0
        self.removed = False
        self.native = module.masked_attention
        def wrapper(instance, *args, **kwargs):
            # The author executes requests sequentially. Never leave the global
            # binding modified across calls, shadow replays or failures.
            before = module.masked_attention
            module.masked_attention = self._execute
            try:
                return self.original(*args, **kwargs)
            finally:
                module.masked_attention = before
        sparse.attend = types.MethodType(wrapper, sparse)

    def _execute(self, *args, **kwargs):
        out = self.executor(*args, **kwargs)
        self.group_calls += 1
        return out

    def report(self):
        return {"backend": self.backend, "head_group_calls": self.group_calls,
                "native_probability_rounding_equivalence": False,
                "actual_skipped_qk_pv": True,
                "speed_claim": "measure paired request time including compilation and calibration"}

    def remove(self):
        if self.removed:
            return
        if self.had:
            self.sparse.attend = self.old
        elif "attend" in self.sparse.__dict__:
            del self.sparse.attend
        self.removed = True
