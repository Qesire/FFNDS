"""Original-layout tile skipping for the author's M5 mask.

Gather is an actual sparse work reference. FlexAttention and the dedicated
Triton forward kernel are optional GPU backends. They preserve original token
identities and are not bitwise equivalent to the author's BF16 probability
cast. The runner applies the same execution backend to both sparse arms.
"""
from __future__ import annotations

import inspect
import types

import numpy as np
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
        if backend not in ("gather", "flex", "triton"):
            raise ValueError("backend must be gather, flex or triton")
        self.sparse, self.backend, self.module = sparse, backend, module
        self.executor = gathered_attention if backend == "gather" else flex_block_attention
        self.original = sparse.attend
        self.had = "attend" in sparse.__dict__
        self.old = sparse.__dict__.get("attend")
        self.group_calls = 0
        self.removed = False
        self.native = module.masked_attention
        self._plans = {}
        self._layout = None
        self.plan_builds = self.plan_hits = self.plan_invalidations = 0
        self.layout_invalidations = 0
        self.peak_index_bytes = 0
        if backend == "triton":
            if sparse.recorded_rows != "all" or sparse.dense_quadrants:
                raise ValueError("triton integration requires frozen all-row masks without dense quadrants")
            if sparse.head_group < 1:
                raise ValueError("head_group must be positive")
            # Import only our dispatch, not Triton itself, until a kernel call.
            from .kernels import prepare_plan, sparse_attention
            self.prepare_plan, self.run_plan = prepare_plan, sparse_attention

        def wrapper(instance, *args, **kwargs):
            if self.backend == "triton":
                # Instance-only dispatch: the native teacher, warmup processor
                # and unrelated requests never see a replaced module function.
                return self._attend_recorded(*args, **kwargs)
            # The author executes requests sequentially. Never leave the global
            # binding modified across calls, shadow replays or failures.
            before = module.masked_attention
            module.masked_attention = self._execute
            try:
                return self.original(*args, **kwargs)
            finally:
                module.masked_attention = before
        sparse.attend = types.MethodType(wrapper, sparse)

    def _check_layout(self, tiling):
        """Original Tiling is CPU metadata; changes invalidate every route plan.

        Tensor versions alone are insufficient for inference tensors and numpy
        aliases. CPU content snapshots detect both replacement and in-place
        mutation, without copying a GPU tensor or synchronizing a CUDA stream.
        """
        ids, sources = tiling.block_id, tiling.block_source
        if ids.device.type != "cpu" or sources.device.type != "cpu":
            raise ValueError("triton recorded-route integration requires the author's CPU Tiling metadata")
        if (ids.ndim != 1 or sources.shape != (tiling.num_blocks,)
                or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("invalid original Tiling metadata")
        same = (self._layout is not None and self._layout[0] == tiling.num_blocks
                and torch.equal(ids, self._layout[1]) and torch.equal(sources, self._layout[2]))
        if not same:
            if self._layout is not None:
                self.layout_invalidations += 1
                self.plan_invalidations += len(self._plans)
            self._plans.clear()
            self._layout = (tiling.num_blocks, ids.clone(), sources.clone())

    def _recorded_plan(self, layer, start, heads, tiling, device):
        key = (layer, start, str(device))
        packed = self.sparse.recorded.get((layer, start))
        expected = (heads, tiling.num_blocks, (tiling.num_blocks + 7) // 8)
        if packed is None:
            raise RuntimeError("triton sparse call requires a completed warmup route for every head group")
        if not isinstance(packed, np.ndarray) or packed.dtype != np.uint8 or packed.shape != expected:
            raise ValueError(f"recorded mask must have uint8 packed shape {expected}")
        cached = self._plans.get(key)
        # Refresh can replace the array or edit its bytes. A CPU comparison of
        # already-packed masks handles both, including torch inference mode.
        if cached is not None and np.array_equal(cached[0], packed):
            self.plan_hits += 1
            return cached[1], cached[2]
        snapshot = packed.copy()
        mask = torch.from_numpy(np.unpackbits(snapshot, axis=-1, count=tiling.num_blocks)).bool()
        plan = self.prepare_plan(tiling.block_id, mask, device=device)
        # Retain the author's density definition, evaluating its reductions on
        # CPU only when a mask changes. Subsequent GPU calls reuse these scalars.
        density = self.module.pair_density(mask, tiling)
        self._plans[key] = (snapshot, plan, density)
        self.plan_builds += 1
        self.plan_invalidations += int(cached is not None)
        self.peak_index_bytes = max(self.peak_index_bytes, self._index_bytes())
        return plan, density

    def _index_bytes(self):
        return sum(entry[1].metadata()["index_bytes"] for entry in self._plans.values())

    @torch.no_grad()
    def _attend_recorded(self, layer, query, key, value):
        """Execute the pinned warmup-mask contract with cached compact indices."""
        if (query.ndim != 4 or query.shape[0] != 1
                or key.shape != query.shape or value.shape != query.shape):
            raise ValueError("expected matching [1, tokens, heads, head_dim] tensors")
        if self.sparse.recorded_rows != "all" or self.sparse.dense_quadrants:
            raise ValueError("triton integration requires frozen all-row masks without dense quadrants")
        if self.sparse.dense_rows is not None and self.sparse.dense_rows() is not None:
            raise ValueError("dynamic dense-row overrides need a separately prepared route plan")
        tiling = self.sparse.tiling_of()
        self._check_layout(tiling)
        if len(tiling.block_id) != query.shape[1]:
            raise ValueError("Tiling token count differs from attention input")
        q, k, v = (x[0].transpose(0, 1) for x in (query, key, value))
        outputs, densities = [], {}
        for start in range(0, q.shape[0], self.sparse.head_group):
            stop = min(start + self.sparse.head_group, q.shape[0])
            plan, density = self._recorded_plan(layer, start, stop - start, tiling, q.device)
            outputs.append(self.run_plan(q[start:stop], k[start:stop], v[start:stop], plan))
            self.group_calls += 1
            for name, number in density.items():
                densities[name] = densities.get(name, 0.0) + number * (stop - start) / q.shape[0]
        result = torch.cat(outputs, 0).transpose(0, 1)[None]
        for name, number in densities.items():
            self.sparse.density_sum[name] += number
        self.sparse.sparse_calls += 1
        return result

    def _execute(self, *args, **kwargs):
        out = self.executor(*args, **kwargs)
        self.group_calls += 1
        return out

    def report(self):
        return {"backend": self.backend, "head_group_calls": self.group_calls,
                "native_probability_rounding_equivalence": False,
                "actual_skipped_qk_pv": True,
                "route_cache": {"builds": self.plan_builds, "hits": self.plan_hits,
                                "invalidations": self.plan_invalidations,
                                "layout_invalidations": self.layout_invalidations,
                                "entries": len(self._plans), "index_bytes": self._index_bytes(),
                                "peak_index_bytes": self.peak_index_bytes,
                                "validation": "CPU packed-byte and original-layout content snapshots"}
                               if self.backend == "triton" else None,
                "teacher_backend": "author_native_masked",
                "speed_claim": "measure paired request time including compilation and calibration"}

    def remove(self):
        if self.removed:
            return
        if self.had:
            self.sparse.attend = self.old
        elif "attend" in self.sparse.__dict__:
            del self.sparse.attend
        self._plans.clear()
        self._layout = None
        self.removed = True
