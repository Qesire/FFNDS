"""Fused sparse QK, online softmax and PV over immutable CSR key tiles.

Algorithm references (independently implemented here):
https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
https://tridao.me/publications/flash2/flash2.pdf
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_forward(
    Q, K, V, Rows, Counts, Ptr, Cols, Out, Lse,
    qh: tl.constexpr, qn: tl.constexpr, qd: tl.constexpr,
    kh: tl.constexpr, kn: tl.constexpr, kd: tl.constexpr,
    vh: tl.constexpr, vn: tl.constexpr, vd: tl.constexpr,
    N: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
    SCALE_LOG2: tl.constexpr, SAVE_LSE: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    rr = tl.arange(0, B)
    dd = tl.arange(0, D)
    n_query = tl.load(Counts + tile)
    qi = tl.load(Rows + tile.to(tl.int64) * B + rr).to(tl.int64)
    q = tl.load(Q + head * qh + qi[:, None] * qn + dd[None, :] * qd,
                mask=rr[:, None] < n_query, other=0)
    row = head * T + tile
    start = tl.load(Ptr + row)
    end = tl.load(Ptr + row + 1)
    maximum = tl.full((B,), -float("inf"), tl.float32)
    total = tl.zeros((B,), tl.float32)
    accum = tl.zeros((B, D), tl.float32)
    for edge in range(start, end):
        key_tile = tl.load(Cols + edge).to(tl.int64)
        n_key = tl.load(Counts + key_tile)
        ki = tl.load(Rows + key_tile * B + rr).to(tl.int64)
        k = tl.load(K + head * kh + dd[:, None] * kd + ki[None, :] * kn,
                    mask=rr[None, :] < n_key, other=0)
        value = tl.load(V + head * vh + ki[:, None] * vn + dd[None, :] * vd,
                        mask=rr[:, None] < n_key, other=0)
        logits = tl.dot(q, k) * SCALE_LOG2
        logits = tl.where(rr[None, :] < n_key, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        rescale = tl.exp2(maximum - new_max)
        exponent = tl.exp2(logits - new_max[:, None])
        total = total * rescale + tl.sum(exponent, 1)
        accum = accum * rescale[:, None]
        accum = tl.dot(exponent.to(value.dtype), value, accum)
        maximum = new_max
    divisor = tl.where(total > 0, total, 1.)
    result = accum / divisor[:, None]
    tl.store(Out + (head * N + qi[:, None]) * D + dd[None, :], result,
             mask=rr[:, None] < n_query)
    if SAVE_LSE:
        # Stored LSE uses natural log; the online reduction uses base two.
        logsum = tl.where(total > 0, (maximum + tl.log2(divisor)) * 0.6931471805599453,
                          -float("inf"))
        tl.store(Lse + head * N + qi, logsum, mask=rr < n_query)


def launch(q, k, v, plan, *, return_lse=False, out=None, lse=None):
    h, n, d = q.shape
    if out is None:
        out = torch.empty((h, n, d), dtype=q.dtype, device=q.device)
    # A pointer is required by the signature even when the store is specialized
    # away. Reusing Out avoids allocating an unused per-token LSE buffer.
    if lse is None:
        lse = torch.empty((h, n), dtype=torch.float32, device=q.device) if return_lse else out
    _sparse_forward[(plan.n_blocks, h)](
        q, k, v, plan.row_indices, plan.counts, plan.row_ptr, plan.col_indices, out, lse,
        *q.stride(), *k.stride(), *v.stride(),
        n, plan.n_blocks, d, d ** -0.5 * 1.4426950408889634,
        return_lse, plan.tile_size, num_warps=4, num_stages=2, enable_fp_fusion=True,
    )
    return (out, lse) if return_lse else out
