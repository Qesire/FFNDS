"""Fixed-query recurrence. Match _triton._sparse_forward's arithmetic.

MODE 0 starts from empty. MODE 1 runs the unchanged route and saves the
unrounded FP32 state immediately BEFORE each visible actor and at the end.
MODE 2 resumes at the first visible changed edge, including that edge.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _save(Mass, Numerator, slot, ids, valid, peak, z, u, HR: tl.constexpr, D: tl.constexpr):
    offset = slot * HR + ids
    tl.store(Mass + 2 * offset, peak, mask=valid)
    tl.store(Mass + 2 * offset + 1, z, mask=valid)
    tl.store(Numerator + offset[:, None] * D + tl.arange(0, D)[None, :], u, mask=valid[:, None])


@triton.jit
def _reader(
    Q,
    K,
    V,
    Rows,
    Counts,
    QIds,
    Ptr,
    Cols,
    Owner,
    Alt,
    Cuts,
    Actions,
    Mass,
    Numerator,
    Out,
    H: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    MODE: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    head = row // T
    rr = tl.arange(0, B)
    dd = tl.arange(0, D)
    qr = tl.load(QIds + (row % T) * M + tl.arange(0, M))
    valid = qr >= 0
    ids = head * R + tl.maximum(qr, 0)
    q = tl.load(Q + ids[:, None] * D + dd[None, :], mask=valid[:, None], other=0)
    start = tl.load(Ptr + row)
    end = tl.load(Ptr + row + 1)
    if MODE == 2:
        start = end
        slot = tl.full((), G, tl.int32)
        for g in tl.static_range(G):
            edge = tl.load(Cuts + row * G + g)
            active = tl.load(Actions + batch * (G + 1) + g)
            take = (active != 0) & (edge < start)
            start = tl.where(take, edge, start)
            slot = tl.where(take, g, slot)
        offset = slot * (H * R) + ids
        maximum = tl.load(Mass + 2 * offset, mask=valid, other=-float("inf"))
        total = tl.load(Mass + 2 * offset + 1, mask=valid, other=0.0)
        accum = tl.load(Numerator + offset[:, None] * D + dd[None, :], mask=valid[:, None], other=0.0)
    else:
        maximum = tl.full((M,), -float("inf"), tl.float32)
        total = tl.zeros((M,), tl.float32)
        accum = tl.zeros((M, D), tl.float32)
    for edge in range(start, end):
        tile = tl.load(Cols + edge)
        group = tl.load(Owner + tile)
        if MODE == 1:
            if group < G:
                _save(Mass, Numerator, group, ids, valid, maximum, total, accum, H * R, D)
        n_key = tl.load(Counts + tile)
        ki = tl.load(Rows + tile * B + rr)
        if MODE != 1:
            choice = tl.load(Actions + batch * (G + 1) + group)
            idx = tl.load(Alt + tile)
            ki = tl.where(choice > 0, idx + (choice - 1) * B + rr, ki)
        col = (head * N + ki).to(tl.int64)
        k = tl.load(K + col[None, :] * D + dd[:, None], mask=rr[None, :] < n_key, other=0)
        value = tl.load(V + col[:, None] * D + dd[None, :], mask=rr[:, None] < n_key, other=0)
        logits = tl.dot(q, k) * SCALE_LOG2
        logits = tl.where(rr[None, :] < n_key, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        rescale = tl.exp2(maximum - new_max)
        exponent = tl.exp2(logits - new_max[:, None])
        total = total * rescale + tl.sum(exponent, 1)
        accum = accum * rescale[:, None]
        accum = tl.dot(exponent.to(value.dtype), value, accum)
        maximum = new_max
    if MODE == 1:
        _save(Mass, Numerator, G, ids, valid, maximum, total, accum, H * R, D)
    divisor = tl.where(total > 0, total, 1.0)
    result = accum / divisor[:, None]
    tl.store(Out + (batch * H * R + ids[:, None]) * D + dd[None, :], result, mask=valid[:, None])


def launch(plan, actions, mode):
    h, r, d = plan.q.shape
    t, m = plan.qids.shape
    count = len(actions)
    out = torch.empty((count, h, r, d), dtype=plan.q.dtype, device=plan.q.device)
    _reader[(t * h, count)](
        plan.q,
        plan.k,
        plan.v,
        plan.rows,
        plan.counts,
        plan.qids,
        plan.ptr,
        plan.cols,
        plan.owner,
        plan.alt,
        plan.cuts,
        actions,
        plan.mass,
        plan.numerator,
        out,
        h,
        r,
        plan.k.size(1),
        t,
        d,
        len(plan.sizes),
        d**-0.5 * 1.4426950408889634,
        mode,
        m,
        64,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=True,
    )
    return out
