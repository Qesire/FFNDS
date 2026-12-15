"""Tensor primitives for controlled H3 author-vs-functional-routing experiments.

No model or author-package import occurs here. Weight matrices use torch.nn.Linear
layout (out_features, in_features). Token positions and RoPE are the caller's
responsibility: q/k passed here must already have the ORIGINAL norm and rotation.

Two numerical contracts are deliberately separate:
* masked_row_attention reproduces the author's masked PyTorch path: native-dtype
  QK and scaling, FP32 softmax, cast probabilities to q.dtype, then native PV.
* ScaledZU describes unquantized exponential sums over those logits. Additive
  Z/U identities do NOT reproduce the per-token BF16 probability cast bitwise.
  Recheck selected candidates with masked_row_attention / the original model.

The RMS/SwiGLU reparameterization is an identity over real arithmetic. A different
GEMM order and a chosen compute_dtype introduce rounding differences; the result
reports the action-span residual and must not be labelled bitwise native BF16.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RowSwapResult:
    baseline_output: torch.Tensor
    candidate_output: torch.Tensor
    delta: torch.Tensor
    candidate_keep: torch.Tensor


@dataclass(frozen=True)
class BlockSwapResult:
    mask: torch.Tensor
    before_token_pairs: int
    after_token_pairs: int
    query_tokens: int
    removed_key_tokens: int
    added_key_tokens: int


@dataclass(frozen=True)
class ScaledZU:
    """Z=exp(log_scale)*mass, U=exp(log_scale)*value_sum, per query/head.

    Shapes: log_scale,mass [..., Q]; value_sum [..., Q, value_dim].
    Empty source partitions have mass/value_sum=0 and log_scale=-inf.
    """
    log_scale: torch.Tensor
    mass: torch.Tensor
    value_sum: torch.Tensor


class ZUCancellationError(ValueError):
    """A total-minus-old subtraction cannot safely recover the complement."""


@dataclass(frozen=True)
class ModalObjective:
    total: torch.Tensor
    per_modality: dict[int, torch.Tensor]
    token_counts: dict[int, int]


@dataclass(frozen=True)
class AmortizedTailResult:
    output: torch.Tensor
    reference_output: torch.Tensor
    ranks: torch.Tensor
    basis: torch.Tensor
    coordinates: torch.Tensor
    span_max_abs_error: torch.Tensor
    span_max_relative_error: torch.Tensor
    dense_projection_macs: int
    amortized_projection_macs: int
    projection_mac_ratio: float
    reference_projection_macs: int
    total_projection_macs: int
    total_projection_mac_ratio: float
    compute_dtype: str

    @property
    def rank(self) -> int:
        return int(self.ranks.max().item()) if self.ranks.numel() else 0

    @property
    def reconstruction_error(self) -> torch.Tensor:
        return self.span_max_abs_error


def _require_float(x: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(x) or not x.is_floating_point():
        raise TypeError(f"{name} must be a floating-point torch tensor")


def _qkv_shapes(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    for x, name in ((q, "q"), (k, "k"), (v, "v")):
        _require_float(x, name)
        if x.ndim < 2:
            raise ValueError(f"{name} needs token and feature dimensions")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("incompatible q/k feature or k/v token dimensions")
    if len({q.device, k.device, v.device}) != 1:
        raise ValueError("q, k and v must be on the same device")
    if len({q.dtype, k.dtype, v.dtype}) != 1:
        raise ValueError("q, k and v must have the same native dtype")
    torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])


def _keep_like(keep: torch.Tensor | None, logits: torch.Tensor) -> torch.Tensor:
    if keep is None:
        return torch.ones(logits.shape, dtype=torch.bool, device=logits.device)
    if keep.dtype != torch.bool:
        raise TypeError("keep must be a boolean token mask")
    return torch.broadcast_to(keep.to(device=logits.device), logits.shape)


def attention_logits(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Native-dtype QK and scaling, including BF16 rounding of both operations."""
    if q.ndim < 2 or k.ndim < 2 or q.shape[-1] != k.shape[-1]:
        raise ValueError("incompatible q/k shapes")
    if q.dtype != k.dtype or q.device != k.device:
        raise ValueError("q and k must have the same dtype and device")
    return (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)


def _attention_from_logits(
    logits: torch.Tensor, v: torch.Tensor, keep: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.shape[-1] == 0 or not bool(keep.any(dim=-1).all()):
        raise ValueError("every attention row must retain at least one key")
    masked = logits.masked_fill(~keep, float("-inf"))
    probs = torch.softmax(masked.float(), dim=-1)
    if not bool(torch.isfinite(probs).all()):
        raise ValueError("non-finite probabilities; inspect the native logits")
    return probs.to(logits.dtype) @ v, probs


def masked_row_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    keep: torch.Tensor | None = None, *,
    return_probabilities: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact reference masked-row backend for supplied native q/k/v tensors.

    q: [..., Q, d], k: [..., K, d], v: [..., K, dv].
    Leading dimensions normally enumerate heads. keep broadcasts to [..., Q,K].
    Returned probabilities, when requested, are FP32 before the native-dtype cast.
    """
    _qkv_shapes(q, k, v)
    logits = attention_logits(q, k)
    out, probs = _attention_from_logits(logits, v, _keep_like(keep, logits))
    return (out, probs) if return_probabilities else out


def _indices(values: Sequence[int] | torch.Tensor, limit: int, name: str) -> list[int]:
    if torch.is_tensor(values):
        if values.ndim != 1 or values.dtype == torch.bool or values.is_floating_point():
            raise TypeError(f"{name} must be a one-dimensional integer index collection")
        values = values.detach().cpu().tolist()
    result = list(values)
    if any(isinstance(i, bool) or not isinstance(i, int) for i in result):
        raise TypeError(f"{name} must contain integer indices")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicates")
    if any(i < 0 or i >= limit for i in result):
        raise IndexError(f"{name} contains an out-of-range index")
    return result


def swap_row_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    baseline_keep: torch.Tensor,
    drop_indices: Sequence[int] | torch.Tensor,
    add_indices: Sequence[int] | torch.Tensor,
) -> RowSwapResult:
    """Recompute a same-token-cost swap for one head/query-block slice.

    The same key-index swap applies to all supplied query rows / heads. Call this
    with only the CURRENT head being changed; subsequent WO/FFN can affect every
    NEXT head. This function recomputes softmax/PV after the swap. It intentionally
    does not use a real-arithmetic mass formula to fake exact BF16 semantics.
    """
    _qkv_shapes(q, k, v)
    drop = _indices(drop_indices, k.shape[-2], "drop_indices")
    add = _indices(add_indices, k.shape[-2], "add_indices")
    if not drop or len(drop) != len(add) or set(drop) & set(add):
        raise ValueError("a swap needs nonempty disjoint equal-token-count index sets")
    logits = attention_logits(q, k)
    before = _keep_like(baseline_keep, logits)
    if not bool(before[..., drop].all()) or bool(before[..., add].any()):
        raise ValueError("drop keys must be retained and add keys absent in every supplied row")
    after = before.clone()
    after[..., drop] = False
    after[..., add] = True
    base, _ = _attention_from_logits(logits, v, before)
    candidate, _ = _attention_from_logits(logits, v, after)
    delta_dtype = torch.float64 if candidate.dtype == torch.float64 else torch.float32
    return RowSwapResult(base, candidate, candidate.to(delta_dtype) - base.to(delta_dtype), after)


def _valid_block_metadata(
    mask: torch.Tensor, block_sizes: torch.Tensor, protected_blocks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if mask.dtype != torch.bool or mask.ndim != 3 or mask.shape[-1] != mask.shape[-2]:
        raise ValueError("mask must be boolean [heads, query_blocks, key_blocks]")
    n = mask.shape[-1]
    sizes = torch.as_tensor(block_sizes, device=mask.device)
    if sizes.ndim != 1 or sizes.numel() != n or sizes.dtype == torch.bool or sizes.is_floating_point():
        raise TypeError("block_sizes must contain one integer size per block")
    sizes = sizes.to(torch.int64)
    if not bool((sizes > 0).all()):
        raise ValueError("all real blocks must have positive token counts")
    protected = torch.as_tensor(protected_blocks, device=mask.device)
    if protected.dtype != torch.bool or protected.shape != (n,):
        raise TypeError("protected_blocks must be boolean [blocks]")
    if not bool(mask.diagonal(dim1=-2, dim2=-1).all()):
        raise ValueError("the baseline must already retain every diagonal tile")
    if not bool(mask[:, protected, :].all()) or not bool(mask[:, :, protected].all()):
        raise ValueError("the baseline violates protected query rows or key columns")
    return sizes, protected


def block_token_pair_count(mask: torch.Tensor, block_sizes: torch.Tensor) -> int:
    """Exact sum over heads, including ragged tiles; not head-averaged density."""
    if mask.dtype != torch.bool or mask.ndim != 3 or mask.shape[-1] != mask.shape[-2]:
        raise ValueError("mask must be boolean [H,T,T]")
    sizes = torch.as_tensor(block_sizes, device=mask.device)
    if sizes.ndim != 1 or sizes.numel() != mask.shape[-1] or sizes.is_floating_point():
        raise ValueError("block_sizes must be integer [T]")
    if not bool((sizes > 0).all()):
        raise ValueError("block_sizes must be positive")
    sizes = sizes.to(torch.int64)
    return int((mask.to(torch.int64) * sizes[None, :, None] * sizes[None, None, :]).sum().item())


def validate_block_swap(
    block_mask: torch.Tensor, *, head: int, query_block: int,
    drop_blocks: Sequence[int] | torch.Tensor,
    add_blocks: Sequence[int] | torch.Tensor,
    block_sizes: torch.Tensor, protected_blocks: torch.Tensor,
) -> BlockSwapResult:
    """Return a new valid mask; preserve P rows, P columns, diagonal and exact pairs.

    Multi-block replacement must preserve both tile count and valid token pairs.
    Equality of the number of block ids alone is insufficient for ragged edges.
    """
    sizes, protected = _valid_block_metadata(block_mask, block_sizes, protected_blocks)
    h, n, _ = block_mask.shape
    if not (0 <= head < h and 0 <= query_block < n):
        raise IndexError("head or query_block is out of range")
    if bool(protected[query_block]):
        raise ValueError("cannot edit a protected query block")
    drop = _indices(drop_blocks, n, "drop_blocks")
    add = _indices(add_blocks, n, "add_blocks")
    if not drop or len(drop) != len(add) or set(drop) & set(add):
        raise ValueError("replacement block sets must be nonempty, disjoint and preserve tile count")
    if query_block in drop or bool(protected[drop + add].any()):
        raise ValueError("cannot replace a diagonal or protected-column edge")
    if not bool(block_mask[head, query_block, drop].all()) or bool(block_mask[head, query_block, add].any()):
        raise ValueError("drop blocks must be retained and add blocks absent")
    removed, added = int(sizes[drop].sum().item()), int(sizes[add].sum().item())
    if removed != added:
        raise ValueError(f"ragged-block token-pair budget changes: {removed} -> {added} key tokens")
    result = block_mask.clone()
    result[head, query_block, drop] = False
    result[head, query_block, add] = True
    before = block_token_pair_count(block_mask, sizes)
    after = block_token_pair_count(result, sizes)
    if before != after:
        raise AssertionError("internal error: unequal token-pair budget")
    _valid_block_metadata(result, sizes, protected)
    return BlockSwapResult(result, before, after, int(sizes[query_block]), removed, added)


def scaled_zu(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    keep: torch.Tensor | None = None, *,
    accum_dtype: torch.dtype = torch.float32,
) -> ScaledZU:
    """Stable unquantized Z/U over native-dtype QK logits for a source partition.

    This uses exp/log-scale and accum_dtype PV, not per-token rounded probabilities.
    It is mathematically additive across partitions. A final original-backend
    recheck is required when its scores choose between BF16 candidates.
    """
    _qkv_shapes(q, k, v)
    if accum_dtype not in (torch.float32, torch.float64):
        raise ValueError("Z/U accumulation requires FP32 or FP64")
    logits = attention_logits(q, k).to(accum_dtype)
    prefix = logits.shape[:-1]
    if logits.shape[-1] == 0:
        return ScaledZU(torch.full(prefix, -math.inf, dtype=accum_dtype, device=q.device),
                        torch.zeros(prefix, dtype=accum_dtype, device=q.device),
                        torch.zeros((*prefix, v.shape[-1]), dtype=accum_dtype, device=q.device))
    mask = _keep_like(keep, logits)
    masked = logits.masked_fill(~mask, -math.inf)
    maximum = masked.amax(dim=-1)
    finite = torch.isfinite(maximum)
    safe_maximum = torch.where(finite, maximum, torch.zeros_like(maximum))
    exp = torch.exp(masked - safe_maximum[..., None])
    mass = exp.sum(dim=-1)
    values = exp @ v.to(accum_dtype)
    if not bool(torch.isfinite(mass).all()) or not bool(torch.isfinite(values).all()):
        raise ValueError("non-finite Z/U statistics")
    return ScaledZU(maximum, mass, values)


def _align_zu(parts: Sequence[ScaledZU]):
    if not parts:
        raise ValueError("at least one source partition is required")
    device = parts[0].mass.device
    dtype = parts[0].mass.dtype
    width = parts[0].value_sum.shape[-1]
    shapes = []
    for p in parts:
        if p.log_scale.shape != p.mass.shape or p.value_sum.shape[:-1] != p.mass.shape:
            raise ValueError("incompatible ScaledZU shapes")
        if p.value_sum.shape[-1] != width:
            raise ValueError("different ScaledZU value dimensions")
        if any(t.device != device for t in (p.log_scale, p.mass, p.value_sum)):
            raise ValueError("ScaledZU terms must share a device")
        if not bool((p.mass >= 0).all()) or not bool(torch.isfinite(p.mass).all()):
            raise ValueError("ScaledZU mass must be finite and nonnegative")
        if not bool(torch.isfinite(p.value_sum).all()):
            raise ValueError("ScaledZU values must be finite")
        if not bool((torch.isfinite(p.log_scale) | (p.mass == 0)).all()):
            raise ValueError("positive ScaledZU mass needs a finite log_scale")
        dtype = torch.promote_types(dtype, p.mass.dtype)
        shapes.append(p.mass.shape)
    prefix = torch.broadcast_shapes(*shapes)
    aligned = [(p.log_scale.to(dtype).expand(prefix), p.mass.to(dtype).expand(prefix),
                p.value_sum.to(dtype).expand(*prefix, width)) for p in parts]
    return aligned, prefix, width, dtype, device


def _rescale(scale: torch.Tensor, reference: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    active = (mass > 0) & torch.isfinite(reference)
    diff = torch.where(active, scale, torch.zeros_like(scale)) - torch.where(
        active, reference, torch.zeros_like(reference))
    return torch.where(active, torch.exp(diff), torch.zeros_like(diff))


def merge_zu(parts: Sequence[ScaledZU]) -> ScaledZU:
    """Add positive source contributions with a common safe logarithmic scale.

    Leading candidate dimensions broadcast; no total-minus-old cancellation occurs.
    """
    aligned, _, _, _, _ = _align_zu(parts)
    reference = torch.stack([
        torch.where(m > 0, s, torch.full_like(s, -math.inf)) for s, m, _ in aligned
    ]).amax(dim=0)
    masses, values = [], []
    for scale, mass, value in aligned:
        factor = _rescale(scale, reference, mass)
        masses.append(mass * factor)
        values.append(value * factor[..., None])
    return ScaledZU(reference, torch.stack(masses).sum(0), torch.stack(values).sum(0))


def replace_zu(
    total: ScaledZU, old: ScaledZU, new: ScaledZU, *,
    remaining: ScaledZU | None = None, cancellation_rtol: float = 1e-6,
) -> ScaledZU:
    """Replace a genuine source subset, with an explicit cancellation guard.

    Prefer computing remaining directly from unchanged source rows once. With
    that argument this is simply merge_zu([remaining,new]); caller is responsible
    for remaining being the actual complement of old in total. Without it, total
    and old must be consistent and well conditioned. Near cancellation raises
    rather than pretending that a lost complement is exactly zero.
    """
    if remaining is not None:
        return merge_zu([remaining, new])
    if cancellation_rtol < 0 or not math.isfinite(cancellation_rtol):
        raise ValueError("cancellation_rtol must be finite and nonnegative")
    aligned, _, _, dtype, _ = _align_zu([total, old])
    ts, tm, tv = aligned[0]
    os, om, ov = aligned[1]
    reference = torch.maximum(torch.where(tm > 0, ts, torch.full_like(ts, -math.inf)),
                              torch.where(om > 0, os, torch.full_like(os, -math.inf)))
    tf, of = _rescale(ts, reference, tm), _rescale(os, reference, om)
    tz, oz = tm * tf, om * of
    rem = tz - oz
    allowance = 8 * torch.finfo(dtype).eps * (tz.abs() + oz.abs())
    if bool((rem < -allowance).any()):
        raise ValueError("old contribution exceeds total; inputs are not a valid replacement")
    risky = (oz > 0) & (rem <= cancellation_rtol * (tz.abs() + oz.abs()))
    if bool(risky.any()):
        raise ZUCancellationError("total-old loses the complement; supply independently accumulated remaining")
    rem = rem.clamp_min(0)
    rv = tv * tf[..., None] - ov * of[..., None]
    complement = ScaledZU(torch.where(rem > 0, reference, torch.full_like(reference, -math.inf)), rem, rv)
    return merge_zu([complement, new])


def zu_output(stats: ScaledZU) -> torch.Tensor:
    _align_zu([stats])
    if not bool((stats.mass > 0).all()):
        raise ValueError("cannot read an empty Z/U total")
    return stats.value_sum / stats.mass[..., None]


def modal_state_objective(
    candidate_state: torch.Tensor, reference_state: torch.Tensor, *,
    modality_ids: torch.Tensor,
    modality_weights: Mapping[int, float] | torch.Tensor | None = None,
    normalization: str = "relative_squared", eps: float = 1e-12,
    compute_dtype: torch.dtype = torch.float32,
) -> ModalObjective:
    """Score complete states [P,D] or candidate batches [...,P,D], per modality.

    Each present modality is reduced independently, then nonnegative modality
    weights are averaged. Reader train/heldout slicing belongs to the caller.
    No claim is made that a chosen reader subset represents unobserved readers.
    """
    _require_float(candidate_state, "candidate_state")
    _require_float(reference_state, "reference_state")
    if reference_state.ndim != 2 or candidate_state.shape[-2:] != reference_state.shape:
        raise ValueError("reference_state must be [P,D], candidate_state [...,P,D]")
    if candidate_state.device != reference_state.device:
        raise ValueError("candidate/reference states need the same device")
    if normalization not in ("relative_squared", "mean_squared"):
        raise ValueError("unknown normalization")
    if eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be positive and finite")
    ids = torch.as_tensor(modality_ids, device=candidate_state.device)
    if ids.ndim != 1 or ids.numel() != reference_state.shape[0] or ids.is_floating_point() or ids.dtype == torch.bool:
        raise TypeError("modality_ids must be integer [P]")
    if not ids.numel() or bool((ids < 0).any()):
        raise ValueError("at least one reader with a nonnegative modality id is required")
    cand, ref = candidate_state.to(compute_dtype), reference_state.to(compute_dtype)
    if not bool(torch.isfinite(cand).all()) or not bool(torch.isfinite(ref).all()):
        raise ValueError("cannot score non-finite states")
    per, counts, weighted, weight_sum = {}, {}, [], 0.0
    for ident in sorted(int(x) for x in ids.unique().tolist()):
        selected = ids == ident
        diff = cand[..., selected, :] - ref[selected]
        numerator = diff.square().sum(dim=(-2, -1))
        counts[ident] = int(selected.sum().item())
        if normalization == "relative_squared":
            denominator = ref[selected].square().sum().clamp_min(eps)
        else:
            denominator = counts[ident] * reference_state.shape[-1]
        loss = numerator / denominator
        per[ident] = loss
        if modality_weights is None:
            weight = 1.0
        elif torch.is_tensor(modality_weights):
            if modality_weights.ndim != 1 or ident >= modality_weights.numel():
                raise ValueError("modality weight tensor is not indexed by every present id")
            weight = float(modality_weights[ident].item())
        else:
            if ident not in modality_weights:
                raise ValueError(f"missing weight for present modality {ident}")
            weight = float(modality_weights[ident])
        if weight < 0 or not math.isfinite(weight):
            raise ValueError("modality weights must be finite and nonnegative")
        weighted.append(weight * loss)
        weight_sum += weight
    if weight_sum <= 0:
        raise ValueError("at least one present modality must have positive weight")
    return ModalObjective(torch.stack(weighted).sum(0) / weight_sum, per, counts)


def _project_all_heads(
    readout: torch.Tensor, out_weight: torch.Tensor, attention_gate: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    if readout.ndim < 3:
        raise ValueError("readout must be [H,P,d] or [...,H,P,d]")
    heads, rows, dim = readout.shape[-3:]
    if out_weight.ndim != 2 or out_weight.shape[1] != heads * dim:
        raise ValueError("WO width must cover ALL supplied next heads")
    merged = readout.transpose(-3, -2).reshape(*readout.shape[:-3], rows, heads * dim)
    projected = F.linear(merged.to(compute_dtype), out_weight.to(compute_dtype))
    return projected * attention_gate.to(device=projected.device, dtype=compute_dtype)


def next_reader_objective(
    candidate_readout: torch.Tensor, reference_readout: torch.Tensor, *,
    out_weight: torch.Tensor, attention_gate: torch.Tensor,
    modality_ids: torch.Tensor,
    modality_weights: Mapping[int, float] | torch.Tensor | None = None,
    normalization: str = "relative_squared", eps: float = 1e-12,
    compute_dtype: torch.dtype = torch.float32,
) -> ModalObjective:
    """Gated-WO diagnostic on ALL next heads, not a complete next-block loss.

    For a full next-block loss execute its actual residual/norm/Ada/FFN, then call
    modal_state_objective. In particular, do not add a dense residual to a changed
    reader state merely because its attention projection has been estimated.
    """
    if reference_readout.ndim != 3 or candidate_readout.shape[-3:] != reference_readout.shape:
        raise ValueError("reference_readout [H,P,d], candidates [...,H,P,d] must match")
    candidate = _project_all_heads(candidate_readout, out_weight, attention_gate, compute_dtype)
    reference = _project_all_heads(reference_readout, out_weight, attention_gate, compute_dtype)
    return modal_state_objective(candidate, reference, modality_ids=modality_ids,
                                modality_weights=modality_weights, normalization=normalization,
                                eps=eps, compute_dtype=compute_dtype)


def _tail_shape_check(z, norm_weight, scale, shift, gate, w_gate, w_up, w_down):
    _require_float(z, "z")
    dim = z.shape[-1]
    if norm_weight.shape != (dim,):
        raise ValueError("norm_weight must be [D]")
    if w_gate.ndim != 2 or w_gate.shape[1] != dim or w_up.shape != w_gate.shape:
        raise ValueError("gate/up weights must both be [F,D]")
    if w_down.shape != (dim, w_gate.shape[0]):
        raise ValueError("down weight must be [D,F]")
    for x in (scale, shift, gate):
        if torch.broadcast_shapes(z.shape, x.shape) != z.shape:
            raise ValueError("Ada/gate parameters must broadcast to the row states")


def rms_swiglu_tail(
    z: torch.Tensor, *, norm_weight: torch.Tensor, eps: float,
    scale: torch.Tensor, shift: torch.Tensor, gate: torch.Tensor,
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
) -> torch.Tensor:
    """Original row-local RMS/Ada/SwiGLU/gated-residual tail, without biases.

    Uses torch RMSNorm and the supplied dtypes without pretending a new GEMM order
    is native. W_gate is the SiLU branch; W_up is the multiplicative linear branch.
    """
    _tail_shape_check(z, norm_weight, scale, shift, gate, w_gate, w_up, w_down)
    if eps <= 0:
        raise ValueError("RMS epsilon must be positive")
    n = F.rms_norm(z, (z.shape[-1],), norm_weight, eps)
    n = n * (1 + scale) + shift
    h = F.silu(F.linear(n, w_gate)) * F.linear(n, w_up)
    return z + gate * F.linear(h, w_down)


def amortized_rms_swiglu_tail(
    z0: torch.Tensor, deltas: torch.Tensor, *,
    norm_weight: torch.Tensor, eps: float,
    scale: torch.Tensor, shift: torch.Tensor, gate: torch.Tensor,
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    basis: torch.Tensor | None = None, coords: torch.Tensor | None = None,
    reference_preactivations: tuple[torch.Tensor, torch.Tensor] | None = None,
    reference_state: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype | None = None,
    rank_rtol: float | None = None, span_rtol: float | None = None,
    span_atol: float = 0.0,
) -> AmortizedTailResult:
    """Finite-action RMS closure and exact-in-real-arithmetic up amortization.

    z0 [M,D], deltas [R,M,D]. Optional basis [M,D,r] (or shared [D,r])
    and coordinates [R,M,r] must reconstruct deltas to the stated tolerance.
    Without a basis an ACTUAL candidate SVD is used, with its measured residual.
    Never assume the real-softmax J-atom rank survives BF16 probability rounding.

    Computation uses compute_dtype, then output_dtype (default z0.dtype). Native
    BF16 output equivalence must be checked separately. Optional reference caches
    must use the same parameters and compute_dtype. Otherwise their projections
    are recomputed and counted separately from the candidate-only cost formula.
    Weight casts, SVD, norm statistics, memory and future-reader work are excluded
    from both MAC estimates.
    """
    if z0.ndim != 2 or deltas.ndim != 3 or deltas.shape[1:] != z0.shape:
        raise ValueError("z0 must be [M,D], deltas [R,M,D]")
    if deltas.shape[0] == 0 or z0.shape[0] == 0:
        raise ValueError("need at least one candidate and one row")
    if z0.device != deltas.device:
        raise ValueError("z0 and deltas must share a device")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("amortization statistics require FP32 or FP64")
    _tail_shape_check(z0, norm_weight, scale, shift, gate, w_gate, w_up, w_down)
    if eps <= 0 or span_atol < 0:
        raise ValueError("eps must be positive; span_atol nonnegative")
    unit = torch.finfo(compute_dtype).eps
    rank_rtol = (32 * unit) if rank_rtol is None else rank_rtol
    span_rtol = (256 * unit) if span_rtol is None else span_rtol
    if rank_rtol < 0 or span_rtol < 0:
        raise ValueError("rank/span tolerances must be nonnegative")
    z = z0.to(compute_dtype)
    delta = deltas.to(compute_dtype)
    count, rows, dim = delta.shape
    if basis is None:
        if coords is not None:
            raise ValueError("coords require an explicit basis")
        _, singular, vh = torch.linalg.svd(delta.transpose(0, 1), full_matrices=False)
        ranks = (singular > rank_rtol * singular[:, :1]).sum(-1)
        width = int(ranks.max().item())
        bb = vh[:, :width].transpose(-1, -2)
        cc = torch.einsum("rmd,mds->rms", delta, bb)
    else:
        bb = basis.to(device=z.device, dtype=compute_dtype)
        if bb.ndim == 2:
            bb = bb[None].expand(rows, -1, -1)
        if bb.ndim != 3 or bb.shape[:2] != (rows, dim):
            raise ValueError("basis must be [M,D,r] or [D,r]")
        width = bb.shape[-1]
        if coords is None:
            cc = torch.linalg.lstsq(bb, delta.permute(1, 2, 0)).solution.permute(2, 0, 1)
        else:
            cc = coords.to(device=z.device, dtype=compute_dtype)
        if cc.shape != (count, rows, width):
            raise ValueError("coords must be [R,M,r]")
        ranks = torch.linalg.matrix_rank(bb, rtol=rank_rtol)
    reconstructed = torch.einsum("mds,rms->rmd", bb, cc)
    residual = delta - reconstructed
    abs_error = residual.abs().amax()
    per_vector_error = torch.linalg.vector_norm(residual, dim=-1)
    per_vector_size = torch.linalg.vector_norm(delta, dim=-1)
    allowed = span_atol + span_rtol * per_vector_size
    if bool((per_vector_error > allowed).any()):
        raise ValueError("candidate deltas lie outside the supplied/measured action span")
    relative = per_vector_error / per_vector_size.clamp_min(torch.finfo(compute_dtype).tiny)
    a = norm_weight.to(compute_dtype) * (1 + scale.to(compute_dtype))
    a = torch.broadcast_to(a, z.shape)
    sh = torch.broadcast_to(shift.to(compute_dtype), z.shape)
    gf = torch.broadcast_to(gate.to(compute_dtype), z.shape)
    s0 = (z.square().mean(-1) + eps).sqrt()
    gram = bb.transpose(-1, -2) @ bb
    bz = torch.einsum("mds,md->ms", bb, z)
    cross = 2 * torch.einsum("rms,ms->rm", cc, bz)
    quad = torch.einsum("rmi,mij,rmj->rm", cc, gram, cc)
    zsq = z.square().sum(-1)[None]
    norm_sq = (zsq + cross + quad) / dim
    scale_bound = (zsq + cross.abs() + quad.abs()) / dim
    near_cancellation = norm_sq <= 64 * unit * scale_bound
    if bool(near_cancellation.any()):
        direct = (z[None] + reconstructed).square().mean(-1)
        norm_sq = torch.where(near_cancellation, direct, norm_sq)
    splus = (norm_sq + eps).sqrt()
    xi = torch.cat([cc / splus[..., None], (1 / splus - 1 / s0)[..., None]], dim=-1)
    c_basis = torch.cat([a[..., None] * bb, (a * z)[..., None]], dim=-1)
    wg, wu, wd = (x.to(compute_dtype) for x in (w_gate, w_up, w_down))
    g_basis, u_basis = c_basis.transpose(-1, -2) @ wg.T, c_basis.transpose(-1, -2) @ wu.T
    n0 = a * z / s0[..., None] + sh
    reference_macs = 0
    if reference_preactivations is None:
        g0, u0 = F.linear(n0, wg), F.linear(n0, wu)
        reference_macs += 2 * rows * dim * wg.shape[0]
    else:
        if len(reference_preactivations) != 2:
            raise ValueError("reference_preactivations must be (gate_preact, up_preact)")
        g0, u0 = (x.to(device=z.device, dtype=compute_dtype) for x in reference_preactivations)
        if g0.shape != (rows, wg.shape[0]) or u0.shape != g0.shape:
            raise ValueError("reference preactivations must be [M,F]")
    gr = g0[None] + torch.einsum("rms,msf->rmf", xi, g_basis)
    ur = u0[None] + torch.einsum("rms,msf->rmf", xi, u_basis)
    output = z[None] + reconstructed + gf[None] * F.linear(F.silu(gr) * ur, wd)
    if reference_state is None:
        reference = z + gf * F.linear(F.silu(g0) * u0, wd)
        reference_macs += rows * dim * wg.shape[0]
    else:
        if reference_state.shape != z.shape:
            raise ValueError("reference_state must be [M,D]")
        reference = reference_state.to(device=z.device, dtype=compute_dtype)
    inner, s = wg.shape[0], width + 1
    direct_macs = 3 * count * rows * dim * inner
    amortized_macs = rows * ((2*s + count)*dim*inner + 2*count*s*inner)
    out_dtype = z0.dtype if output_dtype is None else output_dtype
    return AmortizedTailResult(
        output.to(out_dtype), reference.to(out_dtype), ranks, bb, cc,
        abs_error, relative.amax(), direct_macs, amortized_macs,
        amortized_macs/direct_macs, reference_macs, amortized_macs + reference_macs,
        (amortized_macs + reference_macs)/direct_macs, str(compute_dtype),
    )


def tail_parameters_from_h3(
    block, *, scale: torch.Tensor, shift: torch.Tensor, gate: torch.Tensor,
    fused_gate_first: bool,
) -> dict:
    """Duck-typed bias-free H3 adapter; caller must verify fused SwiGLU ordering.

    This deliberately requires fused_gate_first rather than guessing which half
    of a foreign module is the SiLU branch. Does not import any h3attn code.
    """
    norm = block.norm2
    fused, down = block.ff.net[0].proj, block.ff.net[2]
    if fused.bias is not None or down.bias is not None:
        raise ValueError("this adapter supports the bias-free H3 FFN only")
    if fused.weight.shape[0] % 2:
        raise ValueError("fused SwiGLU weight has an odd output width")
    first, second = fused.weight.chunk(2, dim=0)
    wg, wu = (first, second) if fused_gate_first else (second, first)
    return dict(norm_weight=norm.weight, eps=norm.eps, scale=scale, shift=shift, gate=gate,
                w_gate=wg, w_up=wu, w_down=down.weight)

