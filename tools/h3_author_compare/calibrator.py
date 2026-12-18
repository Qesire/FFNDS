"""A bounded, real-H3 experiment on top of an external author checkout.

The adapter does not implement a substitute H3 model.  It calls the installed
H3 blocks, their projections, and the author's masked attention backend.  Only
the recorded masks of selected layers are changed.  The dense warmup's returned
hidden states are never changed.

The original exact-evaluation path is retained. The functional estimator uses
fixed-reader Z/U, a finite action span, modal constraints, and native finalist
replays. The final whole-block check remains the acceptance authority.
Row-restricted GEMMs can have a different rounding floor from full-sequence
GEMMs; an unchanged-route replay is measured for every coordinate search.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
import types
from typing import Any

import numpy as np
import torch

from .math_ops import masked_row_attention, modal_state_objective
from .functional_runtime import (
    key_moments, interval_boundary, modal_competition, finite_head_outputs,
    finite_tail_estimate, ReaderPartitionTable, ModalMassTable, next_reader_replace, drift_probe,
)


@dataclass(frozen=True)
class CalibrationConfig:
    """All choices are fixed before seeing a request's held-out reader errors.

    Layers and steps are zero based.  With the author's 30-point schedule,
    ``record_step=5`` is the sixth and last dense call, before 23 sparse calls.
    ``candidate_swaps`` is the proposal count per query-block/head coordinate;
    the unchanged route is always an additional choice.
    """

    layers: tuple[int, ...] = (24,)
    record_step: int = 5
    actor_blocks: int = 2
    actor_heads: tuple[int, ...] = (0,)
    candidate_swaps: int = 2
    train_readers_per_modality: int = 8
    heldout_readers_per_modality: int = 8
    selection_seed: int = 0
    min_relative_improvement: float = 0.0
    enabled: bool = True
    # The original exact mechanism recipe remains a control.
    functional_estimator: bool = False
    moment_rank: int = 2
    native_finalists: int = 2
    modal_kl_slack: float = 0.005
    rank_rtol: float = 1e-4
    span_rtol: float = 5e-4
    refresh_check_every: int = 0
    refresh_max_interval: int = 12
    max_refreshes: int = 2
    refresh_probes_per_block: int = 1
    refresh_mass_drop: float = 0.05
    refresh_mass_floor: float = 0.90
    refresh_modal_kl_growth: float = 0.02

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "actor_heads", tuple(self.actor_heads))
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("layers must be a nonempty sequence of distinct layer indices")
        if min(self.layers) < 0 or self.record_step < 0:
            raise ValueError("layer and record_step indices must be nonnegative")
        if not self.actor_heads or len(set(self.actor_heads)) != len(self.actor_heads):
            raise ValueError("actor_heads must contain distinct head indices")
        if min(self.actor_heads) < 0:
            raise ValueError("head indices must be nonnegative")
        for name in ("actor_blocks", "candidate_swaps", "train_readers_per_modality"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.heldout_readers_per_modality < 0:
            raise ValueError("heldout_readers_per_modality cannot be negative")
        if not 0 <= self.min_relative_improvement < 1:
            raise ValueError("min_relative_improvement must lie in [0, 1)")
        if self.moment_rank < 0 or self.native_finalists < 1 or self.refresh_probes_per_block < 1:
            raise ValueError("invalid estimator dimensions")
        if self.refresh_check_every < 0 or self.refresh_max_interval < 1 or self.max_refreshes < 0:
            raise ValueError("invalid refresh schedule")
        if self.refresh_check_every and not self.functional_estimator:
            raise ValueError("adaptive refresh requires functional_estimator")
        if any(not math.isfinite(x) or x < 0 for x in (
                self.modal_kl_slack, self.rank_rtol, self.span_rtol, self.refresh_modal_kl_growth)):
            raise ValueError("estimator tolerances must be finite and nonnegative")
        if not 0 <= self.refresh_mass_drop < 1 or not 0 < self.refresh_mass_floor <= 1:
            raise ValueError("invalid coverage thresholds")


@dataclass
class _BlockInput:
    hidden: torch.Tensor
    temb: torch.Tensor
    indices: torch.Tensor
    rope: tuple[torch.Tensor, torch.Tensor]

    @classmethod
    def from_call(cls, args: tuple, kwargs: dict) -> "_BlockInput":
        names = ("hidden_states", "temb", "adaln_indices", "rotary_emb", "attention_mask")
        values = dict(zip(names, args))
        values.update(kwargs)
        if values.get("attention_mask") is not None:
            raise ValueError("The H3 comparison supports the author's single packed document only")
        if any(name not in values for name in names[:4]):
            raise ValueError("Expected the pinned H3 block forward arguments")
        result = cls(*(values[name] for name in names[:4]))
        if result.hidden.ndim != 3 or result.hidden.shape[0] != 1:
            raise ValueError("Expected one packed H3 request, hidden states [1, N, D]")
        if result.indices.ndim != 1 or result.indices.numel() != result.hidden.shape[1]:
            raise ValueError("AdaLN indices must retain the original token order")
        return result


class _GivenHeads:
    """Feed specified head outputs into the block's own output projection."""

    def __init__(self, heads: torch.Tensor):
        self.heads = heads

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if attention_mask is not None:
            raise ValueError("Unexpected mask in a shadow H3 block")
        # H, rows, d -> 1, rows, H*d.  The actual H3 projection/dropout remain.
        merged = self.heads.transpose(0, 1).unsqueeze(0).flatten(2, 3)
        return attn.to_out[1](attn.to_out[0](merged))


def _shadow_block(block, context: _BlockInput, heads: torch.Tensor,
                  rows: torch.Tensor | None = None, hidden: torch.Tensor | None = None) -> torch.Tensor:
    """Execute the original class forward, bypassing parent offload hooks.

    Calling ``block(...)`` or the instance's wrapped ``block.forward`` here
    could prematurely offload the last member of a two-block residency group.
    The original class forward still runs real norm/Ada/WO/residual/FFN modules.
    """
    original = block.attn.processor
    selected_hidden = context.hidden if hidden is None else hidden
    indices, rope = context.indices, context.rope
    if rows is not None:
        if hidden is None:
            selected_hidden = selected_hidden.index_select(1, rows)
        indices = indices.index_select(0, rows)
        rope = tuple(part.index_select(0, rows) for part in rope)
    block.attn.set_processor(_GivenHeads(heads))
    try:
        return type(block).forward(block, selected_hidden, context.temb, indices, rope)
    finally:
        block.attn.set_processor(original)


def _require_resident(block, device: torch.device, layer: int) -> None:
    mismatches = [(name, str(value.device)) for name, value in
                  list(block.named_parameters()) + list(block.named_buffers())
                  if value.device != device]
    if mismatches:
        raise RuntimeError(
            f"Layer {layer} is not resident on {device}: {mismatches[:3]}. "
            "Use author component placement or a verified two-block offload group "
            "containing both layers; the calibrator does not move hooked modules."
        )


def _project(block, hidden: torch.Tensor, context: _BlockInput, apply_rope,
             rows: torch.Tensor | None = None, need_query: bool = False):
    """Project actual candidate states at their original Ada/RoPE positions."""
    indices, rope = context.indices, context.rope
    if rows is not None:
        indices = indices.index_select(0, rows)
        rope = tuple(part.index_select(0, rows) for part in rope)
    shift, scale, *_ = block.adaln_proj(context.temb)
    normalized = block.norm1(hidden)
    normalized = normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    attn = block.attn
    if attn.fused_projections:
        query, key, value = attn.to_qkv(normalized).chunk(3, dim=-1)
    else:
        query = attn.to_q(normalized) if need_query else None
        key, value = attn.to_k(normalized), attn.to_v(normalized)
    key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
    key = apply_rope(key, *rope)
    value = value.unflatten(-1, (attn.heads, -1))
    if need_query:
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        query = apply_rope(query, *rope)[0].transpose(0, 1).contiguous()
    else:
        query = None
    return query, key[0].transpose(0, 1).contiguous(), value[0].transpose(0, 1).contiguous()


def _reader_split(protected_rows: torch.Tensor, modality_ids: torch.Tensor,
                  config: CalibrationConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic disjoint samples from author-protected rows, by H3 tag."""
    protected_rows, modality_ids = protected_rows.cpu(), modality_ids.cpu()
    generator = torch.Generator().manual_seed(config.selection_seed)
    train, heldout = [], []
    for modality in sorted(set(modality_ids[protected_rows].tolist())):
        available = protected_rows[modality_ids[protected_rows] == modality]
        available = available[torch.randperm(len(available), generator=generator)]
        hold_count = min(config.heldout_readers_per_modality, max(len(available) - 1, 0))
        train_count = min(config.train_readers_per_modality, len(available) - hold_count)
        train.extend(available[:train_count].tolist())
        heldout.extend(available[train_count:train_count + hold_count].tolist())
    return torch.tensor(train, dtype=torch.long), torch.tensor(heldout, dtype=torch.long)


def _equal_size_swaps(keep: torch.Tensor, mass: torch.Tensor, sizes: torch.Tensor,
                      protected: torch.Tensor, query_block: int, limit: int,
                      possible_drop=None, possible_add=None) -> list[tuple[int, int]]:
    """Propose near-boundary exchanges with identical valid-token pair cost."""
    keep, mass, sizes, protected = (x.detach().cpu() for x in (keep, mass, sizes, protected))
    droppable = keep & ~protected
    droppable[query_block] = False
    addable = ~keep & ~protected
    if possible_drop is not None:
        droppable &= possible_drop.detach().cpu()
    if possible_add is not None:
        addable &= possible_add.detach().cpu()
    proposals = []
    for size in sorted(set(sizes[droppable].tolist()) & set(sizes[addable].tolist())):
        drops = torch.nonzero(droppable & (sizes == size)).flatten().tolist()
        adds = torch.nonzero(addable & (sizes == size)).flatten().tolist()
        drops.sort(key=lambda i: (float(mass[i]), i))
        adds.sort(key=lambda i: (-float(mass[i]), i))
        for drop in drops[:limit]:
            for add in adds[:limit]:
                proposals.append((float(mass[drop] - mass[add]), drop, add))
    proposals.sort()
    return [(drop, add) for _, drop, add in proposals[:limit]]


def _float(value: Any) -> float:
    return float(value.detach().cpu()) if torch.is_tensor(value) else float(value)


def _metric_dict(metric) -> dict:
    return {"total": _float(metric.total),
            "per_modality": {str(k): _float(v) for k, v in metric.per_modality.items()},
            "token_counts": {str(k): int(v) for k, v in metric.token_counts.items()}}


class InstalledCalibrator:
    """Request-scoped hooks and receipts; call ``remove`` in a finally block."""

    def __init__(self, transformer, tracker, sparse, config: CalibrationConfig):
        from h3attn.pipeline import _apply_rotary_emb
        from h3attn.routing import protected_blocks
        from h3attn.sparse import masked_attention

        self.transformer, self.tracker, self.sparse, self.config = transformer, tracker, sparse, config
        self._apply_rope, self._protected_blocks = _apply_rotary_emb, protected_blocks
        self._masked_attention = masked_attention
        self._handles, self._patched, self._inputs = [], [], {}
        self._completed: dict[int, dict] = {}
        self._refresh_state: dict[int, dict] = {}
        self._refresh_count: dict[int, int] = {}
        self._refresh_receipts: list[dict] = []
        self._running = False
        self._removed = False
        blocks = transformer.transformer_blocks
        if max(config.layers) + 1 >= len(blocks):
            raise ValueError("Every selected layer must have a real next transformer block")
        if transformer.training:
            raise ValueError("H3 functional calibration requires eval mode")
        if getattr(sparse.config, "rule", None) != "paper":
            raise ValueError("The primary functional comparison requires the author's paper protection rule")
        if sparse.recorded_rows != "all" or sparse.dense_quadrants:
            raise ValueError("Use the original M5 all-row frozen routes, without extra dense quadrants")
        for layer in config.layers:
            block, next_block = blocks[layer], blocks[layer + 1]
            for checked in (block, next_block):
                if hasattr(checked, "_orig_mod") or type(checked).__name__ != "MiniMaxH3TransformerBlock":
                    raise TypeError("Expected uncompiled pinned MiniMaxH3TransformerBlock instances")
            if max(config.actor_heads) >= block.attn.heads:
                raise ValueError(f"actor_heads exceed layer {layer}'s head count")
        if not config.enabled:
            return
        try:
            for layer in config.layers:
                block = blocks[layer]
                self._handles.append(block.register_forward_pre_hook(self._pre_hook(layer), with_kwargs=True))
                processor = block.attn.processor
                if not hasattr(processor, "attend"):
                    raise TypeError("Install the author's SparseAttnProcessor before the calibrator")
                old_instance_value = processor.__dict__.get("attend")
                had_instance_value = "attend" in processor.__dict__
                original = processor.attend
                self._patched.append((processor, had_instance_value, old_instance_value))
                processor.attend = types.MethodType(self._observer(layer, original), processor)
        except Exception:
            self.remove()
            raise

    def _refresh_due(self, layer):
        step = self.tracker.step
        return (self.config.refresh_check_every > 0 and layer in self._refresh_state
                and self.sparse.mode(layer) == "sparse" and step > self.config.record_step
                and (step - self.config.record_step) % self.config.refresh_check_every == 0
                and self._refresh_count.get(layer, 0) < self.config.max_refreshes)

    def _pre_hook(self, layer):
        def capture(module, args, kwargs):
            if self._running:
                return
            record = (self.tracker.step == self.config.record_step
                      and self.sparse.mode(layer) == "record" and layer not in self._completed)
            if record or self._refresh_due(layer):
                self._inputs[layer] = _BlockInput.from_call(args, kwargs)
        return capture

    def _observer(self, layer, original):
        def observe(processor, query, key, value, attention_mask):
            # In sparse mode the decision must precede the actual read.
            if layer in self._inputs and not self._running and self._refresh_due(layer):
                if attention_mask is not None:
                    raise ValueError("Masked multi-document H3 attention is outside this comparison")
                self._running = True
                try:
                    with torch.no_grad():
                        probe = self._probe_refresh(layer, query, key)
                        if probe["trigger"]:
                            window = self._calibrate(layer, self._inputs[layer], query, key, value)
                            self._refresh_count[layer] = self._refresh_count.get(layer, 0) + 1
                            self._remember_probes(layer, query, key, window)
                            probe["calibration"] = window
                        self._refresh_receipts.append(probe)
                finally:
                    self._inputs.pop(layer, None)
                    self._running = False
                return original(query, key, value, attention_mask)
            output = original(query, key, value, attention_mask)
            if layer in self._inputs and not self._running:
                if attention_mask is not None:
                    raise ValueError("Masked multi-document H3 attention is outside this comparison")
                self._running = True
                try:
                    with torch.no_grad():
                        window = self._calibrate(layer, self._inputs[layer], query, key, value)
                        self._completed[layer] = window
                        if self.config.refresh_check_every and not window.get("deferred_probes"):
                            self._remember_probes(layer, query, key, window)
                finally:
                    self._inputs.pop(layer, None)
                    self._running = False
            return output
        return observe

    def _probe_logits(self, q, k, head, rows):
        return q[head, rows].float() @ k[head].float().T * q.shape[-1] ** -0.5

    def _remember_probes(self, layer, query, key, window):
        q, k = (x[0].transpose(0, 1) for x in (query, key))
        tiling = self.sparse.tiling_of()
        ids = tiling.block_id.to(q.device)
        source = tiling.block_source.to(q.device)[ids]
        probes = []
        masks = {}
        for b in window["actor_block_ids"]:
            members = torch.where(ids == b)[0]
            take = min(len(members), self.config.refresh_probes_per_block)
            rows = members[torch.arange(take, device=q.device) * len(members) // take]
            for head in self.config.actor_heads:
                group = head // self.sparse.head_group * self.sparse.head_group
                if group not in masks:
                    masks[group] = self._unpack(self.sparse.recorded[(layer, group)], tiling.num_blocks, q.device)
                keep = masks[group][head - group, b][ids]
                logits = self._probe_logits(q, k, head, rows)
                mass = (logits.softmax(-1) * keep).sum(-1)
                kl, lost, missing = modal_competition(logits, source, keep, return_missing=True)
                probes.append(dict(head=head, rows=rows.cpu(), logits=logits.cpu(),
                                   keep=keep.cpu(), mass=mass.cpu(), kl=kl, lost=lost,
                                   missing=missing.cpu()))
        if probes:
            self._refresh_state[layer] = dict(step=self.tracker.step, probes=probes)

    def _probe_refresh(self, layer, query, key):
        started = time.perf_counter()
        saved = self._refresh_state[layer]
        q, k = (x[0].transpose(0, 1) for x in (query, key))
        tiling = self.sparse.tiling_of()
        source = tiling.block_source.to(q.device)[tiling.block_id.to(q.device)]
        results = []
        for p in saved["probes"]:
            logits = self._probe_logits(q, k, p["head"], p["rows"].to(q.device))
            metric, _ = drift_probe(logits, p["logits"], p["keep"], p["mass"],
                                    mass_drop=self.config.refresh_mass_drop,
                                    absolute_floor=self.config.refresh_mass_floor)
            kl, lost, missing = modal_competition(logits, source, p["keep"], return_missing=True)
            metric.update(modal_kl=kl, lost_source_groups=lost,
                          modal_drift=bool(kl > p["kl"] + self.config.refresh_modal_kl_growth
                                           or (missing & ~p["missing"].to(missing.device)).any()))
            results.append(metric)
        failed = sum(x["failed_rows"] for x in results)
        uncertified = sum(x["uncertified_rows"] for x in results)
        modal_drift = any(x["modal_drift"] for x in results)
        periodic = self.tracker.step - saved["step"] >= self.config.refresh_max_interval
        if q.device.type == "cuda":
            torch.cuda.synchronize(q.device)
        return {"layer": layer, "step": self.tracker.step, "reference_step": saved["step"],
                "sampled_rows": sum(len(p["rows"]) for p in saved["probes"]),
                "uncertified_rows": uncertified, "failed_rows": failed,
                "modal_drift": modal_drift, "periodic_functional_recheck": periodic,
                "trigger": bool(failed or modal_drift or periodic),
                "min_certificate": min(x["min_certificate"] for x in results),
                "min_actual": min(x["min_actual"] for x in results),
                "probe_seconds": time.perf_counter() - started,
                "scope": "sampled actor rows only; no full-layer coverage certificate"}

    def _unpack(self, packed, blocks: int, device):
        return torch.from_numpy(np.unpackbits(packed, axis=-1, count=blocks)).to(device=device, dtype=torch.bool)

    def _whole_attention(self, q, k, v, packed, tiling, protected):
        result = torch.empty_like(v)
        block_id = tiling.block_id.to(q.device)
        for start in range(0, q.shape[0], self.sparse.head_group):
            stop = min(start + self.sparse.head_group, q.shape[0])
            if packed is None:
                mask = torch.ones((stop - start, tiling.num_blocks, tiling.num_blocks),
                                  dtype=torch.bool, device=q.device)
            else:
                mask = self._unpack(packed[start], tiling.num_blocks, q.device)
                p = protected.to(q.device)
                if not bool(mask[:, p].all()) or not bool(mask[:, :, p].all()):
                    raise ValueError("The recorded M5 masks did not retain every author-protected row and column")
                if not bool(mask.diagonal(dim1=1, dim2=2).all()):
                    raise ValueError("The recorded M5 masks did not retain diagonal blocks")
            result[start:stop] = self._masked_attention(
                q[start:stop], k[start:stop], v[start:stop], mask, block_id, self.sparse.row_chunk)
        return result

    def _actor_blocks(self, packed, tiling, protected) -> list[int]:
        """Fix a source-stratified coordinate set using masks/layout, never P losses."""
        sizes = tiling.block_sizes().cpu()
        rows = {}
        for head in self.config.actor_heads:
            start = head // self.sparse.head_group * self.sparse.head_group
            rows[head] = self._unpack(packed[start], tiling.num_blocks, "cpu")[head - start]
        eligible = []
        for block in torch.nonzero(~protected.cpu()).flatten().tolist():
            if any(_equal_size_swaps(row[block], torch.zeros_like(sizes, dtype=torch.float32),
                                     sizes, protected, block, 1) for row in rows.values()):
                eligible.append(block)
        generator = torch.Generator().manual_seed(self.config.selection_seed)
        by_source = {}
        for source in sorted(set(tiling.block_source[eligible].tolist())):
            candidates = [block for block in eligible if int(tiling.block_source[block]) == source]
            order = torch.randperm(len(candidates), generator=generator).tolist()
            by_source[source] = [candidates[i] for i in order]
        chosen = []
        while by_source and len(chosen) < self.config.actor_blocks:
            for source in list(by_source):
                chosen.append(by_source[source].pop())
                if not by_source[source]:
                    del by_source[source]
                if len(chosen) == self.config.actor_blocks:
                    break
        return chosen

    @torch.no_grad()
    def _calibrate(self, layer, context, query, key, value):
        started = time.perf_counter()
        device = query.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            started = time.perf_counter()
        block = self.transformer.transformer_blocks[layer]
        next_block = self.transformer.transformer_blocks[layer + 1]
        _require_resident(block, device, layer)
        _require_resident(next_block, device, layer + 1)
        tiling = self.sparse.tiling_of()
        if tiling is None or len(tiling.block_id) != query.shape[1]:
            raise ValueError("The captured packed sequence disagrees with the author's tiling")
        protected = self._protected_blocks(tiling, self.sparse.config.short_segment_tokens).cpu()
        protected_rows = torch.nonzero(protected[tiling.block_id.cpu()]).flatten()
        if not len(protected_rows):
            raise ValueError("There are no author-protected readers in this request")
        # H3 addresses a table of three modality slots per timestep.
        modalities = context.indices.detach().cpu().remainder(3)
        train, heldout = _reader_split(protected_rows, modalities, self.config)
        if not len(train):
            raise ValueError("No training readers were selected")
        readers_cpu = torch.cat((train, heldout))
        readers = readers_cpu.to(device)
        reader_modalities = modalities[readers_cpu].to(device)
        train_slice, held_slice = slice(0, len(train)), slice(len(train), len(readers))
        q, k, v = (tensor[0].transpose(0, 1) for tensor in (query, key, value))
        packed = {}
        for start in range(0, q.shape[0], self.sparse.head_group):
            if (layer, start) not in self.sparse.recorded:
                raise RuntimeError("The author processor must record M5 masks before functional calibration")
            packed[start] = self.sparse.recorded[(layer, start)].copy()
        actors = self._actor_blocks(packed, tiling, protected)
        receipt = {"layer": layer, "next_layer": layer + 1, "record_step": self.tracker.step,
                   "train_reader_ids": train.tolist(), "heldout_reader_ids": heldout.tolist(),
                   "protected_rows": len(protected_rows), "protected_blocks": int(protected.sum()),
                   "actor_block_ids": actors, "actor_heads": list(self.config.actor_heads),
                   "objective": "modality_equal_relative_squared_full_next_block_state",
                   "reference": "fullmask_current_block_and_fullkey_next_readers_same_masked_backend",
                   "background": "whole_current_block_author_M5_shadow",
                   "proposal_policy": "equal_valid_key_count_mass_boundary_swaps",
                   "search": "sequential_joint_background_coordinate_search",
                   "readout_backend": "all_keys_q_dtype_QK_fp32_softmax_q_dtype_PV",
                   "status": "completed", "selection_status": "unchanged", "coordinates": [], "accepted_swaps": 0,
                   "deployment_token_pair_delta": 0, "candidate_count": 0,
                   "tokens": int(q.shape[1]), "heads": int(q.shape[0]),
                   "eligible_query_head_positions_at_layer": int((q.shape[1] - len(protected_rows)) * q.shape[0]),
                   "runtime_is_sparse_speedup": False,
                   "functional_estimator": self.config.functional_estimator,
                   "estimated_candidates": 0, "native_candidate_rechecks": 0,
                   "partition_builds": 0, "partition_source_terms": 0,
                   "partition_complement_merges": 0, "partition_source_updates": 0,
                   "tail_amortized_coordinates": 0,
                   "modal_rejections": 0}
        if not actors:
            receipt["status"] = "no_legal_swap_coordinates"
            receipt["selection_status"] = "unchanged_no_equal_pair_swap"
            receipt["wall_seconds"] = time.perf_counter() - started
            return receipt

        # Both branches use the author's actual masked backend.  Dense FA is
        # used only by the outer warmup, whose result is returned unchanged.
        current_heads = self._whole_attention(q, k, v, packed, tiling, protected)
        base_y = _shadow_block(block, context, current_heads)
        full_heads = self._whole_attention(q, k, v, None, tiling, protected)
        full_y = _shadow_block(block, context, full_heads)
        del full_heads
        all_p = protected_rows.to(device)
        p_difference = (base_y[:, all_p].float() - full_y[:, all_p].float()).abs().max()
        receipt["protected_current_state_max_abs_difference"] = _float(p_difference)
        if _float(p_difference) != 0.0:
            raise RuntimeError("Protected M5 and fullmask row states differ; fixed-reader contract failed")
        fixed_p = base_y.index_select(1, readers)
        next_context = _BlockInput(base_y, context.temb, context.indices, context.rope)
        reader_q, _, _ = _project(next_block, fixed_p, next_context, self._apply_rope,
                                  rows=readers, need_query=True)
        _, next_k, next_v = _project(next_block, base_y, next_context, self._apply_rope)
        _, full_k, full_v = _project(next_block, full_y, next_context, self._apply_rope)
        reference_heads = masked_row_attention(reader_q, full_k, full_v)
        reference = _shadow_block(next_block, next_context, reference_heads, rows=readers,
                                  hidden=fixed_p)[0]
        del full_y, full_k, full_v, reference_heads

        def read_state():
            heads = masked_row_attention(reader_q, next_k, next_v)
            return _shadow_block(next_block, next_context, heads, rows=readers, hidden=fixed_p)[0]

        def score(state, part=train_slice):
            return modal_state_objective(state[part], reference[part],
                                         modality_ids=reader_modalities[part])

        state = read_state()
        current_score = _float(score(state).total)
        if not math.isfinite(current_score):
            raise FloatingPointError("Nonfinite M5 next-reader objective")
        receipt["baseline_train"] = _metric_dict(score(state))
        if len(heldout):
            receipt["baseline_heldout"] = _metric_dict(score(state, held_slice))
        sizes = tiling.block_sizes().to(device)
        block_ids = tiling.block_id.to(device)
        moments_by_head = {}
        actor_rows = {b: torch.nonzero(block_ids == b).flatten() for b in actors}
        partition = None
        if self.config.functional_estimator:
            partition = ReaderPartitionTable(reader_q, next_k, next_v, actor_rows)
            receipt["partition_builds"] = 1
            receipt["partition_source_terms"] = len(actors) + 1

        for query_block in actors:
            rows = actor_rows[query_block]
            complement = None
            if partition is not None:
                # Cached terms for all other actors already include accepted
                # actions. The complement stays fixed throughout this actor.
                complement = partition.complement(query_block)
                receipt["partition_complement_merges"] += 1
            for head in self.config.actor_heads:
                group = head // self.sparse.head_group * self.sparse.head_group
                mask = self._unpack(packed[group], tiling.num_blocks, device)
                keep = mask[head - group, query_block].clone()
                interval_info = None
                if self.config.functional_estimator:
                    if head not in moments_by_head:
                        moments_by_head[head] = key_moments(k[head], block_ids, tiling.num_blocks,
                                                            self.config.moment_rank)
                    mass, logits, possible_drop, possible_add, interval_info = interval_boundary(
                        q[head, rows], k[head], block_ids, keep, protected, sizes, query_block,
                        self.config.candidate_swaps, moments_by_head[head])
                    # Interval pruning precedes pair enumeration. The measured
                    # per-block probability must lie within the FP32 intervals;
                    # otherwise fall back to the unpruned exact proposal rule.
                    if interval_info["exact_boundary_guard_fallback"]:
                        swaps = _equal_size_swaps(keep, mass, sizes, protected, query_block,
                                                  self.config.candidate_swaps)
                    else:
                        swaps = _equal_size_swaps(keep, mass, sizes, protected, query_block,
                                                  self.config.candidate_swaps,
                                                  possible_drop, possible_add)
                else:
                    logits = q[head, rows].float() @ k[head].float().T * q.shape[-1] ** -0.5
                    token_mass = logits.softmax(-1).mean(0)
                    mass = torch.zeros(tiling.num_blocks, dtype=torch.float32, device=device)
                    mass.scatter_add_(0, block_ids, token_mass)
                    swaps = _equal_size_swaps(keep, mass, sizes, protected, query_block,
                                              self.config.candidate_swaps)
                if not swaps:
                    continue
                saved_k, saved_v = next_k[:, rows].clone(), next_v[:, rows].clone()
                heads_b = current_heads[:, rows].clone()

                def candidate_state(heads_for_b):
                    y_b = _shadow_block(block, context, heads_for_b, rows=rows)
                    _, kb, vb = _project(next_block, y_b, next_context, self._apply_rope, rows=rows)
                    next_k[:, rows], next_v[:, rows] = kb, vb
                    try:
                        evaluated = read_state()
                    finally:
                        next_k[:, rows], next_v[:, rows] = saved_k, saved_v
                    return evaluated, kb, vb

                identity_state, _, _ = candidate_state(heads_b)
                identity_score = _float(score(identity_state).total)
                rounding_margin = abs(identity_score - current_score)
                coordinate = {"query_block": query_block, "head": head,
                              "query_tokens": int(len(rows)), "baseline_train_loss": current_score,
                              "identity_train_loss": identity_score,
                              "observed_identity_loss_margin": rounding_margin,
                              "candidates": [], "accepted": None,
                              "interval": interval_info}
                best = None
                if self.config.functional_estimator:
                    modal = ModalMassTable(logits, block_ids, tiling.block_source)
                    retained = modal.retained(keep)
                    base_kl, base_lost, base_missing = modal.score(retained)
                    coordinate["baseline_modal_kl"] = base_kl
                    coordinate["baseline_lost_source_groups"] = base_lost
                    legal = []
                    for drop, add in swaps:
                        candidate_keep = keep.clone()
                        candidate_keep[drop], candidate_keep[add] = False, True
                        before = int(sizes[keep].sum()) * len(rows)
                        after = int(sizes[candidate_keep].sum()) * len(rows)
                        if before != after or bool(protected[drop]) or drop == query_block:
                            raise AssertionError("illegal equal-budget action")
                        kl, lost, missing = modal.swapped(keep, retained, drop, add)
                        item = {"drop": drop, "add": add, "modal_kl": kl, "lost_source_groups": lost,
                                "token_pair_delta": after - before}
                        coordinate["candidates"].append(item)
                        receipt["candidate_count"] += 1
                        if bool((missing & ~base_missing).any()) or kl > base_kl + self.config.modal_kl_slack:
                            item["rejected"] = "modal_competition"
                            receipt["modal_rejections"] += 1
                        else:
                            legal.append((drop, add, item))
                    if legal:
                        action_heads = finite_head_outputs(logits, v[head], block_ids, keep,
                                                           [(d, a) for d, a, _ in legal])
                        tails, tail_info = finite_tail_estimate(
                            block, context, rows, heads_b, head, action_heads,
                            rank_rtol=self.config.rank_rtol, span_rtol=self.config.span_rtol)
                        coordinate["tail_estimator"] = tail_info
                        receipt["tail_amortized_coordinates"] += int(tail_info["used"])
                        ranked = []
                        for i, (drop, add, item) in enumerate(legal):
                            if tails is None:
                                estimate_heads = heads_b.clone()
                                estimate_heads[head] = action_heads[i].to(estimate_heads.dtype)
                                y_b = _shadow_block(block, context, estimate_heads, rows=rows)
                            else:
                                y_b = tails[i]
                            _, kb, vb = _project(next_block, y_b, next_context, self._apply_rope, rows=rows)
                            estimated_heads = next_reader_replace(reader_q, complement, kb, vb)
                            estimated_state = _shadow_block(next_block, next_context, estimated_heads,
                                                            rows=readers, hidden=fixed_p)[0]
                            loss = _float(score(estimated_state).total)
                            item["estimated_train_loss"] = loss if math.isfinite(loss) else None
                            receipt["estimated_candidates"] += 1
                            if math.isfinite(loss):
                                ranked.append((loss, i))
                        # Native BF16 exact finalists. A cheap estimator is never
                        # allowed to commit a mask by itself.
                        ranked.sort()
                        if not ranked:
                            ranked = [(math.inf, i) for i in range(len(legal))]
                        native_logits = ((q[head, rows] @ k[head].T) * q.shape[-1] ** -0.5).float()
                        native_modal = ModalMassTable(native_logits, block_ids, tiling.block_source)
                        native_retained = native_modal.retained(keep)
                        native_base_kl, native_base_lost, native_missing = native_modal.score(native_retained)
                        coordinate["native_baseline_modal_kl"] = native_base_kl
                        rechecked = 0
                        for _, i in ranked:
                            if rechecked >= self.config.native_finalists:
                                break
                            drop, add, item = legal[i]
                            candidate_keep = keep.clone()
                            candidate_keep[drop], candidate_keep[add] = False, True
                            native_kl, native_lost, missing = native_modal.swapped(
                                keep, native_retained, drop, add)
                            item["native_modal_kl"] = native_kl
                            item["native_lost_source_groups"] = native_lost
                            if (bool((missing & ~native_missing).any()) or
                                    native_kl > native_base_kl + self.config.modal_kl_slack):
                                item["rejected"] = "native_modal_competition"
                                receipt["modal_rejections"] += 1
                                continue
                            rechecked += 1
                            candidate_heads = heads_b.clone()
                            candidate_heads[head:head + 1] = masked_row_attention(
                                q[head:head + 1, rows], k[head:head + 1], v[head:head + 1],
                                candidate_keep[block_ids][None, None, :])
                            evaluated, kb, vb = candidate_state(candidate_heads)
                            loss = _float(score(evaluated).total)
                            receipt["native_candidate_rechecks"] += 1
                            item["train_loss"] = loss
                            if not math.isfinite(loss):
                                raise FloatingPointError("Nonfinite native finalist")
                            if best is None or loss < best[0]:
                                best = (loss, drop, add, candidate_heads, kb, vb, evaluated)
                else:
                    for drop, add in swaps:
                        candidate_keep = keep.clone()
                        candidate_keep[drop], candidate_keep[add] = False, True
                        before = int(sizes[keep].sum()) * len(rows)
                        after = int(sizes[candidate_keep].sum()) * len(rows)
                        if before != after or bool(protected[drop]) or drop == query_block:
                            raise AssertionError("A candidate violated protected/diagonal/equal-pair constraints")
                        candidate_heads = heads_b.clone()
                        token_keep = candidate_keep[block_ids][None, None, :]
                        candidate_heads[head:head + 1] = masked_row_attention(
                            q[head:head + 1, rows], k[head:head + 1], v[head:head + 1], token_keep)
                        evaluated, kb, vb = candidate_state(candidate_heads)
                        loss = _float(score(evaluated).total)
                        if not math.isfinite(loss):
                            raise FloatingPointError("Nonfinite candidate next-reader objective")
                        coordinate["candidates"].append({"drop": drop, "add": add,
                                                         "train_loss": loss, "token_pair_delta": after - before})
                        receipt["candidate_count"] += 1
                        receipt["native_candidate_rechecks"] += 1
                        if best is None or loss < best[0]:
                            best = (loss, drop, add, candidate_heads, kb, vb, evaluated)
                threshold = max(rounding_margin, self.config.min_relative_improvement * current_score)
                if best is not None and best[0] + threshold < current_score:
                    current_score, drop, add, selected_heads, kb, vb, state = best
                    current_heads[:, rows] = selected_heads
                    next_k[:, rows], next_v[:, rows] = kb, vb
                    if partition is not None:
                        partition.replace(query_block, kb, vb)
                        receipt["partition_source_updates"] += 1
                    mask[head - group, query_block, drop] = False
                    mask[head - group, query_block, add] = True
                    packed[group] = np.packbits(mask.cpu().numpy(), axis=-1)
                    coordinate["accepted"] = {"drop": drop, "add": add, "train_loss": current_score}
                    receipt["accepted_swaps"] += 1
                receipt["coordinates"].append(coordinate)
                del mask, saved_k, saved_v, heads_b, identity_state, best, logits, mass

        # Score the combined states, not a sum of independent candidate gains.
        final_state = read_state()
        receipt["proposal_joint_train"] = _metric_dict(score(final_state))
        receipt["search_accepted_swaps"] = receipt["accepted_swaps"]
        receipt["whole_block_verification_performed"] = bool(receipt["accepted_swaps"])
        if receipt["accepted_swaps"]:
            # Match the deployed head grouping and full-sequence FFN shape.
            # Small-row/head candidate kernels need not round identically.
            # This extra full-block check is charged as calibration work.
            selected_heads = self._whole_attention(q, k, v, packed, tiling, protected)
            selected_y = _shadow_block(block, context, selected_heads)
            del selected_heads
            if not torch.equal(selected_y[:, all_p], base_y[:, all_p]):
                raise RuntimeError("The selected whole-block replay changed protected current states")
            _, next_k, next_v = _project(next_block, selected_y, next_context, self._apply_rope)
            del selected_y
            final_state = read_state()
            verified = _metric_dict(score(final_state))
            receipt["whole_block_verified_train"] = verified
            baseline_loss = receipt["baseline_train"]["total"]
            required_gain = self.config.min_relative_improvement * baseline_loss
            if not (math.isfinite(verified["total"]) and verified["total"] + required_gain < baseline_loss):
                # No partial route writes have occurred. Retain the original
                # author masks when a local gain fails deployment-shaped replay.
                receipt["selection_status"] = "reverted_on_whole_block_verification"
                receipt["accepted_swaps"] = 0
                packed = {start: self.sparse.recorded[(layer, start)].copy() for start in packed}
                receipt["final_train"] = receipt["baseline_train"]
                if len(heldout):
                    receipt["final_heldout"] = receipt["baseline_heldout"]
            else:
                receipt["selection_status"] = "modified_and_whole_block_verified"
                receipt["final_train"] = verified
                if len(heldout):
                    receipt["final_heldout"] = _metric_dict(score(final_state, held_slice))
        else:
            receipt["selection_status"] = "unchanged_no_measured_train_improvement"
            receipt["final_train"] = _metric_dict(score(final_state))
            if len(heldout):
                receipt["final_heldout"] = _metric_dict(score(final_state, held_slice))
        receipt["joint_train_nonincrease"] = (
            receipt["final_train"]["total"] <= receipt["baseline_train"]["total"])
        receipt["evaluated_query_head_positions"] = sum(c["query_tokens"] for c in receipt["coordinates"])
        receipt["modified_query_head_positions"] = (
            sum(c["query_tokens"] for c in receipt["coordinates"] if c["accepted"] is not None)
            if receipt["accepted_swaps"] else 0)
        if not receipt["joint_train_nonincrease"]:
            raise RuntimeError("The selected joint route worsened the training objective; no masks committed")
        # Commit only after the entire window succeeds. Other layers are untouched.
        for start, bits in packed.items():
            self.sparse.recorded[(layer, start)] = bits
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        receipt["wall_seconds"] = time.perf_counter() - started
        verification_count = int(receipt["whole_block_verification_performed"])
        receipt["cost_counts"] = {
            "current_whole_block_attention_and_tail": 2 + verification_count,
            "current_row_native_tail_replays": len(receipt["coordinates"]) + receipt["native_candidate_rechecks"],
            "current_row_tail_replays": len(receipt["coordinates"]) + receipt["native_candidate_rechecks"] + receipt["estimated_candidates"],
            "next_fullkey_allhead_reader_evaluations": 3 + len(receipt["coordinates"]) + receipt["native_candidate_rechecks"] + verification_count,
            "next_partition_builds": receipt["partition_builds"],
            "next_partition_source_terms": receipt["partition_source_terms"],
            "next_complement_merges": receipt["partition_complement_merges"],
            "next_partition_source_updates": receipt["partition_source_updates"],
            "next_candidate_partial_reads": receipt["estimated_candidates"],
            "calibration_cost_in_author_pair_density": False,
        }
        return receipt

    def report(self) -> dict:
        return {"config": asdict(self.config), "windows": list(self._completed.values()),
                "completed_layers": sorted(self._completed), "removed": self._removed,
                "refresh_checks": self._refresh_receipts,
                "refresh_counts": self._refresh_count,
                "quality_claim": "requires paired full-H3 generation; unit checks are not quality evidence",
                "heldout_used_for_selection": False, "author_warmup_output_changed": False}

    def finalize(self) -> dict:
        if self.config.enabled and set(self._completed) != set(self.config.layers):
            missing = sorted(set(self.config.layers) - set(self._completed))
            raise RuntimeError(f"Functional calibration did not execute at record_step={self.config.record_step}: {missing}")
        return self.report()

    def remove(self) -> None:
        if self._removed:
            return
        for handle in self._handles:
            handle.remove()
        for processor, had_value, value in self._patched:
            if had_value:
                processor.attend = value
            elif "attend" in processor.__dict__:
                del processor.attend
        self._handles.clear()
        self._patched.clear()
        self._inputs.clear()
        self._refresh_state.clear()
        self._removed = True


def install_calibrator(transformer, tracker, sparse, config: CalibrationConfig) -> InstalledCalibrator:
    """Install after the author's processors and tracker, for one generation.

    The caller owns upstream/model pinning, compatible layer residency, and
    recording the returned report alongside the author's normal output files.
    """
    return InstalledCalibrator(transformer, tracker, sparse, config)
