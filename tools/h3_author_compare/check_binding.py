"""One optional CPU binding check against actual pinned H3 block definitions.

Run from the FFNDS root:
    python -B -m tools.h3_author_compare.check_binding --upstream-dir /path/to/author

By default the installed H3 module must match the recipe's source pin. To check
that class source with a newer installed dependency set, pass the original file:
    ... --pinned-model-source /path/to/transformer_minimax_h3.py

This constructs two random tiny blocks, not a checkpoint or a complete H3 model.
External author definitions are compiled from their AST in memory; their source
is not copied into this repository. Installed dependency fingerprints, and the
distinction between a source pin and a fully pinned environment, are reported.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _fingerprint(path: Path) -> dict:
    data = path.read_bytes()
    normalized = data.rstrip(b"\n") + b"\n"
    return {
        "path": str(path),
        "raw_git_blob": _blob(data),
        "single_final_newline_git_blob": _blob(normalized),
        "extra_terminal_newline_bytes": len(data) - len(normalized),
    }


def _load_model_module(source: Path | None, expected_blob: str):
    if source is None:
        module = importlib.import_module("diffusers.models.transformers.transformer_minimax_h3")
        source = Path(module.__file__).resolve()
        kind = "installed_h3_module"
    else:
        source = source.expanduser().resolve()
        kind = "external_pinned_h3_class_source_with_installed_dependencies"
        module = None
    fingerprint = _fingerprint(source)
    if fingerprint["single_final_newline_git_blob"] != expected_blob:
        raise ValueError(
            "H3 transformer source does not match the recipe pin, even after "
            "normalizing terminal newlines. Install the pinned Diffusers or pass "
            "--pinned-model-source pointing to the original pinned file."
        )
    if module is None:
        name = "diffusers.models.transformers._ffnds_pinned_h3_binding"
        module = types.ModuleType(name)
        module.__package__ = "diffusers.models.transformers"
        module.__file__ = str(source)
        sys.modules[name] = module
        exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), module.__dict__)
    return module, {"kind": kind, **fingerprint}


def _fixture_module():
    path = ROOT / "tests/test_h3_author_calibrator.py"
    spec = importlib.util.spec_from_file_location("_ffnds_existing_binding_fixture", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _external_definition(path: Path, name: str, namespace: dict, records: list):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    unit = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(unit, str(path), "exec"), namespace)
    records.append({
        "name": name,
        **_fingerprint(path),
        "ast_sha256": hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
    })
    return namespace[name]


def run_binding(upstream_dir: Path, pinned_model_source: Path | None = None) -> dict:
    """Repeat the already defined single random-weight CPU binding check."""
    import numpy as np
    import torch
    import diffusers
    from . import calibrator as cal
    from .math_ops import (
        amortized_rms_swiglu_tail, block_token_pair_count, rms_swiglu_tail,
        tail_parameters_from_h3,
    )

    torch.set_num_threads(1)
    torch.manual_seed(20261216)
    recipe = json.loads((ROOT / "configs/h3_author_compare/author_first.json").read_text())
    model_key = "models/transformers/transformer_minimax_h3.py"
    pinned, model_source = _load_model_module(pinned_model_source, recipe["diffusers_blobs"][model_key])
    fixture = _fixture_module()
    tiling = fixture.FixtureTiling()
    tiling.block_segment = torch.tensor([0, 1, 2, 3, 3, 4, 4, 4])
    source_names = ("text", "vlm", "ref_img", "ref_vid", "ref_aud", "tgt_aud", "tgt_vid")
    tiling.source_mask = types.MethodType(
        lambda self, *wanted: torch.isin(
            self.block_source, torch.tensor([source_names.index(name) for name in wanted])), tiling)
    sparse = fixture.FixtureSparse(tiling)
    upstream = upstream_dir.expanduser().resolve() / "h3attn"
    namespace = {
        "torch": torch, "np": np,
        "MiniMaxH3AttnProcessor": pinned.MiniMaxH3AttnProcessor,
        "_apply_rotary_emb": pinned._apply_rotary_emb,
        "dispatch_attention_fn": pinned.dispatch_attention_fn,
        "SparseAttention": fixture.FixtureSparse, "Tiling": fixture.FixtureTiling,
    }
    definitions = []
    _external_definition(upstream / "pipeline.py", "TappedAttnProcessor", namespace, definitions)
    processor_class = _external_definition(
        upstream / "sparse.py", "SparseAttnProcessor", namespace, definitions)
    masked = _external_definition(upstream / "sparse.py", "masked_attention", namespace, definitions)
    protected_fn = _external_definition(
        upstream / "routing.py", "protected_blocks", namespace, definitions)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([
                pinned.MiniMaxH3TransformerBlock(
                    hidden_size=8, num_attention_heads=2, attention_head_dim=6, ffn_dim=11,
                    time_embed_dim=4, norm_eps=1e-5, qk_norm_eps=1e-5)
                for _ in range(2)])
            for layer, block in enumerate(self.transformer_blocks):
                for norm in (block.norm1, block.norm2, block.attn.norm_q, block.attn.norm_k):
                    norm.weight.data.copy_(.8 + .4 * torch.rand_like(norm.weight))
                block.attn.set_processor(processor_class(layer, sparse))

        def forward(self, hidden, temb, indices, rope):
            for block in self.transformer_blocks:
                hidden = block(hidden, temb, indices, rope)
            return hidden

    model = Model().eval()
    hidden, temb = torch.randn(1, 16, 8), torch.randn(1, 4)
    indices = torch.tensor([1, 1, 2, 2] + [0] * 12)
    positions = torch.stack(
        [torch.arange(16)*.371, torch.arange(16) % 4, torch.arange(16) // 4], -1)
    rope = pinned.MiniMaxH3RotaryPosEmbed(rope_freq_dim=1)(positions)
    args = (hidden, temb, indices, rope)
    context = cal._BlockInput.from_call(args, {})
    with torch.no_grad():
        before = model(*args)
        initial = {key: bits.copy() for key, bits in sparse.recorded.items()}
        full_projection = cal._project(
            model.transformer_blocks[1], hidden, context, pinned._apply_rotary_emb, need_query=True)
        rows = torch.tensor([8, 2, 13])
        sub_projection = cal._project(
            model.transformer_blocks[1], hidden[:, rows], context, pinned._apply_rotary_emb,
            rows=rows, need_query=True)
        projection_error = max(
            float((whole[:, rows]-part).abs().max()) for whole, part in zip(full_projection, sub_projection))
        block = model.transformer_blocks[0]
        _, _, _, shift_ff, scale_ff, gate_ff = block.adaln_proj(temb)
        tail = tail_parameters_from_h3(
            block, scale=scale_ff[indices], shift=shift_ff[indices], gate=gate_ff[indices],
            fused_gate_first=False)  # actual Diffusers SwiGLU: linear half, then SiLU gate half
        z = hidden[0]
        actual_tail = z + gate_ff[indices] * block.ff(
            block.norm2(z) * (1 + scale_ff[indices]) + shift_ff[indices])
        helper_tail = rms_swiglu_tail(z, **tail)
        tail_error = float((actual_tail-helper_tail).abs().max())
        basis = torch.linalg.qr(torch.randn(16, 8, 2)).Q
        coords = .05 * torch.randn(8, 16, 2)
        delta = torch.einsum("mds,rms->rmd", basis, coords)
        amort = amortized_rms_swiglu_tail(z, delta, basis=basis, coords=coords, **tail)
        exact_candidates = torch.stack([
            candidate + gate_ff[indices] * block.ff(
                block.norm2(candidate)*(1 + scale_ff[indices]) + shift_ff[indices])
            for candidate in z[None] + delta])
        amort_error = float((amort.output-exact_candidates).abs().max())

    external = {
        "h3attn": types.ModuleType("h3attn"),
        "h3attn.pipeline": types.SimpleNamespace(_apply_rotary_emb=pinned._apply_rotary_emb),
        "h3attn.routing": types.SimpleNamespace(protected_blocks=protected_fn),
        "h3attn.sparse": types.SimpleNamespace(masked_attention=masked),
    }
    config = cal.CalibrationConfig(
        layers=(0,), actor_blocks=2, actor_heads=(0, 1), candidate_swaps=2,
        train_readers_per_modality=1, heldout_readers_per_modality=1)
    tracker = types.SimpleNamespace(step=5)
    with patch.dict(sys.modules, external):
        installed = cal.install_calibrator(model, tracker, sparse, config)
    try:
        calls_before = sparse.attention_calls
        with torch.no_grad():
            after = model(*args)
        report = installed.finalize()
    finally:
        installed.remove()
    window = report["windows"][0]
    new_mask = torch.from_numpy(np.unpackbits(sparse.recorded[(0, 0)], axis=-1, count=8)).bool()
    old_mask = torch.from_numpy(np.unpackbits(initial[(0, 0)], axis=-1, count=8)).bool()
    assert torch.equal(before, after), "calibration changed the returned dense warmup state"
    assert projection_error < 2e-6, "original-position subset projection mismatch"
    assert tail_error < 2e-6, "actual SwiGLU/RMS/Ada tail binding mismatch"
    assert amort_error < 3e-6, "FP32 finite-action closure mismatch"
    assert window["protected_current_state_max_abs_difference"] == 0
    assert window["deployment_token_pair_delta"] == 0
    assert window["joint_train_nonincrease"]
    assert np.array_equal(sparse.recorded[(1, 0)], initial[(1, 0)]), "next layer route was edited"
    assert sparse.attention_calls - calls_before == 2, "shadow work entered live route recording"

    installed_root = Path(diffusers.__file__).resolve().parent
    dependency_matches = {
        key: ((installed_root / key).is_file()
              and _blob((installed_root / key).read_bytes()) == expected)
        for key, expected in recipe["diffusers_blobs"].items()
    }
    return {
        "scope": (
            "CPU binding of two actual pinned H3 block classes with random tiny FP32 weights; "
            "not a checkpoint/full-generation/GPU quality or speed experiment."),
        "seed": 20261216, "torch": torch.__version__, "diffusers_dependency": diffusers.__version__,
        "model_dtype": str(hidden.dtype), "pinned_model_source": model_source,
        "installed_dependency_files_match_recipe": dependency_matches,
        "installed_dependency_set_fully_matches_recipe": all(dependency_matches.values()),
        "external_author_definitions": definitions,
        "author_provenance_scope": "source fingerprints; the full experiment runner validates checkout commit",
        "shape": {"tokens": 16, "transformer_blocks": 2, "model_dim": 8, "heads": 2,
                  "head_dim": 6, "attention_inner": 12, "ffn_inner": 11},
        "real_swiglu_class": type(model.transformer_blocks[0].ff.net[0]).__name__,
        "warmup_output_max_abs_difference": float((before-after).abs().max()),
        "next_layer_mask_unchanged": True,
        "protected_current_state_max_abs_difference": window["protected_current_state_max_abs_difference"],
        "noncontiguous_original_rope_projection_error": projection_error,
        "actual_pinned_swiglu_helper_max_abs_difference": tail_error,
        "actual_pinned_tail_amortization_fp32_max_abs_difference": amort_error,
        "token_pairs_before": block_token_pair_count(old_mask, tiling.block_sizes()),
        "token_pairs_after": block_token_pair_count(new_mask, tiling.block_sizes()),
        "candidate_count": window["candidate_count"], "accepted_swaps": window["accepted_swaps"],
        "selection_status": window["selection_status"],
        "baseline_train": window["baseline_train"], "final_train": window["final_train"],
        "baseline_heldout": window.get("baseline_heldout"), "final_heldout": window.get("final_heldout"),
        "outer_attention_call_increment": sparse.attention_calls-calls_before,
        "heldout_used_for_selection": report["heldout_used_for_selection"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-dir", type=Path, required=True,
                        help="External author checkout/snapshot root containing h3attn/.")
    parser.add_argument("--pinned-model-source", type=Path,
                        help="Optional original pinned transformer_minimax_h3.py; never copied into this repo.")
    args = parser.parse_args()
    print(json.dumps(run_binding(args.upstream_dir, args.pinned_model_source),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

