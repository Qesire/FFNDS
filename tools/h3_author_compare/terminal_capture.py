"""Record the original, pre-calibration M5 suffix at the end of dense warmup.

This runs only the warmup. No outputs from the author pipeline are saved.
Use separate, private output directories. Never alter an existing recording.
"""

import argparse
import os
from pathlib import Path
import sys

import torch

from . import cli
from .calibrator import _BlockInput
from .deploy_m5 import restore


class CapturedWarmup(Exception):
    pass


def original_prefix(original, case, layer):
    return original / case / "seed_000000" / "single_idle" / "joint" / f"s5-l{layer}"


def original_mask(prefix, state, layer):
    previous = cli.read_json(prefix.parent.parent / "gen_functional_m5.receipt.json")
    (win,) = [w for w in previous["calibration"]["windows"] if w["layer"] == layer]
    return restore(state["current_mask"], win, state["protected"], torch.bincount(state["block_id"]))


def anchor(routes, layer, historical, observed):
    """Use archived M5 bytes wherever available. Keep raw discrepancies for audit."""
    raw = routes[layer]
    if historical.shape != raw.shape or raw.dtype != torch.bool or historical.dtype != torch.bool:
        raise ValueError("incompatible route layouts")
    changed = (raw != historical).nonzero()
    count = len(changed)
    if count:
        observed[layer] = changed
    if count > max(2, raw.numel() // 100000):
        raise RuntimeError(f"unexpectedly large route drift at {layer}: {count}")
    routes[layer] = historical.clone()
    return count


def capture(original, output, case, seed, *, resident=False):
    recipe = cli.read_json(Path(os.environ["H3_CONFIG"]))
    cli.validate_recipe(recipe, "block_offload")
    upstream = Path(os.environ["H3_UPSTREAM_DIR"])
    model, model_info = cli.model_identity(os.environ["H3_MODEL_PATH"])
    cli.validate_upstream(upstream, recipe)
    generate, pipeline, _ = cli.import_author(upstream, recipe)
    target = output / f"{case}-{seed}"
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    install_orig, load_orig = generate.install, generate.load_pipeline
    model_orig, argv, cwd = pipeline.REPO_ID, sys.argv, Path.cwd()
    pipeline.REPO_ID = str(model)
    records = {}

    def load():
        from diffusers import ComponentsManager, ModularPipeline

        if resident:
            pipe = load_orig()
            pipeline.find_transformer(pipe)._hf_hook.set_strategy(lambda hooks, **_: hooks)
            return pipe
        manager = ComponentsManager()
        manager.enable_auto_cpu_offload(device="cuda", offload_strategy=lambda hooks, **_: hooks)
        pipe = ModularPipeline.from_pretrained(str(model), workflow="ref2va", components_manager=manager)
        pipe.load_components(dtype=torch.bfloat16)
        pipeline.find_transformer(pipe).enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=2,
            use_stream=False,
            record_stream=False,
            non_blocking=False,
        )
        return pipe

    def install(transformer, tracker, make_processor):
        processors = []

        def factory(layer):
            processor = make_processor(layer)
            processors.append(processor)
            return processor

        install_orig(transformer, tracker, factory)
        sparse = processors[0].sparse
        blocks = transformer.transformer_blocks
        if len(blocks) != 50 or sparse.head_group != 8:
            raise RuntimeError("unrecognized model or route chunk")

        def save(layer):
            def before(module, args, kwargs):
                if tracker.step != 5:
                    return
                ctx = _BlockInput.from_call(args, kwargs)
                value = dict(
                    hidden=ctx.hidden.cpu(),
                    temb=ctx.temb.cpu(),
                    indices=ctx.indices.cpu(),
                    rope=tuple(x.cpu() for x in ctx.rope),
                )
                records[layer] = value
                print("recorded", case, seed, layer, flush=True)

            return before

        for layer in (24, 36):
            blocks[layer].register_forward_pre_hook(save(layer), with_kwargs=True)

        def finish(module, args, result):
            if tracker.step != 5:
                return
            layout = sparse.tiling_of()
            import numpy as np

            n = layout.num_blocks
            routes = {}
            for layer in range(24, 50):
                packed = np.concatenate([sparse.recorded[layer, start] for start in range(0, 56, 8)])
                m = torch.from_numpy(np.unpackbits(packed, axis=-1, count=n)).bool()
                if m.shape != (56, n, n) or not m.diagonal(dim1=1, dim2=2).all():
                    raise RuntimeError("incomplete original CSR mask")
                routes[layer] = m
            drift = {}
            observed = {}
            for layer, state in records.items():
                p = original_prefix(original, case, layer)
                ref = torch.load(p.with_suffix(".pt"), weights_only=True, map_location="cpu")
                if not all(
                    torch.equal(ref[k], getattr(layout, k).cpu()) for k in ("block_id", "block_source")
                ):
                    raise RuntimeError("token layout mismatch")
                exact = all(
                    torch.equal(ref[k], state[k]) for k in ("hidden", "temb", "indices")
                ) and all(torch.equal(x, y) for x, y in zip(state["rope"], ref["rope"], strict=True))
                if seed == 0:
                    if not exact:
                        raise RuntimeError(f"unmatched warmup input at layer {layer}")
                    drift[layer] = anchor(routes, layer, original_mask(p, ref, layer), observed)
                    drift[layer + 1] = anchor(routes, layer + 1, ref["next_mask"], observed)
                    print("original M5 differing bits", drift, flush=True)
                elif torch.equal(ref["hidden"], state["hidden"]):
                    raise RuntimeError("held-out seed failed to change the input")
                if seed:
                    torch.save(state, target / f"input-{layer}.pt")
            if set(records) != {24, 36}:
                raise RuntimeError("missing layer input")
            torch.save(routes, target / "routes.pt")
            if observed:
                torch.save(observed, target / "xor.pt")
            files = {p.name: cli.digest_file(p) for p in target.glob("*.pt")}
            cli.write_json(
                target / "receipt.json",
                dict(
                    seed=seed,
                    case=case,
                    files=files,
                    step=5,
                    placement="resident" if resident else "block_offload",
                    layers=len(routes),
                    model=model_info["snapshot_name"],
                    matched_original=seed == 0,
                    pre_anchor_changed_bits=drift,
                ),
            )
            print("M5 warmup complete", case, seed, flush=True)
            raise CapturedWarmup()

        blocks[-1].register_forward_hook(finish)

    generate.load_pipeline, generate.install = load, install
    try:
        os.chdir(upstream)
        sys.argv = cli.author_argv("functional_m5", case, seed, target, recipe)
        try:
            with torch.inference_mode():
                generate.main()
        except CapturedWarmup:
            return
        raise RuntimeError("missed the warmup boundary")
    finally:
        os.chdir(cwd)
        generate.install, generate.load_pipeline = install_orig, load_orig
        pipeline.REPO_ID, sys.argv = model_orig, argv


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--seed", type=int, choices=[0, 1], required=True)
    p.add_argument("--resident", action="store_true")
    a = p.parse_args()
    capture(a.original.resolve(), a.output.resolve(), a.case, a.seed, resident=a.resident)
