"""Compare native FA2 with the calibrated J11 transfer on one held-out T2V prompt."""
import argparse
from contextlib import closing, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import imageio_ffmpeg
import torch

from run_wan21_distill_pair import LAYERS, MODEL_SHA256, PROMPT_INDEX, SHAPE, STEPS, digest, init_pipeline
from transfer_calibration import ROWS, attention_geometry, write_json


BACKEND = "ffnds_t2v_j11"
ARMS = ("dense", "j11")


def make_ffn(params, probes):
    import fourstep_anchor

    source = Path(__file__).with_name("u0_int8.py")
    code = source.read_text()
    old_init = "fourstep_hit.make_hit(8192,reuse_base=True))"
    assert code.count(old_init) == 1 and code.count("31668") == 1
    code = code.replace("31668", str(ROWS)).replace(old_init, f"fourstep_hit.make_hit(8192,reuse_base=True), grid={SHAPE})")
    namespace = dict(__name__="u0_int8_wan21", __file__=str(source))
    exec(compile(code, str(source), "exec"), namespace)
    verify = namespace["_checked_source"]

    def checked_source(module, fingerprint):
        result = verify(module, fingerprint)
        if module is fourstep_anchor:
            assert result.count("31668") == 4
            return result.replace("31668", str(ROWS))
        return result

    namespace["_checked_source"] = checked_source
    active = [f"{pair}{i:02}" for pair in ("high", "low") for i in range(LAYERS)]
    scope = dict(cal_manifest=dict(path=str(params), sha256=digest(params)), active_sites=active,
                 observer_ids=probes.tolist(), residency=dict(tile_rows=512))
    return namespace["make_port"](scope)


class RecoveredAttention:
    def __init__(self, fit):
        from attention_mass_centered_low import MassCenteredLow, moments, encode, decode
        import d4_codec

        self.online = attention_geometry()
        self.base = MassCenteredLow.__new__(MassCenteredLow)
        state = self.base
        state.probes = fit["probes"].cuda()
        state.pv = fit["P_v"].cuda()
        state.fits = {}
        for pair, basis_name, arm_name in (("high", "out_current", "OUT-ABS"), ("low", "out_delta", "OUT-D")):
            entry = fit[pair]
            state.fits[pair] = (
                {basis_name: {"basis": entry["basis"].cuda()}}, {arm_name: entry["lambda_value"]},
                entry["output_scale"], None)
        state.mode, state.layer = "centered", None
        state.flex = torch.compile(self.online.flex_attention, fullgraph=True, dynamic=False)
        state.get_moments = torch.compile(moments, fullgraph=True, dynamic=False)
        state.encode_cache = torch.compile(encode, fullgraph=True, dynamic=False)
        decode_base = torch.compile(decode, fullgraph=True, dynamic=False)

        def decoded_base(selected, rho, history, mean, scale):
            assert isinstance(history, d4_codec.EncodedHistory) and history.probe_history is None
            return decode_base(selected, rho, history.decode(state.probes), mean, scale)

        state.decode_base = decoded_base
        self.codec = d4_codec
        self.slots = {}
        self.counts = dict(sites=0, anchors=0, hits=0, native_probe_queries=0, c128_anchors=0, c128_decodes=0)

    def apply(self, step, layer, q, k, v, native):
        if step % 2 == 0:
            self.counts["anchors"] += 1
            route, _ = self.base.route(q, k)
            if step == 0:
                self.slots[layer] = route
                return native()
            # Native FA2 uses this same function and layout, with dropout disabled.
            from lightx2v.common.ops.attn.flash_attn import flash_attn_func_v2
            full, lse, unused = flash_attn_func_v2(q[None], k[None], v[None], return_attn_probs=True)
            assert unused is None or unused.numel() == 0
            assert lse.shape == (1, 40, ROWS)
            dense = full[0].transpose(0, 1)
            values, _ = self.base.low_cache(q, k, v, route, dense, lse[0], "OUT-D")
            route, rho, history, design, empty = values
            packed = self.codec.encode(history, self.base.probes, sidecar=False)
            self.slots[layer] = route, rho, packed, design, empty
            self.counts["c128_anchors"] += 1
            return full.reshape(ROWS, -1)
        arm = "OUT-ABS" if step == 1 else "OUT-D"
        predicted, _, _ = self.base.approximate(q, k, v, self.slots.pop(layer), arm)
        self.counts["hits"] += 1
        self.counts["native_probe_queries"] += 64
        self.counts["c128_decodes"] += int(step == 3)
        return predicted.reshape(ROWS, -1)


def register(attention):
    from lightx2v.common.ops.attn.flash_attn import FlashAttn2Weight
    from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

    calls = []

    @ATTN_WEIGHT_REGISTER(BACKEND)
    class T2VAttention(FlashAttn2Weight):
        def apply(self, q, k, v, *, block_idx, scheduler, grid_sizes, **kwargs):
            assert tuple(grid_sizes) == SHAPE
            assert q.shape == k.shape == v.shape == (ROWS, 40, 128)
            assert q.dtype == k.dtype == v.dtype == torch.bfloat16
            assert not kwargs.get("causal", False) and kwargs.get("softmax_scale") is None
            step, layer = int(scheduler.step_index), block_idx
            assert (step, layer) == divmod(len(calls), LAYERS)
            calls.append((step, layer))
            native = super().apply

            def fallback():
                return native(q, k, v, block_idx=layer, scheduler=scheduler, grid_sizes=grid_sizes, **kwargs)

            if attention is None:
                return fallback()
            attention.counts["sites"] += 1
            return attention.apply(step, layer, q, k, v, fallback)

    return calls


def tensor_sha(x):
    return sha256(x.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def generate_request(pipe, row, video, ffn, owner, source):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with ffn.trajectory() if ffn is not None else nullcontext():
        with ffn.bind(owner, source["WanTransformerInfer"]) if ffn is not None else nullcontext():
            pipe.generate(seed=row["seed"], prompt=row["prompt"], save_result_path=str(video))
    torch.cuda.synchronize()
    return dict(seconds=perf_counter() - start, cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                cuda_reserved_bytes=torch.cuda.max_memory_reserved())


def validate_trajectory(calls, attention, ffn):
    assert len(calls) == LAYERS * 4
    if attention is not None:
        assert not attention.slots and tuple(attention.counts.values()) == (160, 80, 80, 5120, 40, 40)
        counts = ffn.counters
        assert tuple(counts[k] for k in ("sites", "anchors", "hits", "anchor_direct", "anchor_fallback",
            "encoded_anchors", "exact_probe_hits", "tile_rows")) == (160, 80, 80, 80, 0, 80, 80, 8192)


def benchmark(args, pipe, row, ffn, attention, calls, owner, source, load_seconds, setup_seconds):
    device = torch.cuda.get_device_properties(0)
    result = dict(arm=args.arm, model_sha256=MODEL_SHA256, prompt_index=PROMPT_INDEX + 1, seed=row["seed"],
                  geometry=[832, 480, 81, 16], job=os.environ["SLURM_JOB_ID"], gpu=device.name,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  gpu_uuid=str(getattr(device, "uuid", "")), source_sha256=source,
                  model_loading_seconds=load_seconds, setup_seconds=setup_seconds,
                  warmup=[], formal=[])
    receipt = args.out / (args.arm + "_steady.json")
    video = args.out / (args.arm + "_timing.mp4")
    for iteration in range(1 + args.steady_repeats):
        label = "warmup" if iteration == 0 else "formal"
        calls.clear()
        if attention is not None:
            assert not attention.slots
            attention.counts = dict.fromkeys(attention.counts, 0)
        # The runner retains its RNG across requests. Recreate it at the fixed
        # request seed so each timed request uses the same prompt and initial noise.
        pipe.runner.scheduler.generator = None
        print("T2V_STEADY_BEGIN", args.arm, label, iteration, flush=True)
        observed = generate_request(pipe, row, video, ffn, owner, source)
        validate_trajectory(calls, attention, ffn)
        observed["new_packed_sites"] = ffn.counters["new_packed_sites"] if ffn is not None else 0
        assert observed["new_packed_sites"] == (80 if ffn is not None and iteration == 0 else 0)
        observed["mp4_sha256"] = digest(video)
        if iteration == 0:
            with closing(imageio_ffmpeg.read_frames(str(video))) as reader:
                meta = next(reader)
                assert tuple(meta["size"]) == (832, 480) and meta["fps"] == 16
                assert sum(1 for _ in reader) == 81
        else:
            observed["matches_warmup_mp4"] = observed["mp4_sha256"] == result["warmup"][0]["mp4_sha256"]
        video.unlink()
        result[label].append(observed)
        write_json(receipt, result)
        print("T2V_STEADY_COMPLETE", args.arm, label, iteration, round(observed["seconds"], 4), flush=True)


def run(args):
    from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    row = json.loads(args.prompts.read_bytes())[PROMPT_INDEX]
    assert row["underlying_prompt"] == "a person swimming in ocean" and row["seed"] == 0
    args.out.mkdir(exist_ok=True, parents=True)
    video = args.out / (args.arm + ".mp4")
    receipt = video.with_suffix(".json")
    if receipt.is_file() and not args.steady_repeats:
        assert json.loads(receipt.read_bytes())["mp4_sha256"] == digest(video)
        return
    attention = ffn = None
    setup_seconds = None
    if args.arm == "j11":
        fit_path, params = (args.cal / name for name in ("attention.pt", "PARAMS.json"))
        calibration = json.loads(params.read_bytes())
        assert calibration["checkpoint_sha256"] == MODEL_SHA256
        assert digest(fit_path) == calibration["attention_sha256"]
        for name, record in calibration["sites"].items():
            assert Path(record["path"]) == Path("calibration/params") / name[:-2] / (name[-2:] + ".pt")
            record["path"] = str(args.cal.resolve() / "params" / name[:-2] / (name[-2:] + ".pt"))
        params = args.out / "resolved_ffn_params.json"
        write_json(params, calibration)
        fit = torch.load(fit_path, weights_only=True, map_location="cpu")
        attention = RecoveredAttention(fit)
    calls = register(attention)
    pipe, load_seconds, source = init_pipeline(args.base, args.checkpoint, args.official, BACKEND)
    if attention is not None:
        start = perf_counter()
        ffn = make_ffn(params, fit["probes"])
        torch.cuda.synchronize()
        setup_seconds = perf_counter() - start

    if args.steady_repeats:
        benchmark(args, pipe, row, ffn, attention, calls, WanTransformerInfer, source, load_seconds, setup_seconds)
        return

    scheduler = pipe.runner.scheduler
    saved = {}
    step_post = scheduler.step_post

    def tracked_step():
        if scheduler.step_index == 0:
            saved["initial"] = scheduler.latents.detach().clone()
        step_post()
        if scheduler.step_index in (0, 3):
            saved[int(scheduler.step_index)] = scheduler.latents.detach().clone()

    scheduler.step_post = tracked_step
    peak = generate_request(pipe, row, video, ffn, WanTransformerInfer, source)
    request_seconds = peak.pop("seconds")
    validate_trajectory(calls, attention, ffn)
    assert set(saved) == {"initial", 0, 3}
    assert all(x.isfinite().all().item() for x in saved.values())
    with closing(imageio_ffmpeg.read_frames(str(video))) as reader:
        metadata = next(reader)
        assert tuple(metadata["size"]) == (832, 480) and metadata["fps"] == 16
        assert sum(1 for _ in reader) == 81
    final = saved[3].cpu()
    torch.save(final, args.out / (args.arm + "_final_latent.pt"))
    summary = dict(status="COMPLETE", arm=args.arm, model_sha256=MODEL_SHA256, scheduler=type(scheduler).__name__,
        config_denoising_steps=STEPS, steps=[float(x) for x in scheduler.timesteps.cpu()], cfg=False,
        prompt_index=PROMPT_INDEX + 1, prompt_sha256=sha256(row["prompt"].encode()).hexdigest(), seed=row["seed"],
        geometry=[832, 480, 81, 16], model_loading_seconds=load_seconds, ffn_setup_seconds=setup_seconds,
        first_request_seconds=request_seconds, initial_sha256=tensor_sha(saved["initial"]),
        first_step_sha256=tensor_sha(saved[0]), final_latent_sha256=tensor_sha(final), source_sha256=source,
        mp4_sha256=digest(video), attention=attention.counts if attention is not None else None,
        ffn=ffn.counters if ffn is not None else None, **peak)
    write_json(receipt, summary)
    print("WAN21_J11_VIDEO_VERIFIED", args.arm, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    for field in ("out", "base", "checkpoint", "official", "prompts", "cal"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--steady-repeats", type=int, choices=range(4), default=0)
    run(parser.parse_args())
