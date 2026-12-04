"""Refit both T2V FFN time roles using the I2V per-source P512 sampler and CAL3 compiler."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import panel512
from run_wan21_distill_pair import LAYERS, MODEL_SHA256, PROMPT_INDEX, SHAPE, digest, init_pipeline
from transfer_calibration import CAL_ROWS, PAIRS, SEED, Calibration, write_json


SOURCES = tuple(f"prompt_{i + 1:04d}" for i in CAL_ROWS)


class CaptureFFN(Calibration):
    """Reuse the validated pre-W1 and native gate hooks without attention instrumentation."""

    def __init__(self, out):
        self.out = out
        self.references = []

    def start_source(self, source):
        self.start(source)
        self.panel, self.geometry = panel512.make_panel(source, SEED, SHAPE)
        self.coords = np.column_stack(np.unravel_index(self.panel, SHAPE))
        self.panel_sha = self.geometry["token_id_sha256_le_int64"]
        self.ids = torch.as_tensor(self.panel, device="cuda")


def raw_sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def capture(args):
    from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer

    prompts = json.loads(args.prompts.read_bytes())
    assert len({prompts[k]["underlying_prompt"] for k in (*CAL_ROWS, PROMPT_INDEX)}) == len(CAL_ROWS) + 1
    recorder = CaptureFFN(args.out)
    pipe, _, binding = init_pipeline(args.base, args.checkpoint, args.official, "flash_attn2")
    scheduler = pipe.runner.scheduler
    original_post = scheduler.step_post
    sources = {}
    coordinates = set()
    with recorder.bind_ffn(WanTransformerInfer, binding["WanTransformerInfer"]):
        for index, source in zip(CAL_ROWS, SOURCES):
            recorder.start_source(source)
            coordinates.update(recorder.panel.tolist())
            record = dict(prompt_sha256=hashlib.sha256(prompts[index]["prompt"].encode()).hexdigest(),
                          panel_sha256=recorder.panel_sha, step_after_sha256=[])
            def tracked_step():
                step = int(scheduler.step_index)
                assert step == len(record["step_after_sha256"])
                if step == 0:
                    record["initial_sha256"] = raw_sha(scheduler.latents)
                result = original_post()
                record["step_after_sha256"].append(raw_sha(scheduler.latents))
                return result

            scheduler.generator = None
            scheduler.step_post = tracked_step
            try:
                pipe.generate(seed=SEED, prompt=prompts[index]["prompt"], return_result_tensor=True)
            finally:
                scheduler.step_post = original_post
            assert recorder.ffn_calls == 4 * LAYERS and recorder.pending_u is None
            assert len(record["step_after_sha256"]) == 4
            sources[source] = record
            print("T2V_FFN_CAPTURE_OK", source, recorder.panel_sha, flush=True)
    assert len({r["initial_sha256"] for r in sources.values()}) == 1
    assert len({r["panel_sha256"] for r in sources.values()}) == len(SOURCES)
    assert len(recorder.references) == len(SOURCES) * 4 * LAYERS
    write_json(args.out / "ffn_capture.json", dict(
        model_sha256=MODEL_SHA256, grid=SHAPE, seed=SEED, scheduler_seed_reset_per_source=True,
        calibration_rows=[i+1 for i in CAL_ROWS], held_row=PROMPT_INDEX+1,
        sources=sources, source_sha256=binding, sampler_sha256=digest(Path(panel512.__file__)),
        sampler_version=panel512.VERSION, numpy_version=np.__version__, distinct_panel_positions=len(coordinates),
        references=recorder.references))


def fit(args):
    import compile_sites
    import fit_orig

    capture_path = args.out / "ffn_capture.json"
    capture = json.loads(capture_path.read_bytes())
    assert capture["model_sha256"] == MODEL_SHA256 and tuple(capture["sources"]) == SOURCES
    assert len(capture["references"]) == len(SOURCES) * 4 * LAYERS
    compile_sites.CAL = fit_orig.CAL = SOURCES
    binding = dict(checkpoints={role: dict(path=str(args.checkpoint), sha256=MODEL_SHA256)
                                for role in PAIRS}, sites={})
    pairs = {}
    for ref in capture["references"]:
        source, step, layer = ref["source"], ref["step"], ref["layer"]
        assert ref["token_id_sha256_le_int64"] == capture["sources"][source]["panel_sha256"]
        role = PAIRS[step // 2]
        pair = pairs.setdefault((source, role, layer), dict(source=source, expert=role))
        assert ref["key"] not in pair
        pair[ref["key"]] = ref
    sites = {}
    for role in PAIRS:
        for layer in range(LAYERS):
            inputs = [[pairs[source, role, layer][key]["panel"]["sha256"] for key in ("anchor", "hit")]
                      for source in SOURCES]
            record = compile_sites.compile_site(binding, pairs, role, layer, args.out)
            assert record["input_panel_sha256"] == inputs and tuple(record["cal_sources"]) == SOURCES
            assert record["checkpoint_sha256"] == MODEL_SHA256
            relative = Path("params") / role / f"{layer:02}.pt"
            assert Path(record["path"]).resolve() == (args.out / relative).resolve()
            sites[f"{role}{layer:02}"] = dict(record, path=(Path("calibration") / relative).as_posix())
    write_json(args.out / "FFN_PARAMS.json", dict(
        status="PASS", checkpoint_sha256=MODEL_SHA256, capture_sha256=digest(capture_path), sites=sites,
        source_names=SOURCES, panel_positions=capture["distinct_panel_positions"]))
    print("T2V_FFN_FIT_COMPLETE", len(sites), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("capture", "fit"):
        sub = subcommands.add_parser(phase)
        for name in (("out", "checkpoint", "base", "official", "prompts") if phase == "capture" else ("out", "checkpoint")):
            sub.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        (capture if args.phase == "capture" else fit)(args)
