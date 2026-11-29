"""Fresh four-arm D4 render series using the pinned methods and archived trace oracles."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save_file

from centered_runtime import FrozenCenteredRuntime
from d4_codec import EncodedHistory, check_device, encode
from run_d4 import patch_state


ARMS = ("dense", "wide8192", "centered", "int8_sidecar")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1), (2, 1, 3, 0))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(runtime, fit, binding, manifest, archive, codec_archive, plan, out, index):
    spec = read(plan)
    assert spec["sources"] == [item["source_id"] for item in read(manifest)["sources"]]
    assert spec["seed"] == 42 and spec["arms"] == list(ARMS)
    assert os.environ["SLURM_JOB_PARTITION"] == "P107-A100"
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_device("cuda")
    start = time.perf_counter()
    rt = FrozenCenteredRuntime(runtime, fit, binding)
    rt.register_manifest(manifest)
    online = rt.attention
    exp = rt.experiment
    torch.cuda.synchronize()
    cold = time.perf_counter() - start
    source = spec["sources"][index]
    assert digest(archive) == spec["frozen_generation_sha256"]
    prior = {r["source_id"]: r["arms"] for r in read(archive)["quality"]}[source]
    codec = read(codec_archive)
    assert codec["status"] == "complete" and codec["family_id"] == "d4_c128i8_sidecar"
    order = [ARMS[i] for i in ORDERS[index]]
    out.mkdir(exist_ok=True)
    result = dict(job=exp.job, gpu=exp.state["gpu"], gpu_name=torch.cuda.get_device_name(0), source=source,
        input_image_sha256=exp.rows[source]["image_sha256"], input_prompt_sha256=exp.rows[source]["prompt_sha256"],
        seed=42, plan_sha256=digest(plan), common_method_sha256=rt.binding_sha256,
        runner_sha256=digest(__file__), codec_adapter_sha256=digest(Path(__file__).with_name("d4_codec.py")),
        source_manifest_sha256=digest(manifest), cold_init_seconds=cold, order=order, warmups={}, arms={})

    def render(sid, arm, group):
        anchors, hits, sizes = 0, 0, []

        def wrap_anchor(original):
            def build(*args, **kwargs):
                nonlocal anchors
                state, count = original(*args, **kwargs)
                route, rho, c, design, unused = state
                assert c.shape == (40, 31668, 128) and c.dtype == torch.bfloat16 and unused is None
                stored = encode(c, online.probes, sidecar=True)
                anchors += 1
                sizes.append(dict(stored.bytes(), A=design.numel()*design.element_size(),
                                  rho=rho.numel()*rho.element_size()))
                return (route, rho, stored, design, unused), count
            return build

        def wrap_hit(original, original_decode):
            def hit(q, k, v, state, arm_name, **kwargs):
                nonlocal hits
                output = original(q, k, v, state, arm_name, **kwargs)
                if arm_name == "OUT-D":
                    hits += 1
                return output

            def decode(selected, rho, history, mean, scale):
                assert isinstance(history, EncodedHistory)
                return original_decode(selected, rho, history.decode(online.probes), mean, scale)
            return hit, decode

        with patch_state(online, wrap_anchor, wrap_hit) if arm == "int8_sidecar" else nullcontext():
            sample = rt.render(sid, group, "centered" if arm == "int8_sidecar" else arm)
        if arm == "int8_sidecar":
            assert anchors == hits == 40
        sample.update(arm=arm, low_codec_anchors=anchors, low_codec_hits=hits, low_codec_state_bytes=sizes)
        return sample

    for arm in order:
        warm = render(spec["warmup_source"], arm, "warm_" + arm)
        result["warmups"][arm] = warm["record"]["wall"]
    for arm in order:
        item = render(source, arm, arm)
        record = item["record"]
        reference = codec["clips"][source]["record"] if arm == "int8_sidecar" else prior[arm]["record"]
        assert rt.generate.equal_trace(record, reference), ("deployed trace mismatch", source, arm)
        final = exp.pipe.runner.scheduler.latents.detach()
        assert exp.v2.finite_tensor_sha(final, torch)["sha256"] == record["latents"][-1]
        terminal = out / (arm + ".final.safetensors")
        save_file({"latent": final.cpu().contiguous()}, str(terminal))
        item.update(final_latent_sha256=digest(terminal), exact_archive_trace=True)
        result["arms"][arm] = item
        print("D4_SERIES_ARM_COMPLETE", source, arm, record["wall"], flush=True)
    assert len({x["record"]["initial"] for x in result["arms"].values()}) == 1
    result["status"] = "complete"
    (out / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
    print("D4_SERIES_SOURCE_COMPLETE", source, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "fit", "binding", "manifest", "archive", "codec-archive", "plan", "out"):
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--index", type=int, choices=range(5), required=True)
    main(**vars(p.parse_args()))
