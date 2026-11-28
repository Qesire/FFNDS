"""Run the D4 codec families or collect the shared C64 CAL moments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
from safetensors.torch import save_file

from d4_codec import EncodedHistory, check_device, encode
from ffnds_optim.config import OptimizationConfig
from ffnds_optim.runtime import OptimizedRuntime, digest


CAL = ("vbi_0032", "vbi_0304", "vbi_0456")
GEOMETRY = dict(tokens=31668, heads=40, channels=128, layers=40)


def load(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def bind_cal(stage, catalog):
    rows = {r["source_id"]: r for r in load(catalog)}
    target = stage / "CAL_INPUTS.json"
    write(target, dict(sources=[dict(rows[key], seed=42) for key in CAL]))
    return target


@contextmanager
def patch_state(online, anchor, hit=None):
    old_anchor, old_hit, old_decode = online.low_cache, online.approximate, online.decode_base
    online.low_cache = anchor(old_anchor)
    if hit is not None:
        online.approximate, online.decode_base = hit(old_hit, old_decode)
    try:
        yield
    finally:
        online.low_cache = old_anchor
        online.approximate = old_hit
        online.decode_base = old_decode


def cal(model, out, input_path):
    rd = []
    online = model.legacy_attention
    for source in CAL:
        layer = 0

        def wrap(original):
            def anchor(*args, **kwargs):
                nonlocal layer
                state, recomputed = original(*args, **kwargs)
                c = state[2]
                assert c.shape == (40, 31668, 128) and c.dtype == torch.bfloat16
                gram = torch.zeros((40,128,128), dtype=torch.float64, device=c.device)
                for start in range(0, c.size(1), 1024):
                    x = c[:, start:start + 1024].double()
                    gram.add_(x.transpose(1, 2) @ x)
                target = out / f"{source}_low{layer:02d}.npz"
                np.savez(target, ctc=gram.cpu().numpy(), row_count=np.int64(c.size(1)))
                rd.append(dict(source_id=source, layer=layer, split="CAL", expert="low", row_count=c.size(1),
                               file=target.name, sha256=digest(target)))
                layer += 1
                return state, recomputed
            return anchor

        with patch_state(online, wrap):
            model.render(source, "cal_capture")
        assert layer == 40
        print("D4_CAL_SOURCE_COMPLETE", source, flush=True)
    binding = model.binding
    write(out / "STATS_MANIFEST.json", dict(schema="ffnds_c128_uncentered_moments_v1", evidence_kind="MODEL_CAPTURE",
          expert="low", anchor_step=2, split="CAL", row_scope="all_anchor_tokens", statistic="sum_outer_product_uncentered",
          accumulation_dtype="float64", geometry=GEOMETRY, source_ids=CAL, source_manifest_sha256=digest(input_path),
          producer_run_id=os.environ["SLURM_JOB_ID"], records=rd, token_chunk=1024,
          binding=dict(model_binding_sha256=model.binding_sha256, checkpoint_manifest_sha256=binding["original_release_manifest_sha256"],
                       calibration_binding_sha256=binding["fit_manifest_sha256"], runtime_binding_sha256=digest(__file__))))


def gpu_bases(path, binding):
    d = load(path / "MANIFEST.json")
    assert d["eligible_for_model_runtime"] and d["evidence_kind"] == "MODEL_CAPTURE"
    assert d["binding"]["model_binding_sha256"] == binding and d["rank"] == 64
    records = d["files"]
    assert [r["layer"] for r in records] == list(range(40))
    bases = []
    for item in records:
        file = path / item["file"]
        assert digest(file) == item["sha256"]
        with np.load(file, allow_pickle=False) as archive:
            bits = archive["basis_bf16_bits"]
            assert bits.shape == (40,128,64) and hashlib.sha256(bits.tobytes()).hexdigest() == item["bf16_basis_array_sha256"]
            bases.append(torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).cuda())
    return bases, digest(path / "MANIFEST.json")


def videos(model, out, spec, inputs, previous, basis_dir):
    family = spec["family_id"]
    use_basis = family.startswith("d4_c64_")
    sidecar = family.endswith("_sidecar")
    assert family in ("d4_c64_sidecar", "d4_c64_decoded", "d4_c128i8_sidecar", "d4_c128i8_decoded")
    bases, basis_hash = gpu_bases(basis_dir, model.binding_sha256) if use_basis else (None, None)
    online = model.legacy_attention
    expected = {x["source_id"]: x["arms"]["centered"]["record"] for x in previous["quality"]}
    out = out.resolve()
    result = dict(status="running", family_id=family, spec_sha256=spec["_sha256"], basis_sha256=basis_hash,
                  adapter_sha256=digest(Path(__file__).with_name("d4_codec.py")), runner_sha256=digest(__file__),
                  model_binding_sha256=model.binding_sha256, job=os.environ["SLURM_JOB_ID"],
                  measurements="instrumented_quality_full_request", clips={})
    for row in inputs:
        ids, capacities = [], []
        source = row["source_id"]
        hits = 0

        def wrap_anchor(original):
            def anchor(*args, **kwargs):
                state, recomputed = original(*args, **kwargs)
                route, rho, c, design, unused = state
                assert c.shape == (40,31668,128) and unused is None and rho.dtype == torch.float32
                assert design.shape == (40,31668,31) and design.dtype == torch.bfloat16
                history = encode(c, online.probes, basis=bases[len(ids)] if bases is not None else None, sidecar=sidecar)
                ids.append(history.fingerprint())
                capacities.append(dict(history.bytes(), A=design.numel()*design.element_size(), rho=rho.numel()*rho.element_size()))
                return (route, rho, history, design, unused), recomputed
            return anchor

        def wrap_hit(original, decode_original):
            def decode(selected, rho, history, mean, scale):
                assert isinstance(history, EncodedHistory)
                return decode_original(selected, rho, history.decode(online.probes), mean, scale)

            def hit(q, k, v, state, arm, **kwargs):
                nonlocal hits
                value = original(q, k, v, state, arm, **kwargs)
                if arm == "OUT-D":
                    hits += 1
                    assert torch.equal(value[0].index_select(0, online.probes), value[1].transpose(0,1))
                return value
            return hit, decode

        print("D4_START", family, source, flush=True)
        with patch_state(online, wrap_anchor, wrap_hit):
            item = model.render(source, "quality")
        assert len(ids) == hits == 40
        record, ref = item["record"], expected[source]
        assert record["initial"] == ref["initial"] and record["flows"][:3] == ref["flows"][:3]
        assert record["latents"][:3] == ref["latents"][:3]
        assert tuple(item["attention"][k] for k in ("attention_sites","anchors","hits","native_probe_queries")) == (160,80,80,5120)
        assert tuple(record["counters"][k] for k in ("anchors","hits","tile_rows")) == (80,80,8192)
        assert [record["video"][k] for k in ("width","height","frames","fps")] == [832,464,81,16]
        final = model.experiment.pipe.runner.scheduler.latents.detach()
        assert model.experiment.v2.finite_tensor_sha(final, torch)["sha256"] == record["latents"][-1]
        trace = out / (source + ".final.safetensors")
        save_file({"latent": final.cpu().contiguous()}, str(trace))
        result["clips"][source] = dict(record=record, attention=item["attention"], code_sha256=ids,
            low_state_bytes=capacities, low_probe_overwrites=hits, final_latent_sha256=digest(trace))
        write(out / "RESULT.json", result)
        print("D4_SOURCE_COMPLETE", family, source, flush=True)
    assert len(result["clips"]) == 5
    result["status"] = "complete"
    write(out / "RESULT.json", result)


def main(args):
    for key in ("runtime", "fit", "binding", "out", "inputs", "catalog", "spec", "basis", "reference"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    check_device("cuda")
    print("D4_DEVICE_CODEC_PASS", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model = OptimizedRuntime(args.runtime, args.fit, OptimizationConfig(name="frozen"), binding_path=args.binding)
    input_path = bind_cal(args.out, args.catalog) if args.action == "cal" else args.inputs
    model.register_manifest(input_path)
    if args.action == "cal":
        cal(model, args.out, input_path)
    else:
        spec = dict(load(args.spec), _sha256=digest(args.spec))
        videos(model, args.out, spec, load(input_path)["sources"], load(args.reference), args.basis)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cal", "video"))
    for name in ("runtime", "fit", "binding", "out", "inputs", "catalog", "spec", "basis", "reference"):
        p.add_argument("--" + name, type=Path)
    main(p.parse_args())
