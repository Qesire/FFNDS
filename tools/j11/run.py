"""Single-process J11 inference with the frozen Wan2.2 HHLL renderer."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
FFN = HERE.parent / "ffnds_fourstep"


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def verify_bundle(runtime=None, fit=None):
    """Check bytes before importing any model modules."""
    binding = json.loads((HERE / "binding.json").read_bytes())
    for name, entry in binding["frozen_sources"].items():
        root = FFN if name.startswith("fourstep_") else SOURCE
        if digest(root / name) != entry["sha256"]:
            raise ValueError(f"Repository source mismatch: {name}")
        if runtime and (name.startswith("attention_") or root == FFN):
            if digest(runtime / name) != entry["sha256"]:
                raise ValueError(f"Runtime source mismatch: {name}")
    if runtime:
        for name in ("generate.py", "generate_reference.py", "resident.py", "exact_port.py",
                     "attention_joint_action.py", "attention_P_k.npy", "base.json", "cohort.json"):
            if not (runtime / name).is_file():
                raise FileNotFoundError(f"Incomplete frozen J11 runtime: {name}")
    if fit and digest(fit / "FIT.sha256") != binding["fit_manifest_sha256"]:
        raise ValueError("Expected the original frozen attention calibration")
    return binding


def load_snapshot(name):
    key = "ffnds_j11_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, SOURCE / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[key]
            raise
    return sys.modules[key]


@contextmanager
def decoded_low_cache(online, codec):
    """Reuse the published C128 codec; never restore historical exact P rows.

    FFN u0's exact P64 sidecar is an independent, unchanged contract. This
    attention cache has no sidecar. Current native attention P64 teachers and
    final overwrites remain inside the original MassCenteredLow.approximate.
    """
    original_anchor, original_decode = online.low_cache, online.decode_base
    stats = dict(codec="C128_INT8", history_probe_interface="decoded-P", sidecar=False,
                 code_hashing=False, codeword_D2H=False, scale_validity_scalar_sync=True, anchors=0, decodes=0,
                 low_state_bytes=[], logical_low_payload_peak_bytes=0)
    live_bytes = 0

    def anchor(*args, **kwargs):
        nonlocal live_bytes
        state, recomputed = original_anchor(*args, **kwargs)
        route, rho, history, design, unused = state
        encoded = codec.encode(history, online.probes, basis=None, sidecar=False)
        if encoded.probe_history is not None or encoded.basis is not None:
            raise RuntimeError("The selected attention recipe requires C128 decoded-P without a sidecar")
        capacity = dict(encoded.bytes(), A=design.numel()*design.element_size(),
                        rho=rho.numel()*rho.element_size())
        stats["low_state_bytes"].append(capacity)
        live_bytes += sum(capacity.values())
        stats["logical_low_payload_peak_bytes"] = max(stats["logical_low_payload_peak_bytes"], live_bytes)
        stats["anchors"] += 1
        return (route, rho, encoded, design, unused), recomputed

    def decode(selected, rho, history, mean, scale):
        nonlocal live_bytes
        if not isinstance(history, codec.EncodedHistory) or history.probe_history is not None:
            raise RuntimeError("Expected the deployed INT8 decoded-P history")
        result = original_decode(selected, rho, history.decode(online.probes), mean, scale)
        stats["decodes"] += 1
        # A/rho have the same frozen geometry at every low layer.
        live_bytes -= sum(stats["low_state_bytes"][stats["decodes"]-1].values())
        return result

    online.low_cache, online.decode_base = anchor, decode
    try:
        yield stats
        if (stats["anchors"], stats["decodes"]) != (40,40):
            raise RuntimeError("Incomplete low-attention C128 encode/decode trajectory")
    finally:
        online.low_cache, online.decode_base = original_anchor, original_decode


def validate(record, source, counts):
    if record["source"] != source or record["experts"] != [0, 0, 1, 1]:
        raise RuntimeError("Unexpected source or expert schedule")
    if [record["video"][k] for k in ("width", "height", "frames", "fps")] != [832, 464, 81, 16]:
        raise RuntimeError("Unexpected video geometry")
    c = record["counters"]
    keys = ("tile_rows", "anchors", "hits", "encoded_anchors", "exact_probe_hits",
            "anchor_direct", "anchor_fallback")
    if c["variant"] != "wide8192_u0_int8" or tuple(c[k] for k in keys) != (8192, 80, 80, 80, 80, 80, 0):
        raise RuntimeError("Incomplete J11 FFN trajectory")
    keys = ("attention_sites", "anchors", "hits", "native_probe_queries")
    if tuple(counts[k] for k in keys) != (160, 80, 80, 5120):
        raise RuntimeError("Incomplete J11 attention trajectory")


class JointRuntime:
    """One worker owns one persistent u0-only FFN port and frozen attention fit."""

    def __init__(self, runtime_dir, fit_dir):
        runtime, fit = Path(runtime_dir).resolve(), Path(fit_dir).resolve()
        self.binding = verify_bundle(runtime, fit)
        self.source_manifest_sha256 = None
        # Frozen modules resolve their local assets relative to the working directory.
        os.chdir(runtime)
        sys.path.insert(0, str(runtime))
        self.torch = importlib.import_module("torch")
        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.generate = importlib.import_module("generate")
        centered = importlib.import_module("attention_mass_centered_low")
        for name in ("generate", "attention_mass_centered_low", "attention_online_structured",
                     "attention_panel_fit", "fourstep_anchor", "fourstep_hit"):
            module = importlib.import_module(name)
            if Path(module.__file__).resolve() != runtime / (name + ".py"):
                raise ValueError(f"Module outside the selected runtime: {name}")
        self.experiment = self.generate.Experiment()
        self.attention = centered.MassCenteredLow(self.experiment, fit)
        self.attention.mode = "centered"
        if self.attention.calibration != self.binding["calibration"] or len(self.attention.probes) != 64:
            raise ValueError("Unexpected attention calibration or probe count")
        self.codec = load_snapshot("d4_codec")
        self.torch.cuda.synchronize()
        gc.collect()
        self.torch.cuda.empty_cache()
        self.ffn = load_snapshot("u0_int8").make_port(self.experiment.base)
        self.torch.cuda.synchronize()

    def register_manifest(self, path):
        """Register school-private image/prompt rows using the existing interface."""
        if self.source_manifest_sha256 is not None:
            raise RuntimeError("One frozen source manifest per runtime is supported")
        raw_manifest = Path(path).resolve().read_bytes()
        manifest = json.loads(raw_manifest)
        seen = set()
        for row in manifest["sources"]:
            sid = row["source_id"]
            if sid in seen:
                raise ValueError(f"Duplicate source in the manifest: {sid}")
            seen.add(sid)
            if not Path(row["image_path"]).is_absolute():
                raise ValueError("Manifest image_path must be absolute")
            if digest(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"Image fingerprint differs: {sid}")
            if hashlib.sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"Prompt fingerprint differs: {sid}")
            if row.get("seed", self.binding["seed"]) != self.binding["seed"]:
                raise ValueError(f"Manifest seed differs: {sid}")
            if sid in self.experiment.rows:
                existing = self.experiment.rows[sid]
                if any(existing[k] != row[k] for k in ("image_sha256", "prompt_sha256")) or existing["seed"] != self.binding["seed"]:
                    raise ValueError(f"Previously registered source has a different identity: {sid}")
            self.experiment.rows[sid] = dict(row, record_id=sid, seed=self.binding["seed"])
        self.source_manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()

    def render(self, source, group):
        if not re.fullmatch(r"vbi_[0-9]{4}", source) or source not in self.experiment.rows:
            raise ValueError("Use a registered source")
        if self.experiment.rows[source]["seed"] != 42:
            raise ValueError("Expected seed 42")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", group):
            raise ValueError("Use a single output group name")
        output = self.experiment.output / group
        if any((output / (source + ext)).exists() for ext in (".json", ".mp4", ".full_method.json")):
            raise FileExistsError("Choose a fresh output group")
        attn = self.attention
        if attn.layer is not None or attn.anchor_shadow or attn.diagnostics:
            raise RuntimeError("Diagnostic attention state is active")
        context = attn.bind("OUT-D", audit=None, profile=False, archive_routes=False, high_step0=False)
        with self.torch.inference_mode(), decoded_low_cache(attn, self.codec) as stats, context as (counts, _, _):
            record = self.experiment.render(source, group, self.ffn, reuse=False)
        validate(record, source, counts)
        result = dict(arm="J11", source_id=source, record=record, attention=dict(counts), codec=stats,
                      runner_sha256=digest(__file__), binding_sha256=digest(HERE / "binding.json"),
                      source_manifest_sha256=self.source_manifest_sha256,
                      runtime_generate_sha256=digest(self.generate.__file__))
        self.generate.save(output / (source + ".full_method.json"), result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--fit-dir", type=Path)
    parser.add_argument("--cohort", type=Path, help="optional private manifest for additional sources")
    parser.add_argument("--source", action="append", help="registered source ID, repeatable")
    parser.add_argument("--group", help="fresh output group")
    parser.add_argument("--check", action="store_true", help="verify hashes without starting the model")
    args = parser.parse_args()
    if args.check:
        verify_bundle(args.runtime_dir, args.fit_dir)
        print("J11 source checks passed for the supplied paths")
        return
    if not (args.runtime_dir and args.fit_dir and args.source and args.group):
        parser.error("rendering requires --runtime-dir, --fit-dir, --source and --group")
    cohort = args.cohort.resolve() if args.cohort else None
    runner = JointRuntime(args.runtime_dir, args.fit_dir)
    if cohort:
        runner.register_manifest(cohort)
    for source in args.source:
        result = runner.render(source, args.group)
        print(json.dumps(dict(method="J11", source=source, wall_s=result["record"]["wall"])))


if __name__ == "__main__":
    main()
