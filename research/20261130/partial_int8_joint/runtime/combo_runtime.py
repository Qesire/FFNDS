"""Existing four-step model + accepted u0-only cache + C128 INT8 decoded-P.

No new quantization kernel and no replayed model outputs. All native anchors,
current P teachers, and downstream layers execute on this run's own state.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
ARMS = ("D4", "M00", "F10", "A01", "J11")
PARTIAL_FFN = frozenset(("F10", "J11"))
INT8_ATTENTION = frozenset(("A01", "J11"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_snapshot(name):
    module_name = "partial_joint_frozen_" + name
    if module_name not in sys.modules:
        path = SOURCE / (name + ".py")
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        if name == "summarize_medium_eval":
            sys.modules.setdefault("centered_runtime", load_snapshot("centered_runtime"))
        spec.loader.exec_module(module)
    return sys.modules[module_name]


FrozenCenteredRuntime = load_snapshot("centered_runtime").FrozenCenteredRuntime


def verify_bundle():
    binding = json.loads((HERE / "SOURCE_BINDING.json").read_text())
    for entry in binding["files"]:
        if digest(HERE / entry["local"]) != entry["sha256"]:
            raise ValueError("Frozen dependency changed: " + entry["local"])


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


class JointRuntime(FrozenCenteredRuntime):
    """Reuse archived registration/capture; allocate only the active FFN port."""
    def __init__(self, runtime_dir, fit_dir, binding_path=None):
        verify_bundle()
        self.runtime, self.fit = Path(runtime_dir).resolve(), Path(fit_dir).resolve()
        binding_path = Path(binding_path or SOURCE / "FROZEN_METHOD_BINDING.json").resolve()
        self.binding = json.loads(binding_path.read_text())
        self.binding_sha256, self.runner_sha256 = digest(binding_path), digest(__file__)
        self.source_manifest_sha256 = None
        for name, expected in self.binding["required_runtime_sources_sha256"].items():
            if digest(self.runtime/name) != expected:
                raise ValueError("Frozen runtime source mismatch: " + name)
        if digest(self.fit/"FIT.sha256") != self.binding["fit_manifest_sha256"]:
            raise ValueError("The original frozen calibration is required")
        os.chdir(self.runtime)
        sys.path.insert(0, str(self.runtime))
        self.torch = importlib.import_module("torch")
        self.generate = importlib.import_module("generate")
        centered = importlib.import_module("attention_mass_centered_low")
        for module in (self.generate, centered):
            if Path(inspect.getfile(module)).resolve().parent != self.runtime:
                raise ValueError("Import resolved outside the selected school runtime")
        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.experiment = self.generate.Experiment()
        self._centered_module = centered
        self.attention = None  # Independent Dense4 peak must not retain unused CAL/cache tensors.
        self.runtime_generate_sha256 = digest(inspect.getfile(self.generate))
        self.u0 = load_snapshot("u0_int8")
        self.codec = load_snapshot("d4_codec")
        self.ffn = None
        self.ffn_kind = "native"
        self.port_epoch = 0
        self.setup_events = []

    def activate(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        if arm != "D4" and self.attention is None:
            self.attention = self._centered_module.MassCenteredLow(self.experiment, self.fit)
            self.attention.mode = "centered"
            if self.attention.calibration != self.binding["calibration"] or len(self.attention.probes) != 64:
                raise ValueError("Frozen attention calibration/P64 differs")
        wanted = "native" if arm == "D4" else "u0_int8" if arm in PARTIAL_FFN else "bf16"
        if wanted == self.ffn_kind:
            return False
        # In particular, never first construct the BF16 30.2 GiB slots and
        # then add the partial 24.28 GiB slots beside them.
        self.torch.cuda.synchronize()
        before_release = int(self.torch.cuda.memory_allocated())
        self.ffn = None
        gc.collect()
        self.torch.cuda.empty_cache()
        after_release = int(self.torch.cuda.memory_allocated())
        start = perf_counter()
        if wanted == "u0_int8":
            self.ffn = self.u0.make_port(self.experiment.base)
        elif wanted == "bf16":
            self.ffn = self.experiment.build("wide8192")
        self.torch.cuda.synchronize()
        self.ffn_kind = wanted
        self.port_epoch += 1
        self.setup_events.append(dict(arm=arm, active_ffn=wanted, seconds=perf_counter()-start,
                                      port_epoch=self.port_epoch, before_release_allocated=before_release,
                                      after_release_allocated=after_release,
                                      after_build_allocated=int(self.torch.cuda.memory_allocated()),
                                      scope="port preparation outside formal request timing"))
        return True

    def render(self, source, group, arm="J11", capture_final_latent=False):
        self.activate(arm)
        if source not in self.experiment.rows or Path(group).is_absolute() or ".." in Path(group).parts:
            raise ValueError("Use a registered source and a relative fresh output group")
        receipt = self.experiment.output / group / (source+".json")
        if receipt.exists():
            raise FileExistsError("Refusing to reuse a previous render: " + str(receipt))
        if self.attention is not None and (self.attention.layer is not None or self.attention.anchor_shadow or self.attention.diagnostics):
            raise RuntimeError("Diagnostic attention state is active")
        context = (self.attention.bind("OUT-D", audit=None, profile=False, archive_routes=False, high_step0=False)
                   if arm != "D4" else nullcontext(({},[],[])))
        compression = decoded_low_cache(self.attention, self.codec) if arm in INT8_ATTENTION else nullcontext(None)
        capture = self._capture_final_latent() if capture_final_latent else nullcontext(None)
        kwargs = {"reuse":False} if "reuse" in inspect.signature(self.experiment.render).parameters else {}
        with self.torch.inference_mode(), capture as final_state, compression as codec_stats, context as (counts,_,_):
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            record = self.experiment.render(source, group, self.ffn, **kwargs)
            self.torch.cuda.synchronize()
            external_wall = perf_counter()-started
            peak_allocated = int(self.torch.cuda.max_memory_allocated())
            peak_reserved = int(self.torch.cuda.max_memory_reserved())
        if record["source"] != source or record["experts"] != [0,0,1,1]:
            raise RuntimeError("Expected the candidate's complete HHLL trajectory")
        if [record["video"][k] for k in ("width","height","frames","fps")] != [832,464,81,16]:
            raise RuntimeError("Expected the complete original video geometry")
        if arm != "D4":
            c = record["counters"]
            if tuple(c[k] for k in ("tile_rows","anchors","hits")) != (8192,80,80):
                raise RuntimeError("Incomplete frozen FFN execution")
            if arm in PARTIAL_FFN:
                if c["variant"] != "wide8192_u0_int8" or tuple(c[k] for k in
                        ("encoded_anchors","exact_probe_hits","anchor_direct","anchor_fallback")) != (80,80,80,0):
                    raise RuntimeError("The accepted u0-only compressed path did not execute")
            elif c["variant"] != "wide8192":
                raise RuntimeError("Expected the frozen BF16 wide8192 FFN")
            if tuple(counts[k] for k in ("attention_sites","anchors","hits","native_probe_queries")) != (160,80,80,5120):
                raise RuntimeError("Incomplete original attention/P64 execution")
        final_latent = None
        if capture_final_latent:
            from safetensors.torch import save_file
            path = receipt.with_name(source+".final_latent.safetensors")
            save_file(final_state,str(path))
            tensor = final_state["latent"]
            final_latent = dict(path=str(path.resolve()),sha256=digest(path),bytes=path.stat().st_size,
                                shape=list(tensor.shape),dtype=str(tensor.dtype),tensor_name="latent",capture_step=3)
        wrapped = dict(arm=arm,source_id=source,record=record,attention=dict(counts),codec=codec_stats,
                       candidate_id="partial_u0_C128_int8_decoded_P" if arm == "J11" else arm,
                       binding_sha256=self.binding_sha256,runner_sha256=self.runner_sha256,
                       source_manifest_sha256=self.source_manifest_sha256,
                       runtime_generate_sha256=self.runtime_generate_sha256,
                       method=dict(ffn="u0_only_INT8_exact_FFN_P64" if arm in PARTIAL_FFN else self.ffn_kind,
                                   low_attention="C128_INT8_decoded_P" if arm in INT8_ATTENTION else
                                                 "native" if arm == "D4" else "BF16_mass_centered",
                                   weights="original_BF16",current_P_teachers="unchanged",
                                   new_recovery_gain=False),
                       trajectory_saved=False,diagnostic_replay=False,final_latent_saved=bool(capture_final_latent),
                       final_latent=final_latent,quality_capture_in_timing_window=bool(capture_final_latent),
                       execution_flags=dict(codec_hashing=False,codec_codeword_D2H=False,
                                            codec_scale_validity_scalar_sync=arm in INT8_ATTENTION,profile=False,audit=False,
                                            archive_routes=False,one_live_ffn_port=True),
                       measured=dict(original_full_request_seconds=record["wall"],
                                     wrapper_full_request_seconds=external_wall,
                                     peak_allocated_bytes=peak_allocated,peak_reserved_bytes=peak_reserved,
                                     peak_scope="actual CUDA allocator peak; same-process library caches may persist"))
        self.generate.save(receipt.with_name(source+".full_method.json"),wrapped)
        return wrapped
