"""Frozen dependencies, request guards, and optional numerical tests."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
J11 = ROOT / "tools" / "j11"
spec = importlib.util.spec_from_file_location("j11", J11 / "run.py")
j11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j11)


def example():
    c = dict(variant="wide8192_u0_int8", tile_rows=8192, anchors=80, hits=80, encoded_anchors=80,
             exact_probe_hits=80, anchor_direct=80, anchor_fallback=0)
    row = dict(source="vbi_0392", experts=[0, 0, 1, 1], counters=c,
               video=dict(width=832, height=464, frames=81, fps=16))
    attn = dict(attention_sites=160, anchors=80, hits=80, native_probe_queries=5120)
    return row, attn


class J11Tests(unittest.TestCase):
    def test_dependencies(self):
        contract = j11.verify_bundle()
        self.assertEqual(len(contract["frozen_sources"]), 7)
        self.assertEqual(contract["method"], "J11")
        manifest = (J11 / "wan21" / "SOURCE.sha256").read_text().splitlines()
        self.assertEqual(len(manifest), 5)
        for line in manifest:
            digest, name = line.split()
            self.assertEqual(j11.digest(J11 / "wan21" / name), digest)
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "FIT.sha256").write_text("different fit")
            with self.assertRaises(ValueError):
                j11.verify_bundle(fit=Path(temp))

    def test_counts_and_identity(self):
        row, attn = example()
        j11.validate(row, "vbi_0392", attn)
        for key in row["counters"]:
            broken = dict(row, counters=dict(row["counters"], **{key: -1}))
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                j11.validate(broken, "vbi_0392", attn)
        for key in attn:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                j11.validate(row, "vbi_0392", dict(attn, **{key: 0}))
        with self.assertRaises(RuntimeError):
            j11.validate(dict(row, experts=[0, 1, 0, 1]), "vbi_0392", attn)

    def test_source_binding_and_fresh_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image, manifest = root / "image", root / "manifest.json"
            image.write_bytes(b"fixture")
            row = dict(source_id="vbi_0392", image_path=str(image), image_sha256=j11.digest(image),
                       prompt="test", prompt_sha256=sha256(b"test").hexdigest())
            manifest.write_text(json.dumps({"sources": [row]}))
            runner = j11.JointRuntime.__new__(j11.JointRuntime)
            runner.binding = dict(seed=42)
            runner.source_manifest_sha256 = None
            runner.experiment = SimpleNamespace(rows={}, output=root)
            runner.register_manifest(manifest)
            with self.assertRaises(RuntimeError):
                runner.register_manifest(manifest)
            with self.assertRaises(ValueError):
                runner.render("vbi_0392", "../outside")
            (root / "existing").mkdir()
            (root / "existing/vbi_0392.mp4").touch()
            with self.assertRaises(FileExistsError):
                runner.render("vbi_0392", "existing")

    def test_cache_cleanup_on_interruption(self):
        original, decode = object(), object()
        attention = SimpleNamespace(low_cache=original, decode_base=decode)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            with j11.decoded_low_cache(attention, None):
                self.assertIsNot(attention.low_cache, original)
        self.assertIs(attention.low_cache, original)
        self.assertIs(attention.decode_base, decode)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_c128_decoded_probes_and_tail(self):
        import torch

        codec = j11.load_snapshot("d4_codec")
        generator = torch.Generator().manual_seed(11)
        probes = torch.tensor([1, 127, 128, 179])
        x = torch.randn((2, 180, 128), generator=generator).bfloat16()
        x[:, :, 0] = 0
        state = ("route", torch.zeros(1), x, torch.ones(1), None)
        online = SimpleNamespace(probes=probes, low_cache=lambda: (state, 0),
                                 decode_base=lambda z, rho, c, mean, scale: c)
        with j11.decoded_low_cache(online, codec) as stats:
            histories = [online.low_cache()[0][2] for _ in range(40)]
            self.assertTrue(all(h.probe_history is None for h in histories))
            for h in histories:
                result = online.decode_base(None, None, h, None, None)
            expected = []
            for chunk in x.float().split(128, dim=1):
                maximum = chunk.abs().amax(1, keepdim=True)
                scale = torch.where(maximum == 0, 1., maximum / 127)
                expected.append(((chunk / scale).round().clamp(-127, 127) * scale).bfloat16())
            self.assertTrue(torch.equal(result, torch.cat(expected, dim=1)))
            self.assertFalse(torch.equal(result[:, probes], x[:, probes]))
        self.assertEqual((stats["anchors"], stats["decodes"]), (40, 40))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_u0_compatibility(self):
        from unittest.mock import patch
        import sys

        module = j11.load_snapshot("u0_int8")
        with patch.object(sys, "path", [str(j11.FFN)] + sys.path):
            self.assertTrue(callable(module._anchor_binder()))
            self.assertEqual(j11.digest(j11.FFN / "fourstep_hit.py"), module.HIT_SHA)


if __name__ == "__main__":
    unittest.main()
