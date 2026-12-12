"""Check deployment and receipt handling without GPU or private assets."""
from contextlib import contextmanager, nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1] / "tools" / "ffnds_fourstep"


def load_module(name):
    spec = spec_from_file_location(name, ROOT / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backend = load_module("fourstep_backend")


class DefaultFourStepTests(unittest.TestCase):
    def test_default_and_explicit_ports(self):
        for args in ((), ("wide8192",)):
            with self.subTest(args=args):
                inner = Mock(counters={"variant": "fast512", "anchors": 80, "hits": 80})
                factory, hit = Mock(return_value=inner), Mock()
                with patch.dict(sys.modules, exact_port=SimpleNamespace(make_port=factory),
                                fourstep_hit=SimpleNamespace(make_hit=hit)):
                    port = backend.make_port({}, *args)
                factory.assert_called_once_with({}, "fast512")
                hit.assert_called_once_with(8192, reuse_base=True)
                self.assertIs(inner.hit_prepared, hit.return_value)
                self.assertEqual(port.counters["variant"], "wide8192")
                self.assertEqual(port.counters["tile_rows"], 8192)
                self.assertIs(port.bind("owner", "sha"), inner.bind.return_value)
                inner.bind.assert_called_once_with("owner", "sha")

    def test_private_layout_is_not_a_selectable_variant(self):
        self.assertEqual(backend.PRIMARY_VARIANTS, ("wide8192",))
        with self.assertRaises(ValueError):
            backend.make_port({}, "fast512")

    def test_anchor_stats_reset_after_failed_trajectory(self):
        inner = Mock(counters={"hits": 80, "anchors": 80})
        inner.trajectory.side_effect = nullcontext
        port = backend._FourStepPort(inner)

        @contextmanager
        def bind_anchor(target, stats):
            self.assertIs(target, inner)
            self.assertEqual(stats, {})
            yield target

        with patch.dict(sys.modules, fourstep_anchor=SimpleNamespace(bind_anchor=bind_anchor)):
            with self.assertRaisesRegex(RuntimeError, "interrupted"), port.trajectory():
                port.anchor_stats["fallback"] = 1
                raise RuntimeError("interrupted")
            with port.trajectory() as active:
                self.assertIs(active, port)
                port.anchor_stats["applied"] = 80
            self.assertEqual(port.counters["anchor_direct"], 80)
            self.assertEqual(port.counters["anchor_fallback"], 0)

    def test_render_reuses_port_and_only_matching_receipts(self):
        class Reference:
            def __init__(self):
                self.base = {}
                self.state = {"setup": []}

            def render(self, source, group, method, reuse):
                return group, method, reuse

        reference = SimpleNamespace(Experiment=Reference, load=lambda p: json.loads(p.read_bytes()),
                                    save=None, equal_trace=None, digest=None)
        with patch.dict(sys.modules, fourstep_backend=backend, generate_reference=reference, torch=Mock()):
            generate = load_module("generate")
        port = SimpleNamespace(variant="wide8192")
        with TemporaryDirectory() as temp, patch.object(generate, "make_port", return_value=port) as factory:
            exp = generate.Experiment()
            exp.output = Path(temp)
            self.assertEqual(exp.run(), ("wide8192", port, False))
            folder = exp.output / "group"
            folder.mkdir()
            for variant in (None, "wide8192", "unknown"):
                receipt = {} if variant is None else {"counters": {"variant": variant}}
                (folder / "sample.json").write_text(json.dumps(receipt), encoding="utf-8")
                self.assertEqual(exp.render("sample", "group", reuse=True),
                                 ("group", port, variant == "wide8192"))
                self.assertEqual(exp.render("sample", "group", None, reuse=True),
                                 ("group", None, variant is None))
            factory.assert_called_once_with(exp.base, "wide8192")
            self.assertEqual(exp.state["setup"][0]["mode"], "wide8192")


if __name__ == "__main__":
    unittest.main()
