import unittest
from itertools import product

from tools.h3_author_compare.chain_delay_summary import (
    build, flips, frontier, gains, label, match, opportunity, scores,
)
from tools.h3_author_compare.chain_summary import POLICIES
from tools.h3_author_compare.chain_envelope import shared_choices


def pair(x, y=None):
    return {"audio": x, "video": x if y is None else y}


def panel():
    old, probes = [], []
    for case, seed, layer in product(("image_audio", "dancer_audio"), range(2), (24, 36)):
        key = dict(case=case, seed=seed, layer=layer, step=5, route_sha="test",
                   source_sha="example", device="fake")
        arms = {label(i): pair(16 - i) for i in range(16)}
        arms.update({"base": pair(0), **{str(i): pair(1) for i in range(9)}})
        costs = {k: dict(tiles=n, pairs=n) for k, n in
                 zip(("base", "light", "mass", "heavy", "joint", "chain"), (8, 7, 6, 5, 6, 6))}
        old.append(dict(**key, actual=arms, candidates=[dict(block=pair(i + 1)) for i in range(16)],
                        actions=16, fp32_max=0, den_min=1, reader_count=24, costs=costs,
                        choices=dict.fromkeys(POLICIES, 0), timing={"vs_base_ms": {"mass": 1}}))
        probes.append(dict(**key, baseline_ms=1, targets=pair(2), rows=[
            dict(first=pair(i + 1), free=pair(i + 1), cut=pair(32 - 2 * i), cost=dict(costs["mass"]),
                 carry=pair(32), cross=pair(3 * i - 63), free_changed=1, cut_ms=1, free_ms=2)
            for i in range(16)]))
    return old, probes


class DelayTests(unittest.TestCase):
    def test_shared_weight_is_not_independent_and_includes_tie(self):
        # At t=1/2 the first group selects the middle line only by index tie-break.
        panels = [([2, 1, 3], [2, 3, 1]), ([0, 3], [1, 0])]
        self.assertEqual(shared_choices(panels), {(1, 0), (0, 0), (2, 0), (2, 1)})
        with self.assertRaises(ValueError):
            shared_choices([])

    def test_strict_joint_opportunity(self):
        v = [[pair(4), pair(4, 1), pair(3, 3), pair(1, 5)]]
        self.assertEqual(frontier([(0, 2), (1, 1), (2, 2), (1, 1)]), {0, 1, 3})
        self.assertEqual(opportunity(v, [0], [{1, 3}])["actions"], 0)
        self.assertEqual(opportunity(v, [0], [range(4)])["fraction"], .25)
        self.assertEqual(gains(v, [3], [0])["both"], 0)

    def test_inversions_have_direction(self):
        s = [dict(first=[1, 3, 2], cut=[3, 1, 2])]
        r = flips([[pair(3), pair(2), pair(1)]], s, "cut")
        self.assertEqual((r["corrected"], r["broken"], r["both_better"]), (2, 1, 2))

    def test_held_labels_do_not_select(self):
        old, obs = panel()
        self.assertEqual(scores(obs[0]["rows"])[0]["cut"], list(range(33, 17, -1)))
        out = build(old, obs[::-1])
        self.assertEqual(out["vs_first"]["cut"]["both"], 8)
        self.assertEqual(out["vs_first"]["free"]["changed"], 0)
        self.assertEqual(out["by_arm"]["cut"]["extra_panel_with_baseline_ms"], [17] * 3)
        self.assertEqual(out["separate_role_ceiling"]["first"]["actions"], 0)
        # All sixteen lines tie at t=1/3, so all fifteen improvements count.
        self.assertEqual(out["by_arm"]["cut"]["linear_ceiling"]["actions"], 120)
        for item in old:
            item["actual"]["a15"] = pair(17)
        self.assertEqual(build(old, obs)["vs_first"]["cut"]["both_worse"], 8)

    def test_mismatch_rejected(self):
        old, obs = panel()
        with self.assertRaises(ValueError):
            match(old, obs[:-1] + obs[:1])
        for path, bad in ((["source_sha"], "wrong"), (["rows", 0, "first", "video"], .3),
                          (["rows", 5, "cross", "audio"], 4), (["rows", 1, "cost", "pairs"], 0)):
            old, obs = panel()
            p = obs[0]
            for part in path[:-1]:
                p = p[part]
            p[path[-1]] = bad
            with self.assertRaises(ValueError):
                match(old, obs)
