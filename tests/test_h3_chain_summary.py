import unittest

from tools.h3_author_compare.chain_summary import summary, start_stats


class ChainSummaryTests(unittest.TestCase):
    def test_share_denominator_and_roles(self):
        base = [dict(audio=.01,video=.01),dict(audio=.001,video=.0001)]
        picked = [dict(audio=.005,video=.009),dict(audio=.001,video=.0004)]
        m = summary(picked,base)
        self.assertEqual((m["within"],m["both"],m["wins"]),(1,1,1))
        self.assertAlmostEqual(m["pooled"]["audio"],1-6/11)
        self.assertAlmostEqual(m["pooled"]["mean"],1-.0154/.0211)
        with self.assertRaises(ValueError):
            summary(picked[:1],base)

    def test_paired_budget(self):
        rows, extra = [], []
        for i,(gain,cost,bad) in enumerate([(1.,28.,False),(3.,11.,True),(4.,43.,False)]):
            common = dict(seed=i,case="A",device="test",layer=24,route_sha="abc")
            rows.append(dict(**common,actual={"mass":{"audio":.002 if bad else .001,"video":.0001}},
                             timing={"vs_base_ms":{"mass":gain}}))
            times = dict(host=80.,late=50.,early=cost)
            extra.append(dict(**common,step=5,steady_ms=times,first_ms=times,
                              paired_ms=dict(host=80.-cost,late=50.-cost),full_match=True))
        x = start_stats(rows,extra[::-1])["early"]
        self.assertEqual(x["steady_ms_net22"]["positive"],2)
        self.assertEqual(x["steady_ms_net22"]["ms"],[-6.,45.,55.])
        self.assertEqual(x["positive_and_within"],1)
        extra[0]["route_sha"]="wrong"
        with self.assertRaises(ValueError):
            start_stats(rows,extra)
