import unittest

try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from tools.h3_author_compare.chain_run import path_stats, select, splice, pair_delta


@unittest.skipIf(torch is None, "requires torch")
class TransferTests(unittest.TestCase):
    def test_cut(self):
        z = torch.arange(42).reshape(1, 7, 6).float()
        u = z.sin()
        idx = torch.tensor([2, 5, 3])
        ret, rest = splice(z, u, idx)
        torch.testing.assert_close(ret[:,idx], u[:,idx])
        torch.testing.assert_close(rest[:,idx], z[:,idx])
        torch.testing.assert_close(ret.double()+rest, z.double()+u)
        ways = path_stats(u-z, ret-z, rest-z)
        self.assertEqual(ways["interaction"], 0)
        self.assertEqual(ways["cross_cos"], 0)
        self.assertAlmostEqual(ways["left_ratio"]**2 + ways["right_ratio"]**2, 1)

    def test_chain(self):
        def arm(write,actor,a,v):
            r = dict(audio=a,video=v)
            return dict(write=write,actor=actor, joint=r,add=r,block=r,bound=r,key_only=r,value_only=r)
        ref = arm(10,10,100,5)
        rows = [ref,arm(10,1,1,8),arm(8,11,20,2),arm(4,9,80,4)]+[ref]*12
        x = select(rows)
        self.assertEqual(x["chain"],3)
        self.assertEqual(x["joint"],1)
        self.assertEqual(x["write"],3)
        self.assertEqual(select([ref]*16)["chain"],0)
        with self.assertRaises(ValueError):
            select([ref]*12)

    def test_nonadditive(self):
        x = torch.tensor([2.,0,0])
        y = torch.tensor([0,1.,0])
        result=path_stats(x+y+torch.tensor([0,0,2.]), x, y)
        self.assertAlmostEqual(result["interaction"],2/3)
        self.assertEqual(result["cross_cos"],0)
        self.assertAlmostEqual(result["left_cos"],2/3)
        self.assertEqual(pair_delta([1.,2.,7.],[0.,3.,1.]),1.)
