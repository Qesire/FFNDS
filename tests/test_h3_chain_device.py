import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from tools.h3_author_compare.chain_device import risk, write_proxy, scores
    from tools.h3_author_compare.chain_run import PANEL
    from tools.h3_author_compare import chain_menu, terminal_budget


@unittest.skipIf(torch is None, "requires torch")
class ResponseTest(unittest.TestCase):
    def test_jacobian(self):
        g=torch.Generator().manual_seed(53)
        q,k,v=torch.randn(3,2,6,4,generator=g)
        ids=torch.tensor([0,1,1,0,2,2])
        readers=torch.tensor([[0],[2]])
        mask=torch.ones(2,3,3,dtype=torch.bool)
        mask[0,0,2]=False
        def forward(key,value):
            keep=mask[:,ids[0]].index_select(-1,ids)
            prob=((q[:,:1]@key.transpose(1,2))/2).masked_fill(~keep[:,None],-torch.inf).softmax(-1)
            return prob@value
        ak,av=torch.autograd.functional.jacobian(forward,(k,v))
        x=risk(q,k,v,mask,ids,readers,1)
        expected=(ak.square()+av.square()).sum((0,1,2,3,5))/forward(k,v).square().sum()
        torch.testing.assert_close(x[0],expected,rtol=3e-5,atol=1e-6)

    def test_content(self):
        q=torch.zeros(1,1,2)
        k=torch.zeros(1,3,2)
        v=torch.tensor([[[1.,0.],[3.,0.],[2.,0.]]])
        support=torch.ones(1,1,3,dtype=torch.bool)
        drops=torch.eye(3,dtype=torch.bool).view(3,1,1,3)
        err=write_proxy(q,k,v,torch.ones(3),support,drops)
        torch.testing.assert_close(err.flatten(),torch.tensor([.25,.25,0.]))

    def test_candidate_order(self):
        g=torch.Generator().manual_seed(4)
        ids=torch.arange(56).repeat_interleave(2)
        layout=SimpleNamespace(block_source=torch.arange(56)%7,block_id=ids)
        mask=torch.ones(2,56,56,dtype=torch.bool)
        q,k,v=torch.randn(3,2,len(ids),8,generator=g)
        protected=layout.block_source==0
        original=terminal_budget.build(mask,protected,layout,q,k)
        p=chain_menu.prepare(mask,protected,layout,q.device)
        w=SimpleNamespace(dev=q.device,ids=ids,qkv=(q,k,v))
        group=torch.zeros(4,len(ids))
        for j,r in enumerate(original.rows):
            group[j,r]=1
        drops=torch.cat(original.drops,dim=2)
        readers=torch.tensor([[10,11],[12,13]])
        output=scores(w,p,drops,q,k,v,mask,torch.tensor(PANEL),group,readers)
        self.assertEqual(tuple(output.shape),(3,16))
        self.assertTrue(torch.isfinite(output).all())
        for i in (0,6,15):
            m=original.mask_at(PANEL[i])
            x=write_proxy(p._means(q),p._means(k),p._means(v),p.n,mask,(~m).unsqueeze(0))
            torch.testing.assert_close(output[0,i],(x*p.n).sum())
