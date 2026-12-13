"""Check stratum coverage, reference logits, and physical limits independently."""
from types import SimpleNamespace as NS
from dataclasses import replace
from math import log
import torch
from gqa_probe.compact_summary import CompactPrefix
from gqa_probe.round11_workpoints import M,allocation
from gqa_probe.page_read_budget import page_history
from gqa_probe.fixed_k_v import ranked_pages
from gqa_probe.summary_decode import plan
from layer_diagnosis import FirstLayers,spread_pages
from run_comrad_longchat import history_size,vector_burst,burst

@torch.inference_mode()
def main():
    torch.manual_seed(395)
    torch.set_num_threads(1)
    cases=[(3063,10),(3539,10),(3711,10),(4848,7),(5612,7),(6114,10),(8064,7),(10204,5)]
    for n,b in cases:
        p=replace(M,budget=b)
        h=page_history(n,32)
        pins=len(h.protected)
        order=ranked_pages(torch.rand((32,h.pages)),h)
        base=allocation(p,order,h)
        a=plan(order,h,summary_bytes=112,budget_percent=b,max_pages=base.ids.shape[1],gate="full")
        slots=a.ids.shape[1]-pins
        u,w=spread_pages(order,h,slots)
        if slots:
            assert w.sum()==h.pages-pins and w.max()-w.min()<=1
            assert u[0,pins:pins+slots].tolist()==[1+(i*(h.pages-pins)//slots)+int(w[i])//2 for i in range(slots)]
        q=torch.randn(1,32,1,128)
        k=torch.randn((1,32,n,128),dtype=torch.bfloat16)
        v=torch.randn_like(k)
        channels=torch.arange(96).expand(32,96)
        masks={M.method:{0:channels}}
        prefix={0:CompactPrefix.build(k[:,:,:-1],32,(M.method,),{M.method:channels})}
        scale=128**-.5
        for mode in ("strata","strata_plain","top_scale","top_plain"):
            att=FirstLayers(p,prefix,masks,mode,(0,))
            att.step=0
            y=att.attention(NS(layer_idx=0),q,k,v,None)[0]
            stats=att.stats()
            assert stats["over_budget_group_steps"]==0
            pages,mandatory,dense=history_size(n)
            assert stats["read"]==32*(mandatory+burst(pages*112)+2*vector_burst(32)*slots)
            assert stats["read"]<=32*(dense*b//100)
            if mode.startswith("strata"):
                ids=[i for j in u[0,:pins+slots].tolist() for i in range(32*j,min(32*(j+1),n))]
                correction=torch.zeros(len(ids))
                if mode=="strata" and slots:
                    correction[-32*slots:]=w.float().log().repeat_interleave(32)
                ref=(((q[0]@k[0,:,ids].float().transpose(-1,-2))*scale+correction).softmax(-1)@v[0,:,ids].float())
                torch.testing.assert_close(y,ref.view(1,1,32,128),rtol=2e-5,atol=1e-6)
        print("stratified",n,b,slots,"passed",flush=True)
if __name__=="__main__":
    main()
