"""Small synthetic and repository reference tests without loading the language model."""
from types import SimpleNamespace
from dataclasses import replace
import torch
from gqa_probe.compact_summary import CompactPrefix
from gqa_probe.round11_workpoints import M
from gqa_probe.page_read_budget import page_history
from scripts.run_round11 import WorkpointAttention
import run_comrad_gate_probe as gp
import run_quest_full as quest
import run_twilight_kv4 as tw
from probe_variants import Variation,page_mass
from audit_pairs import plan0

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    quest.check_allocation()
    tw.check()
    gp.check()
    torch.manual_seed(11)
    for n,b in [(3063,10),(4848,7),(5612,7),(6114,10),(8064,7)]:
        policy=replace(M,budget=b)
        shape=(1,32,n,128)
        q=torch.randn(1,32,1,128)
        k=torch.randn(*shape,dtype=torch.bfloat16)
        v=torch.randn_like(k)
        chan=torch.stack([torch.randperm(128)[:96].sort().values for _ in range(32)])
        masks={M.method:{0:chan}}
        prefixes={0:CompactPrefix.build(k[:,:,:-1],32,(M.method,),{M.method:chan})}
        src=SimpleNamespace(layer_idx=0)
        ref=WorkpointAttention(policy,prefixes,masks,())
        ref.step=0
        gold=ref.attention(src,q,k,v,None)[0]
        h=page_history(n,32)
        scale=128**-.5
        pm,att=page_mass(q[0],k,scale,h)
        torch.testing.assert_close(pm.sum(-1),torch.ones(32))
        dense_y=(att@v[0].float()).view(1,1,32,128)
        m=plan0(n,b)
        for mode in ["M","oracle","oracle_fullV","fullV","fullV_safe","no_fallback","plus8","true_denom",
                     "allK_gate","allK_fullV","front16","back8","block0","uniform"]:
            var=Variation(policy,prefixes,masks,mode)
            var.step=0
            got=var.attention(src,q,k,v,None)[0]
            assert torch.isfinite(got).all()
            stats=var.layers[0]
            if mode=="M":
                torch.testing.assert_close(got,gold,rtol=0,atol=0)
                assert stats["extra"]==m["extra_K"]
                assert stats["K_mass"]+1e-6>=stats["final_mass"]>=stats["pinned_mass"]-1e-6
                assert stats["over_cap"]==0
            elif mode in ["front16","allK_fullV","block0"]:
                torch.testing.assert_close(got,dense_y,rtol=2e-5,atol=5e-6)
            elif mode in ["oracle","oracle_fullV"]:
                assert abs(stats["K_mass"]-stats["available_oracle_mass"])<2e-6
            elif mode=="fullV_safe":
                assert stats["over_cap"]==0
            elif mode=="fullV":
                assert abs(stats["lost_V_and_fallback"])<2e-6
        print("passed prompt+1",n,b,flush=True)
if __name__=="__main__":
    main()
