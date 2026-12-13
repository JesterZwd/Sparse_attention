"""Independent synthetic two-step tests for the matched routes, including CPU SnapKV."""
from types import SimpleNamespace as NS
import torch
from prepare_probe import prefix_layers,M
from paired_replay import (A,tw,create_attn,stat_ledger,WorkpointAttention,FirstLayers)
from gqa_probe.page_read_budget import page_history
from gqa_probe.fixed_k_v import ranked_pages,candidate_qk,gather_tokens,masked_output
from gqa_probe.round11_workpoints import allocation
from gqa_probe.summary_decode import plan,screen
from gqa_probe.compact_summary import weights,CompactOnline
from dataclasses import replace
from math import log

@torch.inference_mode()
def main():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    for n,b in [(3062,10),(4847,7),(5611,10)]:
        k=torch.randn(1,32,n+2,128,dtype=torch.bfloat16)
        v=torch.randn_like(k)
        q=torch.randn(1,32,1,128)
        scale=128**-.5
        tailq=torch.randn(1,32,32,128,dtype=torch.bfloat16)
        tail={i:tailq for i in range(32)}
        model=NS(model=NS(layers=[NS(self_attn=NS(scaling=scale))]*32))
        ch=torch.arange(96).expand(32,96)
        masks={M.method:{i:ch for i in range(32)}}
        state=NS(input_tokens=n,cache=NS(key_cache=[k[:,:,:n]]*32))
        prefix=prefix_layers(state,M,masks)
        aprefix=prefix_layers(state,A,masks)
        qprefix=prefix_layers(state,tw.POLICY,{})
        for name in ["M","top_plain","top_scale","keep_scale","quest","twilight","A","snap"]:
            att=create_attn(name,b,model,state,tail,128,masks,prefix,aprefix,qprefix)
            for step in (0,1):
                att.step=step
                t=n+step+1
                for i in range(32):
                    y=att.attention(NS(layer_idx=i),q,k[:,:,:t],v[:,:,:t],None)[0]
                    assert torch.isfinite(y).all()
                    if i!=0 or step!=0 or name not in ("top_plain","top_scale","keep_scale"):continue
                    policy=replace(M,budget=b)
                    h=page_history(t,32)
                    rec=CompactOnline(prefix[i]).append(k[0,:,t-1],t)[M.method]
                    score=weights(q[0],rec,M.method,scale,channels=ch)
                    rank=ranked_pages(score,h)
                    alloc=allocation(policy,rank,h)
                    if name=="keep_scale":
                        res=screen(alloc,q[0],k[:,:,:t],v[:,:,:t],scale)
                        mask=res.final_mask
                        lens=res.prefix
                    else:
                        alloc=plan(rank,h,summary_bytes=112,budget_percent=b,max_pages=alloc.ids.shape[1],gate="full")
                        mask=alloc.full_mask()[:,None]
                        lens=alloc.count
                    p=len(h.protected)
                    selected=alloc.ids[...,None]*32+torch.arange(32)
                    safe=selected.clamp_max(t-1)
                    ki=gather_tokens(k,safe)
                    vi=gather_tokens(v,safe)
                    scores=(q[0]@ki.transpose(1,2))*scale
                    ww=scores.masked_fill(~mask.flatten(2),-torch.inf).softmax(-1)
                    if name!="top_plain":
                        ww[:,:,p*32:]*=((h.pages-p)/(lens-p).clamp_min(1).float())[:,None,None]
                    ref=(ww/ww.sum(-1,keepdim=True))@vi
                    torch.testing.assert_close(y,ref.view(1,1,32,128),rtol=2e-5,atol=2e-6)
            led=stat_ledger(NS(token_ids=[450,65,2],attention_stats=att.stats()),n,b)
            assert led["steps"]==2 and led["groups"]==2048
        print("Two steps across all eight sparse routes passed",n,b,flush=True)

if __name__=="__main__":
    main()
