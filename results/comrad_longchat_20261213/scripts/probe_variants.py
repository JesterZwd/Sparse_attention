"""Controlled counterfactuals at the first sparse step. Not a benchmark submission."""
import math,time
from dataclasses import replace
import torch
import torch.nn.functional as F
from gqa_probe.compact_summary import CompactOnline, SUMMARY_BYTES, weights
from gqa_probe.fixed_k_v import ranked_pages, gather_tokens, masked_output
from gqa_probe.page_read_budget import page_history
from gqa_probe.round11_workpoints import M,A,allocation
from gqa_probe.round13_models import NativeDenseAttention
from gqa_probe.summary_decode import screen, plan, value_ledger
from scripts.run_round10 import prefix_layers
from scripts.run_round11 import WorkpointAttention
from prepare_probe import forward, describe

def page_mass(q,k,scale,h):
    # LongChat is MHA: exactly one query head per KV group.
    att=(torch.bmm(q,k[0].float().transpose(1,2))*scale).softmax(-1)
    pm=F.pad(att,(0,h.pages*h.page_size-h.tokens)).view(q.shape[0],h.pages,h.page_size).sum(2)
    return pm,att

def tensor_metrics(t):
    return dict(mean=float(t.mean()),p10=float(t.quantile(.1)),p50=float(t.median()),
                p90=float(t.quantile(.9)),minimum=float(t.min()),maximum=float(t.max()))

class Variation(WorkpointAttention):
    def __init__(self,policy,prefixes,masks,mode):
        super().__init__(policy,prefixes,masks,())
        self.mode=mode
        self.layers=[]
        self.chunk=[]
    def attention(self,module,query,key,value,attention_mask,**kwargs):
        if self.step<0 or query.shape[-2]!=1:
            return self.original(module,query,key,value,attention_mask,**kwargs)
        g,t,d=key.shape[1:]
        assert g==32 and query.shape[1]==g and self.step==0
        layer=module.layer_idx
        q=query.reshape(g,-1,d).float()
        scale=kwargs.get("scaling") or d**-.5
        mode=self.mode
        p=self.workpoint
        h=page_history(t,p.page)
        protected=len(h.protected)
        pm,true_p=page_mass(q,key,scale,h)
        optimal_rank=ranked_pages(pm,h)
        record=CompactOnline(self.prefixes[layer]).append(key[0,:,-1],t)[p.method]
        chan=self.masks[p.method][layer] if p.method in self.masks else None
        score=weights(q,record,p.method,scale,channels=chan)
        order=ranked_pages(score,h)
        base=allocation(p,order,h)
        width=base.ids.shape[1]
        a=base
        if mode in ("oracle","oracle_fullV"):
            a=allocation(p,optimal_rank,h)
        elif mode.startswith("plus"):
            a=plan(order,h,summary_bytes=SUMMARY_BYTES[p.method],budget_percent=None,
                   max_pages=width+int(mode[4:]))
        elif mode=="fullV_safe":
            a=plan(order,h,summary_bytes=SUMMARY_BYTES[p.method],budget_percent=p.budget,
                   max_pages=width,gate="full")
        elif mode in ("allK_gate","allK_fullV"):
            a=plan(order,h,summary_bytes=0,budget_percent=None,
                   max_pages=h.pages,gate="hist64" if mode=="allK_gate" else "full")
        elif mode.startswith("uniform"):
            # Non-oracle control with the same selected page count.
            u=torch.arange(h.pages,device=q.device,dtype=torch.float32)
            n=max(1,width-protected)
            center=(torch.arange(n,device=q.device)+.5)*(h.pages-protected)/n+1
            score=-torch.cdist(u[:,None],center[:,None]).amin(-1).expand_as(score)
            a=allocation(p,ranked_pages(score,h),h)
        if mode in ("fullV","oracle_fullV"):
            a=replace(a,gate="full",cap=None)
        elif mode=="no_fallback":
            a=replace(a,cap=None)
        result=screen(a,q,key,value,scale)
        y=result.output
        candidate_mass=pm.gather(1,a.ids).sum(1)
        protected_mass=pm[:,list(h.protected)].sum(1)
        optimal_mass=pm.gather(1,optimal_rank[:,:a.ids.shape[-1]]).sum(1)
        retained_mass=candidate_mass*(1-result.loss_read_k.flatten())
        if mode=="true_denom":
            y=y*retained_mass[:,None,None]
        use_dense=(mode.startswith("front") and layer<int(mode[5:])) or (
                   mode.startswith("back") and layer>=32-int(mode[4:])) or (
                   mode.startswith("block") and layer//4==int(mode[5:]))
        dense_y=torch.bmm(true_p,value[0].float())
        if use_dense:
            y=dense_y
        diff=(y-dense_y).norm(dim=-1).flatten()/dense_y.norm(dim=-1).flatten().clamp_min(1e-7)
        tcost=result.ledger["total"] if not use_dense else torch.full_like(result.ledger["total"],a.dense_bytes)
        metrics=dict(pinned_mass=protected_mass,K_mass=candidate_mass,final_mass=retained_mass,
                     available_oracle_mass=optimal_mass,missed_K=1-candidate_mass,
                     lost_V_and_fallback=candidate_mass-retained_mass,rel_output_error=diff,
                     fallback=result.fallback.float(),over_cap=(tcost>base.cap).float(),
                     accounted_read_pct=tcost.float()*(100/base.dense_bytes),sink_mass=pm[:,0])
        self.chunk.append({k:v.detach().float() for k,v in metrics.items()})
        self.layers.append(dict(layer=layer,pinned=protected,extra=a.ids.shape[1]-protected,
                          **{k:float(v.mean()) for k,v in metrics.items()}))
        return self.output(query,y)
    def report(self):
        keys=self.chunk[0].keys()
        assert len(self.chunk)==32
        return dict(metrics={k:tensor_metrics(torch.cat([m[k] for m in self.chunk])) for k in keys},layers=self.layers)

def run(suite,model,tok,state,first,masks,prefixes,meta,active):
    t=time.monotonic()
    base=describe(forward(model,state,first,NativeDenseAttention("dense")),tok)
    meta["dense"]=base
    print("native dense",base["second"],base["eos_margin"],flush=True)
    modes=["M","fullV","oracle","plus8","true_denom","A"]
    if suite=="deep":
        modes+=["no_fallback","fullV_safe","oracle_fullV","allK_gate","allK_fullV",
                "front8","front16","back8","back16","uniform"] + ["block"+str(i) for i in range(8)]
    elif suite=="main":
        modes+=["no_fallback","allK_gate","allK_fullV","front16","back16"]
    elif suite=="short":
        modes=["M","fullV","oracle","plus8"]
    elif suite.startswith("list_"):
        modes=suite[5:].split(",")
    elif suite!="core":
        raise ValueError(suite)
    if "A" in modes:
        aprefix=prefix_layers(state,A,masks)
    for b in sorted(active,reverse=True):
        if b==5: continue
        policy=replace(M,budget=b)
        ref=describe(forward(model,state,first,WorkpointAttention(policy,prefixes,masks,())),tok)
        meta[f"ref{b}"]=ref
        for mode in modes:
            if mode=="A":
                var=Variation(replace(A,budget=b),aprefix,masks,mode)
            else:
                var=Variation(policy,prefixes,masks,mode)
            x=describe(forward(model,state,first,var),tok)
            if mode=="M":
                assert x==ref,(x,ref)
            x.update(var.report())
            meta[f"{mode}_{b}"]=x
            m=x["metrics"]
            print(b,mode,"next",x["second"],"eos_gap",x["eos_margin"],"p",round(x["eos_prob"],4),
                  "K", round(m["K_mass"]["mean"],4),"Vloss",round(m["lost_V_and_fallback"]["mean"],4),
                  "over",round(m["over_cap"]["mean"],3),"elapsed",round(time.monotonic()-t,1),flush=True)
