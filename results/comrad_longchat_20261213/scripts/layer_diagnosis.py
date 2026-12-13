"""Isolate layer effects. Probe-only dense controls are excluded from budgeted results."""
from dataclasses import replace
from math import log
import time
import torch
from gqa_probe.compact_summary import CompactOnline, SUMMARY_BYTES, weights
from gqa_probe.fixed_k_v import ranked_pages, gather_tokens, masked_output, candidate_qk
from gqa_probe.page_read_budget import page_history
from gqa_probe.round11_workpoints import M,allocation
from gqa_probe.round13_models import NativeDenseAttention
from gqa_probe.summary_decode import screen, plan, value_ledger
from scripts.run_round11 import WorkpointAttention
from prepare_probe import forward, describe
from probe_variants import page_mass

def spread_pages(rank,h,slots,offset=.5):
    """Divide optional pages into contiguous strata, selecting the middle page per stratum."""
    assert 0<=offset<1
    n=len(h.protected)
    if slots<1:
        return rank,rank.new_empty((0,))
    # Local coverage is contiguous at the end, the first page contains the sink.
    assert tuple(h.protected)==(0,*range(h.protected[1],h.pages))
    population=h.pages-n
    cut=torch.arange(slots+1,device=rank.device)*population//slots
    lengths=cut[1:]-cut[:-1]
    pick=1+cut[:-1]+(lengths.float()*offset).long()
    weight=torch.zeros(h.pages,device=rank.device,dtype=torch.float32)
    weight[pick]=1
    return ranked_pages(weight.expand_as(rank),h),lengths

class FirstLayers(WorkpointAttention):
    """Change only specified layers. Other layers, step loop and cache stay native."""
    def __init__(self,policy,prefixes,masks,mode,layers,heads=None,only_first=False):
        super().__init__(policy,prefixes,masks,())
        self.mode=mode
        self.layers=set(layers)
        self.heads=heads
        self.only_first=only_first
        self.details=[]
    def attention(self,module,query,key,value,attention_mask,**kwargs):
        layer=module.layer_idx
        if self.step<0 or query.shape[-2]!=1 or layer not in self.layers or (self.only_first and self.step!=0):
            return super().attention(module,query,key,value,attention_mask,**kwargs)
        g,t,d=key.shape[1:]
        assert query.shape[1]==g
        q=query.reshape(g,1,d).float()
        scale=kwargs.get("scaling") or d**-.5
        mode=self.mode
        p=self.workpoint
        h=page_history(t,p.page)
        n=len(h.protected)
        if layer not in self.online:
            self.online[layer]=CompactOnline(self.prefixes[layer])
        rec=self.online[layer].append(key[0,:,-1],t)[p.method]
        ch=self.masks[p.method][layer]
        scores=weights(q,rec,p.method,scale,channels=ch)
        order=ranked_pages(scores,h)
        base=allocation(p,order,h)
        if mode in {"dense","denom","dense_heads","sparse_heads","mass_mean"}:
            # These controls use the entire KV at the replaced layer for diagnosis.
            assert self.step==0
            out=screen(base,q,key,value,scale)
            pm,true_p=page_mass(q,key,scale,h)
            true_y=torch.bmm(true_p,value[0].float())
            y=out.output
            m=pm.gather(1,base.ids).sum(1)*(1-out.loss_read_k.flatten())
            err=(y-true_y).norm(dim=-1).flatten()
            info=dict(layer=layer,mass=m.tolist(),error=err.tolist(),dense_norm=true_y.norm(dim=-1).flatten().tolist(),
                      sparse_norm=y.norm(dim=-1).flatten().tolist())
            self.details.append(info)
            if mode=="dense":
                y=true_y
            elif mode=="denom":
                y=y*m[:,None,None]
            elif mode=="mass_mean":
                y=y*m[:,None,None]+value[0].float().mean(1,keepdim=True)*(1-m[:,None,None])
            elif mode=="dense_heads":
                y[list(self.heads)]=true_y[list(self.heads)]
            elif mode=="sparse_heads":
                true_y[list(self.heads)]=y[list(self.heads)]
                y=true_y
            return self.output(query,y)
        if mode=="keep_scale":
            # Diagnostic only: keep the exact masks, including any fallback.
            # The original gate's mass guarantee is for unshifted scores.
            out=screen(base,q,key,value,scale)
            active=(out.prefix-n).clamp_min(1)
            delta=((h.pages-n)/active.float()).log()
            logits=out.logits.clone()
            logits[:,:,n:,:]+=delta[:,None,None,None]
            y=masked_output(logits,gather_tokens(value,out.positions),out.final_mask)
            for field,x in out.ledger.items():
                self._add("read" if field=="total" else field,x)
            for name,x in dict(decode_layer_calls=1,kv_group_calls=g,query_head_calls=g,
                      cap_bytes=g*base.cap,dense_comparator_bytes=g*base.dense_bytes,k_pages=base.count,
                      prefix_pages=out.prefix,over_budget_group_steps=out.ledger["over_bytes"]>0,
                      fallback_group_steps=out.fallback,qk_mac=out.ledger["k_records"]*d,
                      pv_mac=out.final_mask.sum()*d,scanned_pages=g*h.pages,
                      summary_append_bytes=g*SUMMARY_BYTES[p.method]).items():
                self._add(name,x)
            if self.step==0:
                self._add("summary_prefill_bytes",g*((t-1)//p.page)*SUMMARY_BYTES[p.method])
                self.details.append(dict(layer=layer,pinned=n,optional=base.ids.shape[1]-n))
            return self.output(query,y)
        # Budgeted tests. Reserve full V for finitely sampled pages. The summary
        # scan is charged even when the uniform sampling rule ignores its ranking.
        a=plan(order,h,summary_bytes=SUMMARY_BYTES[p.method],budget_percent=p.budget,
               max_pages=base.ids.shape[1],gate="full")
        optional=a.ids.shape[1]-n
        shift=None
        if optional and mode in {"strata","strata_plain","spread_low","spread_high"}:
            ofs={"spread_low":.25,"spread_high":.75}.get(mode,.5)
            neworder,lengths=spread_pages(order,h,optional,ofs)
            a=plan(neworder,h,summary_bytes=SUMMARY_BYTES[p.method],budget_percent=p.budget,
                   max_pages=base.ids.shape[1],gate="full")
            if mode!="strata_plain":
                shift=lengths.float().log()
        elif optional and mode=="top_scale":
            shift=q.new_full((optional,),log((h.pages-n)/optional))
        elif mode not in {"strata","strata_plain","spread_low","spread_high","top_scale","top_plain"}:
            raise ValueError(mode)
        logits,pos,valid,pins=candidate_qk(q,key,a.ids,h,scale,a.active)
        if shift is not None:
            logits[:,:,n:,:]+=shift[None,None,:,None]
        y=masked_output(logits,gather_tokens(value,pos),valid[:,None])
        ledger=value_ledger(a,valid)
        assert not ledger["over_bytes"].any() and torch.equal(a.full_mask(),valid)
        assert torch.equal(pins,a.protected)
        for field,x in ledger.items():
            self._add("read" if field=="total" else field,x)
        for name,x in dict(decode_layer_calls=1,kv_group_calls=g,query_head_calls=g,
                           cap_bytes=g*a.cap,dense_comparator_bytes=g*a.dense_bytes,k_pages=a.count,
                           prefix_pages=a.count,over_budget_group_steps=ledger["over_bytes"]>0,
                           qk_mac=ledger["k_records"]*d,pv_mac=ledger["v_records"]*d,
                           scanned_pages=g*h.pages,summary_append_bytes=g*SUMMARY_BYTES[p.method]).items():
            self._add(name,x)
        if self.step==0:
            self._add("summary_prefill_bytes",g*((t-1)//p.page)*SUMMARY_BYTES[p.method])
            self.details.append(dict(layer=layer,optional=optional,pinned=n,byte_cap=a.cap,
                                     actual_bytes=int(ledger["total"][0]),dense_bytes=a.dense_bytes))
        return self.output(query,y)

def run(suite,model,tok,state,first,masks,prefixes,meta,active):
    t=time.monotonic()
    meta["dense"]=describe(forward(model,state,first,NativeDenseAttention("dense")),tok)
    for b in sorted(active,reverse=True):
        if b==5:continue
        policy=replace(M,budget=b)
        ref=describe(forward(model,state,first,WorkpointAttention(policy,prefixes,masks,())),tok)
        meta[f"ref{b}"]=ref
        print(b,"ref",ref["second"],ref["eos_margin"],"dense",meta["dense"]["second"],flush=True)
        cases=[("dense",(x,),None) for x in range(4)]
        cases+=[("dense",(0,1),None)]
        cases+=[(k,L,None) for k in ("denom","mass_mean","top_plain","strata_plain","top_scale","strata") for L in ((0,),(1,),(0,1))]
        cases+=[("keep_scale",(0,1),None)]
        if suite=="layer_small":
            cases=[("dense",(0,),None),("dense",(1,),None),("denom",(0,1),None),("strata",(0,1),None),("top_scale",(0,1),None)]
        if suite.startswith("heads_"):
            idx=int(suite[6:])
            cases=[("dense_heads",(idx,),[h]) for h in range(32)]+[("sparse_heads",(idx,),[h]) for h in range(32)]
        for mode,layers,heads in cases:
            name=mode+"".join(str(i) for i in layers)+("_h"+str(heads[0]) if heads else "")
            att=FirstLayers(policy,prefixes,masks,mode,layers,heads=heads)
            desc=describe(forward(model,state,first,att),tok)
            desc["details"]=att.details
            if mode not in {"dense","denom","dense_heads","sparse_heads","mass_mean"}:
                st=att.stats()
                assert st["kv_group_calls"]==1024 and not st["over_budget_group_steps"]
                assert st["read"]==sum(st.get(k,0) for k in ("summary_bytes","index_bytes","k_bytes","v_bytes"))
                desc["read_pct"]=100*st["read"]/st["dense_comparator_bytes"]
            meta[f"{name}_{b}"]=desc
            print(b,name,desc["second"],desc["eos_margin"],round(desc["eos_prob"],5),round(desc.get("read_pct",0),3),
                  round(time.monotonic()-t,1),flush=True)
