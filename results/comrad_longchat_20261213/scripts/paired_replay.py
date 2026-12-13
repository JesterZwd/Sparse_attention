"""Frozen Qasper diagnostic panel. Greedy matched full generations and first-step probes."""
import os,sys,time,json,hashlib,argparse
from pathlib import Path
from dataclasses import replace
import torch
import run_quest_full as quest
import run_twilight_kv4 as tw
import run_snapkv_kv4 as snap
from prepare_probe import (OUT, ROOT, PILOT, read, save, sha, load_inputs, receipt, forward, describe,
                           prefill_generic, prefix_layers, M)
from gqa_probe.round11_workpoints import A
from gqa_probe.round13_models import NativeDenseAttention
from gqa_probe.ruler_inference import generate_from_prefill
from scripts.run_round11 import WorkpointAttention
from layer_diagnosis import FirstLayers
from run_comrad_longchat import history_size
from probe_variants import Variation
from audit_pairs import metric

class TailCapture(NativeDenseAttention):
    """Same native SDPA, retain the last 32 prefill queries for the auxiliary SnapKV baseline."""
    def __init__(self):
        super().__init__("dense")
        self.tails={}
    def attention(self,module,query,key,value,attention_mask,**kwargs):
        curr=query[:,:,-snap.WINDOW:,:]
        i=module.layer_idx
        if curr.shape[-2]<snap.WINDOW and i in self.tails:
            curr=torch.cat((self.tails[i],curr),dim=-2)[:,:,-snap.WINDOW:,:]
        self.tails[i]=curr.clone()
        return self.original(module,query,key,value,attention_mask,**kwargs)

def snap_from_tail(model,state,tails,maximum,budget):
    """Use repository SnapKV selection, accounting and decode; skip timing events on CPU."""
    att=snap.SnapAttention(state.input_tokens,maximum-1,budget)
    assert set(tails)==set(range(32))
    for i,k in enumerate(state.cache.key_cache):
        q=tails[i]
        assert q.shape==(1,32,snap.WINDOW,128)
        protect=torch.tensor(att.protected,device=k.device)
        ids=snap.select(q,k,att.keep,protect,model.model.layers[i].self_attn.scaling)
        assert ids.shape==(32,att.keep) and (ids.diff()>0).all()
        assert (ids>=0).all() and (ids<state.input_tokens).all()
        att.indices[i]=ids
        att._add("prefill_vote_k_bytes",32*snap.kv_bytes(state.input_tokens)//2)
        att._add("prefill_repack_source_kv_bytes",snap.source_bytes(ids,state.input_tokens))
        att._add("prefill_repack_write_kv_bytes",32*snap.kv_bytes(att.keep))
    return att

def stat_ledger(g,n,budget):
    st=g.attention_stats
    steps=len(g.token_ids)-1
    dense=1024*sum(history_size(n+i)[2] for i in range(1,steps+1))
    cap=1024*sum(history_size(n+i)[2]*budget//100 for i in range(1,steps+1)) if budget else dense
    if not budget:
        return dict(read=dense,dense=dense,cap=cap,steps=steps,groups=steps*1024,over=0)
    assert st["kv_group_calls"]==steps*1024
    assert st.get("over_budget_group_steps",0)==0
    assert st["read"]==sum(st.get(x,0) for x in ("summary_bytes","index_bytes","k_bytes","v_bytes"))
    assert st["cap_bytes"]==cap and st["dense_comparator_bytes"]==dense
    assert st["read"]<=cap
    led=dict(read=st["read"],dense=dense,cap=cap,steps=steps,groups=st["kv_group_calls"],over=0)
    for field in ("k_bytes","v_bytes","summary_bytes","index_bytes","fallback_group_steps","k_pages",
                  "pre_cap_over_budget_group_steps","prefill_vote_k_bytes","prefill_repack_source_kv_bytes",
                  "prefill_repack_write_kv_bytes","summary_prefill_bytes","summary_append_bytes"):
        if field in st:led[field]=st[field]
    return led

def probe(model,tok,state,first,att,with_details=False):
    logit=forward(model,state,first,att)
    x=describe(logit,tok)
    if isinstance(att,Variation):
        details=att.report()
        x["mean"]={k:v["mean"] for k,v in details["metrics"].items()}
        x["first_layers"]=details["layers"][:4]
    if isinstance(att,FirstLayers):
        if att.mode in ("dense","denom"):
            x["first_layers"]=[dict(layer=d["layer"],mean_mass=sum(d["mass"])/len(d["mass"])) for d in att.details]
        else:
            x["first_layers"]=att.details
            st=att.stats()
            assert st["kv_group_calls"]==1024 and not st["over_budget_group_steps"]
            x["read_pct"]=100*st["read"]/st["dense_comparator_bytes"]
    return x

def create_attn(name,b,model,state,tails,maximum,masks,prefix,aprefix,qprefix):
    p=replace(M,budget=b)
    if name=="dense":
        return NativeDenseAttention("dense")
    if name=="M":
        return WorkpointAttention(p,prefix,masks,())
    if name=="A":
        return WorkpointAttention(replace(A,budget=b),aprefix,masks,())
    if name=="quest":
        qp=quest.Workpoint(quest.METHOD,"q4",budget=b,v_reserve=1.0)
        return WorkpointAttention(qp,qprefix,{},(),allocate=quest.allocation)
    if name=="twilight":
        return tw.TwilightAttention(state,replace(tw.POLICY,budget=b))
    if name=="snap":
        return snap_from_tail(model,state,tails,maximum,b)
    if name in ("top_plain","top_scale","keep_scale"):
        return FirstLayers(p,prefix,masks,name,(0,1))
    raise ValueError(name)

def get_cfg(args):
    src=[Path(p) for p in ("prepare_probe.py","layer_diagnosis.py","probe_variants.py","paired_replay.py","audit_pairs.py")]
    files=[Path(__file__).parent/f for f in src]+[Path(m.__file__) for m in (tw,quest,snap)]
    return dict(version=1,device=args.device,model="LongChat-7B-v1.5-32K",dtype="bfloat16",kv_bits=4,
                split="3090-pilot",tasks=args.tasks,budgets=args.budgets,routes=args.routes,controls=args.controls,
                source={f.name:sha(f) for f in files},pilot_config=sha(PILOT/"kv4_10pct/config.json"),
                frozen_mask=sha(PILOT/"kv4_10pct/masks.json"),top_p=tw.TOP_P,torch=torch.__version__,
                observation=snap.WINDOW,pool=snap.POOL,changed_layers=[0,1],
                scale="optional K logit += log(number of unprotected history pages / number of sampled non-protected pages)",
                cache_policy="use sealed prefixes only for diagnostics that omit SnapKV" if args.cached else "fresh native prefill",
                note="Diagnosis only. No minimum answer length, EOS ban, teacher forcing in scored routes, or retuning per task.")
 
@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tag",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--ids",nargs="*",default=[])
    parser.add_argument("--tasks",default="qasper")
    parser.add_argument("--budgets",default="10,7")
    parser.add_argument("--routes",default="M,top_plain,top_scale,keep_scale,quest,twilight,A,snap")
    parser.add_argument("--cached",action="store_true")
    parser.add_argument("--controls",choices=("full","none","short"),default="full")
    args=parser.parse_args()
    os.umask(0o077)
    assert args.tag.replace("_","").isalnum()
    routes=args.routes.split(",")
    budgets=[int(b) for b in args.budgets.split(",")]
    assert "M" in routes and all(b in (10,7,5) for b in budgets)
    assert not(args.cached and "snap" in routes)
    dest=OUT/args.tag
    dest.mkdir(exist_ok=True,parents=True)
    cfg=get_cfg(args)
    if (dest/"config.json").exists():
        assert read(dest/"config.json")==cfg, "configuration or code drift"
    else:
        save(dest/"config.json",cfg)
    start=time.monotonic()
    model,tok,masks,items=load_inputs(args.device,tasks=args.tasks.split(","))
    print("verified frozen inputs",round(time.monotonic()-start,1),"s",flush=True)
    ids_order=sorted(items,key=lambda uid:len(items[uid][2]))
    if args.ids:
        ids_order=[]
        for short in args.ids:
            exact=[k for k in items if k.startswith(short)]
            assert len(exact)==1,short
            ids_order.extend(exact)
        assert len(set(ids_order))==len(ids_order)
    for uid in ids_order:
        task,row,ids,maximum=items[uid]
        archived={b:receipt(task,uid,b) for b in set(budgets+[10])}
        active={b:archived[b]["results"] for b in budgets if "results" in archived[b]}
        if not active:
            print(uid[:8],"infeasible for all requested budgets",flush=True)
            continue
        for b in active:
            assert archived[b]["prompt_tokens"]==len(ids) and row["answers"]==archived[b]["answers"]
        first=archived[10]["results"]["dense_kv4"]["token_ids"][0]
        sha_ids=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        rfile=dest/f"{uid[:8]}.json"
        if rfile.exists():
            data=read(rfile)
            assert data["id"]==uid and data["input_sha256"]==sha_ids
            if data.get("complete"):continue
        else:
            data=dict(id=uid,task=task,prompt=len(ids),maximum=maximum,archived_first=first,input_sha256=sha_ids,
                      active=list(active),complete=False,results={},probes={})
        now=time.monotonic()
        print("begin",uid[:8],task,len(ids),list(active),"s",round(now-start),flush=True)
        tail=TailCapture()
        if args.cached:
            cache=OUT/("prefix_"+sha_ids[:16]+"_"+args.device+".pt")
            assert cache.is_file(),cache
            state=torch.load(cache,map_location=args.device,weights_only=False)
        else:
            with tail:
                state=prefill_generic(model,ids,max_new_tokens=maximum)
        assert state.input_tokens==len(ids)
        data.update(native_first=int(state.last_logits.argmax()),prefill_time=state.elapsed_seconds)
        print("ready",uid[:8],"prefill_s",round(state.elapsed_seconds),"first",first,data["native_first"],flush=True)
        prefix=prefix_layers(state,M,masks)
        aprefix=prefix_layers(state,A,masks) if "A" in routes else None
        qprefix=prefix_layers(state,tw.POLICY,{}) if "quest" in routes else None
        make=lambda name,b:create_attn(name,b,model,state,tail.tails,maximum,masks,prefix,aprefix,qprefix)
        def scored(name,b):
            tag=f"{name}_{b}" if b else "dense"
            if tag in data["results"]:return
            if name=="snap" and "snapkv_kv4" not in active[b]:return
            att=make(name,b)
            gen=generate_from_prefill(model,state,maximum,{2},att)
            assert gen.token_ids[0]==data["native_first"]
            if len(gen.token_ids)<maximum:assert gen.token_ids[-1]==2
            pred=tok.decode(gen.token_ids,skip_special_tokens=True)
            x=dict(token_ids=gen.token_ids,score=metric(task,pred,row),
                   pred_sha256=hashlib.sha256(pred.encode()).hexdigest(),ledger=stat_ledger(gen,len(ids),b))
            oldkey={"dense":"dense_kv4","M":"comrad_refresh","snap":"snapkv_kv4"}.get(name)
            if oldkey is not None:
                old=archived[b or 10]["results"][oldkey]
                x["same_3090_sequence"]=(old["token_ids"]==gen.token_ids)
                x["same_3090_second"]=(old["token_ids"][:2]==gen.token_ids[:2])
            data["results"][tag]=x
            print(uid[:8],tag,"steps",x["ledger"]["steps"],"score",round(x["score"],3),
                  "s",round(time.monotonic()-now),flush=True)
            save(rfile,data)
        if args.controls!="none" and "dense" not in data["probes"]:
            data["probes"]["dense"]=probe(model,tok,state,first,make("dense",0))
        for b in active:
            if args.controls!="none" and f"M_{b}" not in data["probes"]:
                p=replace(M,budget=b)
                modes=["M","fullV","oracle","plus8"]
                lmodes=[("dense",(0,1)),("denom",(0,1)),("top_plain",(0,1)),("top_scale",(0,1)),("keep_scale",(0,1))]
                if args.controls=="full":
                    modes+=["no_fallback","allK_gate","true_denom","oracle_fullV"]
                    lmodes+=[("dense",(0,)),("dense",(1,))]
                temp={}
                for mode in modes:
                    temp[f"{mode}_{b}"]=probe(model,tok,state,first,Variation(p,prefix,masks,mode))
                for mode,layers in lmodes:
                    temp[f"{mode}{''.join(str(i) for i in layers)}_{b}"]=probe(
                        model,tok,state,first,FirstLayers(p,prefix,masks,mode,layers))
                data["probes"].update(temp)
                save(rfile,data)
                print(uid[:8],b,"EOS controls",",".join(k for k,v in temp.items() if v["eos"]),flush=True)
            for name in routes:
                scored(name,b)
            if args.controls!="none" and data["native_first"]==first:
                for name in ("M","top_plain","top_scale","keep_scale"):
                    if name not in routes:continue
                    probe_name=name if name=="M" else name+"01"
                    out=data["results"][f"{name}_{b}"]["token_ids"]
                    assert out[1]==data["probes"][f"{probe_name}_{b}"]["second"]
        scored("dense",0)
        if args.controls!="none" and data["native_first"]==first:
            assert data["results"]["dense"]["token_ids"][1]==data["probes"]["dense"]["second"]
        data["complete"]=True
        save(rfile,data)
        print("DONE",uid[:8],"s",round(time.monotonic()-now),flush=True)
        del data,prefix,aprefix,qprefix,tail,state
    print("Panel execution finished",round(time.monotonic()-start),"s",flush=True)

if __name__=="__main__":
    main()
