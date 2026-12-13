"""Ascertain whether the first-step failure extends to other tasks. No quality claims from selected failures."""
import os,sys,json,time,select,argparse,ctypes
from pathlib import Path
from dataclasses import replace
import torch
from prepare_probe import (OUT,ROOT,PILOT,read,save,sha,receipt,load_inputs,forward,describe,
                           prefill_generic,prefix_layers,M)
from paired_replay import (A,tw,Variation,FirstLayers,TailCapture,create_attn,probe)
from gqa_probe.ruler_inference import generate_from_prefill

def symptom(ids,first):
    if len(ids)==2 and ids[1]==2:return "eos"
    if len(ids)>=2 and ids[1]==first:return "echo"
    return "other"

def anomaly(v,reference):
    ids=v["token_ids"]
    den=reference["token_ids"]
    if len(ids)==2 and ids[-1]==2 and len(den)>2:return "eos"
    if len(ids)>2 and len(set(ids))==1 and len(set(den))>1:return "echo"
    return None

def panel():
    targets={}
    for t in ("gov_report","hotpotqa"):
        for b in (7,10):
            for f in (PILOT/f"kv4_{b}pct"/"receipts"/t).glob("*.json"):
                orig=read(f)
                if orig.get("status")!="complete":continue
                m=orig["results"]
                sig=anomaly(m["comrad_refresh"],m["dense_kv4"])
                if sig:
                    targets.setdefault(orig["id"],(t,orig["prompt_tokens"],{}))[2][b]=sig
    return targets

def summary(dest,final=False):
    rows={}
    targets=panel()
    for uid,(task,n,cho) in targets.items():
        file=dest/f"{uid[:8]}.json"
        if not file.exists():
            if final:raise RuntimeError(uid)
            continue
        item=read(file)
        assert item["id"]==uid and item["prompt"]==n
        for b,signature in cho.items():
            trial=item["trials"][str(b)]
            assert trial["expected"]==signature
            row=dict(id=uid,task=task,budget=b,expected=signature,first_match=item["first"]==item["native"],
                     dense_old=item["archived_dense"],first=item["first"],dense=item["dense"]["second"])
            row["matches_full_prefix"]=trial["M"]["prefix"]==receipt(task,uid,b)["results"]["comrad_refresh"]["token_ids"][:6]
            row["probes"]=trial
            row["reproduced"]=symptom([item["first"],trial["M"]["second"]],item["first"])==signature and item["dense"]["second"] not in (item["first"],2)
            rows.setdefault(f"{task}_{b}_{signature}",[]).append(row)
    results={}
    for group,rr in sorted(rows.items()):
        repeated=[r for r in rr if r["reproduced"]]
        group_results=dict(n=len(rr),native_first_match=sum(r["first_match"] for r in rr),
                           first_six_match=sum(r["matches_full_prefix"] for r in rr),
                           dense_second_match=sum(r["dense_old"]==r["dense"] for r in rr),reproduced=len(repeated),arms={})
        for method in sorted({k for r in repeated for k in r["probes"] if k!="expected"}):
            eligible=[r for r in repeated if method in r["probes"]]
            ps=[r["probes"][method] for r in eligible]
            group_results["arms"][method]=dict(n=len(ps),eos=sum(p["second"]==2 for p in ps),
                  echo=sum(p["second"]==r["first"] for r,p in zip(eligible,ps)),
                  same_next_as_dense=sum(r["dense"]==p["second"] for r,p in zip(eligible,ps)),
                  short_failed=sum(len(p["prefix"])==2 or len(set(p["prefix"]))==1 for p in ps if "prefix" in p),
                  short_tested=sum("prefix" in p for p in ps))
        results[group]=group_results
        print(group, "n",len(rr),"repro",len(repeated),"as dense", " ".join(
            f"{k}={v['same_next_as_dense']}" for k,v in group_results["arms"].items() if k in ("M","oracle","fullV","dense01","top_plain","top_scale","keep_scale")))
    if final:
        assert sum(r["n"] for r in results.values())==sum(len(q[2]) for q in targets.values())
        save(dest/"verified_cross.json",results)
    return results

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tag",default="cross_cpu")
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("--after-prefix",action="store_true")
    p.add_argument("--summary",action="store_true")
    p.add_argument("--final",action="store_true")
    p.add_argument("--list",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    os.umask(0o077)
    assert args.tag.replace("_","").isalnum()
    dest=OUT/args.tag
    targets=panel()
    if args.list:
        print(len(targets),"prompts",sum(len(ts) for t,n,ts in targets.values()),"affected prompt/budget pairs",
              sum(n for t,n,ts in targets.values()),"prompt tokens")
        return
    if args.summary or args.final:
        summary(dest,args.final)
        return
    if args.after_prefix and not (OUT/"first_cpu.exit").exists():
        lib=ctypes.CDLL(None,use_errno=True)
        fd=lib.inotify_init1(os.O_CLOEXEC)
        if fd<0:raise OSError(ctypes.get_errno(),"inotify_init1")
        try:
            if lib.inotify_add_watch(fd,os.fsencode(OUT),0x08|0x80)<0:
                raise OSError(ctypes.get_errno(),"inotify_add_watch")
            print("Waiting for prefix result file",flush=True)
            while not (OUT/"first_cpu.exit").exists():
                if not select.select([fd],[],[],3600)[0]:raise TimeoutError("prefix run has not completed")
                os.read(fd,65536)
        finally:
            os.close(fd)
    start=time.monotonic()
    dest.mkdir(parents=True,exist_ok=True)
    cfg=dict(frozen_targets={uid:dict(task=t,prompt=n,budgets={str(k):v for k,v in ts.items()})
                             for uid,(t,n,ts) in targets.items()},torch=torch.__version__,device=args.device,
             changed_layers=[0,1],prefix_length=6,locked_first=True,top_p=tw.TOP_P,
             source={k:sha(Path(__file__).parent/k) for k in ("cross_replay.py","paired_replay.py","probe_variants.py","layer_diagnosis.py","prepare_probe.py")})
    if (dest/"config.json").is_file():
        assert read(dest/"config.json")==cfg
    else:save(dest/"config.json",cfg)
    model,tok,masks,items=load_inputs(args.device,tasks=("gov_report","hotpotqa"))
    torch.set_num_threads(args.threads)
    print("targets",len(targets),flush=True)
    order=sorted(targets,key=lambda u:("echo" not in targets[u][2].values(),targets[u][1]))
    for uid in order:
        path=dest/f"{uid[:8]}.json"
        if path.exists():continue
        task,row,ids,maximum=items[uid]
        task0,n,selected=targets[uid]
        assert task==task0 and n==len(ids)
        arch={b:receipt(task,uid,b)["results"] for b in selected}
        first=arch[next(iter(arch))]["dense_kv4"]["token_ids"][0]
        assert all(v["token_ids"][0]==first for group in arch.values() for v in group.values())
        print("begin",task,uid[:8],len(ids),selected,"s",round(time.monotonic()-start),flush=True)
        tail=TailCapture()
        with tail:
            state=prefill_generic(model,ids,max_new_tokens=maximum)
        prefix=prefix_layers(state,M,masks)
        aprefix=prefix_layers(state,A,masks)
        qprefix=prefix_layers(state,tw.POLICY,{})
        make=lambda name,b:create_attn(name,b,model,state,tail.tails,maximum,masks,prefix,aprefix,qprefix)
        def locked(att):
            old=state.last_logits
            locked=old.clone().fill_(-torch.inf)
            locked[0,first]=0
            arm=replace(state,last_logits=locked)
            g=generate_from_prefill(model,arm,6,{2},att)
            assert g.token_ids[0]==first
            return g.token_ids
        dense=probe(model,tok,state,first,make("dense",0))
        data=dict(id=uid,task=task,prompt=n,first=first,native=int(state.last_logits.argmax()),dense=dense,
                  archived_dense=arch[next(iter(arch))]["dense_kv4"]["token_ids"][1],trials={})
        for b,sign in selected.items():
            policy=replace(M,budget=b)
            trials={"expected":sign}
            for name in ("M","top_plain","top_scale","keep_scale","quest","twilight","A","snap"):
                if name=="snap" and "snapkv_kv4" not in arch[b]:continue
                x=probe(model,tok,state,first,make(name,b))
                if name in ("M","top_scale","top_plain","keep_scale"):
                    x["prefix"]=locked(make(name,b))
                    assert x["prefix"][1]==x["second"]
                trials[name]=x
            for mode in ("oracle","fullV","no_fallback","plus8"):
                trials[mode]=probe(model,tok,state,first,Variation(policy,prefix,masks,mode))
            for mode in ("dense","denom"):
                trials[mode+"01"]=probe(model,tok,state,first,FirstLayers(policy,prefix,masks,mode,(0,1)))
            print("result",uid[:8],b,sign,"D M scaled",dense["second"],trials["M"]["second"],trials["top_scale"]["second"],flush=True)
            data["trials"][str(b)]=trials
        save(path,data)
        del state,prefix,aprefix,qprefix,tail
    summary(dest,True)
    print("completed",round(time.monotonic()-start),flush=True)
if __name__=="__main__":
    main()
