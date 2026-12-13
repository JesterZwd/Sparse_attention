"""Validate full-generation runs and summarize paired effects, coverage, and step-1 controls."""
import argparse,csv,hashlib,json,math,os
from pathlib import Path
from statistics import mean,median
from collections import defaultdict
import numpy as np
from prepare_probe import OUT,PILOT,ROOT,MODEL,read,save,receipt,sha
from audit_pairs import metric
from run_comrad_longchat import history_size

def boot(values,seed=20261212,nboot=50000):
    # Resample examples as pairs. Descriptive only on a small, inspected pilot.
    a=np.asarray(values,dtype=float)
    if not len(a):return []
    rng=np.random.default_rng(seed)
    m=a[rng.integers(0,len(a),size=(nboot,len(a)))].mean(axis=1)
    return [round(float(v),4) for v in np.quantile(m,[.025,.975])]

def early(x):
    return len(x["token_ids"])==2 and x["token_ids"][1]==2

def compact(rows,method):
    xs=[r["results"][method] for r in rows]
    all_d=[r["results"]["dense"] for r in rows]
    all_c=[r["results"]["M"] for r in rows]
    score=[x["score"] for x in xs]
    base=[c["score"] for c in all_c]
    delta=[x-y for x,y in zip(score,base)]
    dn=[x-y["score"] for x,y in zip(score,all_d)]
    steps=sum(x["ledger"]["steps"] for x in xs)
    count=len(rows)
    dense=sum(x["ledger"]["dense"] for x in xs)
    groups=sum(x["ledger"]["groups"] for x in xs)
    read_bytes=sum(x["ledger"]["read"] for x in xs)
    over=sum(x["ledger"]["over"] for x in xs)
    n_pre=sum(early(x) and not early(d) for x,d in zip(xs,all_d))
    n_fix=sum(not early(x) and early(c) and not early(d) for x,c,d in zip(xs,all_c,all_d))
    n_new=sum(early(x) and not early(c) and not early(d) for x,c,d in zip(xs,all_c,all_d))
    out=dict(n=count,score=round(mean(score),4),vs_M=round(mean(delta),4),vs_Dense=round(mean(dn),4),
        paired_95_bootstrap_vs_M=boot(delta),paired_95_bootstrap_vs_Dense=boot(dn),
        better_tied_worse_vs_M=[sum(d>1e-7 for d in delta),sum(abs(d)<=1e-7 for d in delta),sum(d< -1e-7 for d in delta)],
        immediate_eos=sum(early(x) for x in xs),new_eos_vs_dense=n_pre,
        stopped_by_M_continues_now=n_fix,newly_induced_stops_vs_M=n_new,
        steps=steps,median_steps=median(x["ledger"]["steps"] for x in xs),
        maxed=sum(len(x["token_ids"])==r["maximum"] and x["token_ids"][-1]!=2 for r,x in zip(rows,xs)),
        read_pct=round(100*read_bytes/dense,5),MB_per_step=round(read_bytes/steps/1e6,5),
        MB_per_answer=round(read_bytes/count/1e6,5),over=over,kv_group_steps=groups,
        score_impact_of_fixed_early=round(sum(v for v,c,d in zip(delta,all_c,all_d) if early(c) and not early(d))/count,4),
        score_impact_remaining=round(sum(v for v,c,d in zip(delta,all_c,all_d) if not (early(c) and not early(d)))/count,4))
    if all("same_3090_second" in x for x in xs):
        out.update(matches_archived_first_two=sum(x["same_3090_second"] for x in xs),
                   matches_archived_whole_answer=sum(x["same_3090_sequence"] for x in xs))
    if method=="snap":
        for field in ("prefill_vote_k_bytes","prefill_repack_source_kv_bytes","prefill_repack_write_kv_bytes"):
            out[field+"_mean"]=mean(x["ledger"][field] for x in xs)
    return out

def analyze(rows):
    if not rows:return {}
    keys=set.intersection(*(set(r["results"]) for r in rows))
    scores={m:compact(rows,m) for m in sorted(keys)}
    check={k:sum(r[k] for r in rows) for k in ("first_match","same_eos_as_archive","dense_same_eos_as_archive")}
    flagged=[r for r in rows if r["new_stop_locked"]]
    ignored=[r for r in rows if r["new_stop_archive"] and not r["new_stop_locked"]]
    check.update(archived_new_stops=sum(r["new_stop_archive"] for r in rows),locked_new_stops=len(flagged),
                 repeated_archived_stops=sum(r["new_stop_archive"] for r in flagged),
                 missed_archived_stops=len(ignored))
    controls={}
    if flagged and flagged[0]["probes"]:
        for name in sorted(set.intersection(*(set(r["probes"]) for r in flagged))):
            ps=[r["probes"][name] for r in flagged]
            controls[name]=dict(n=len(ps),stopped=sum(p["eos"] for p in ps),
                         dense_next_match=sum(p["second"]==r["probes"]["dense"]["second"] for p,r in zip(ps,flagged)),
                         median_eos_probability=median(p["eos_prob"] for p in ps),
                         median_eos_margin=median(p["eos_margin"] for p in ps))
            if "mean" in ps[0]:
                controls[name]["mean_metrics"]={k:mean(p["mean"][k] for p in ps) for k in ps[0]["mean"]}
                controls[name]["mean_K_layer_0_to_3"]=[mean(p["first_layers"][i]["K_mass"] for p in ps) for i in range(4)]
    return dict(n=len(rows),agreement=check,methods=scores,locked_controls_on_new_stops=controls)

def verify_route(x,r,task,reference,b,tokenizer,old):
    ids=x["token_ids"]
    assert ids[0]==r["native_first"] and len(ids)<=r["maximum"] and 2 not in ids[:-1]
    assert ids[-1]==2 or len(ids)==r["maximum"]
    if tokenizer is not None:
        pred=tokenizer.decode(ids,skip_special_tokens=True)
        assert x["pred_sha256"]==hashlib.sha256(pred.encode()).hexdigest()
        assert abs(metric(task,pred,reference)-x["score"])<1e-8
    st=x["ledger"]
    steps=len(ids)-1
    costs=[history_size(r["prompt"]+s)[2] for s in range(1,steps+1)]
    assert 0<=x["score"]<=100+1e-6 and st["steps"]==steps and st["groups"]==steps*1024 and st["over"]==0
    assert st["dense"]==1024*sum(costs)
    if b:
        assert st["read"]==sum(st.get(k,0) for k in ("summary_bytes","index_bytes","k_bytes","v_bytes"))
        assert st["read"]<=st["cap"]==1024*sum(v*b//100 for v in costs)
    else:
        assert st["read"]==st["cap"]==st["dense"]
    if old is not None:
        assert x["same_3090_sequence"]==(ids==old["token_ids"])
        assert x["same_3090_second"]==(ids[:2]==old["token_ids"][:2])

def gather(dest,cfg,tokenizer):
    files=[p for p in dest.glob("????????.json") if all(c in "abcdef0123456789" for c in p.stem)]
    by=defaultdict(list)
    seen=set()
    for path in sorted(files):
        r=read(path)
        if not r.get("complete"):continue
        uid=r["id"]
        assert uid not in seen and uid.startswith(path.stem)
        seen.add(uid)
        task=r["task"]
        ref=receipt(task,uid,10)
        assert ref["prompt_tokens"]==r["prompt"]
        verify_route(r["results"]["dense"],r,task,ref,0,tokenizer,ref["results"]["dense_kv4"])
        for b in r["active"]:
            original=receipt(task,uid,b)["results"]
            assert ref["results"]["dense_kv4"]["token_ids"]==original["dense_kv4"]["token_ids"]
            rs={"dense":r["results"]["dense"]}
            for name in cfg["routes"].split(","):
                if name=="snap" and "snapkv_kv4" not in original:continue
                v=r["results"][f"{name}_{b}"]
                verify_route(v,r,task,ref,b,tokenizer,original.get({"snap":"snapkv_kv4","M":"comrad_refresh"}.get(name)))
                rs[name]=v
            pr={k[:-(1+len(str(b)))]:v for k,v in r["probes"].items() if k.endswith("_"+str(b))}
            if pr:
                pr["dense"]=r["probes"]["dense"]
                if r["native_first"]==r["archived_first"]:
                    for m,p in (("M","M"),("dense","dense"),("top_plain","top_plain01"),("top_scale","top_scale01"),("keep_scale","keep_scale01")):
                        if m in rs:assert rs[m]["token_ids"][1]==pr[p]["second"]
            archived=early(original["comrad_refresh"]) and not early(original["dense_kv4"])
            locked=(pr["M"]["eos"] and not pr["dense"]["eos"]) if pr else (early(rs["M"]) and not early(rs["dense"]))
            by[(task,b)].append(dict(id=uid,prompt=r["prompt"],maximum=r["maximum"],results=rs,probes=pr,
                    new_stop_archive=archived,new_stop_locked=locked,first_match=r["native_first"]==r["archived_first"],
                    same_eos_as_archive=early(original["comrad_refresh"])==early(rs["M"]),
                    dense_same_eos_as_archive=early(original["dense_kv4"])==early(rs["dense"])))
    return by

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--final",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    assert args.tag.replace("_","").isalnum()
    dest=OUT/args.tag
    cfg=read(dest/"config.json")
    tok=None
    if args.final:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        for name,digest in cfg["source"].items():
            alternatives=[Path(__file__).parent/name, ROOT/"vendor/comrad/paper_tools"/name]
            assert any(p.is_file() and sha(p)==digest for p in alternatives),name
    groups=gather(dest,cfg,tok)
    if args.final:
        for task in cfg["tasks"].split(","):
            for b in map(int,cfg["budgets"].split(",")):
                expected={p.stem for p in (PILOT/f"kv4_{b}pct"/"receipts"/task).glob("*.json") if read(p)["status"]=="complete"}
                assert expected=={x["id"] for x in groups[(task,b)]},(task,b,"missing or extra")
    output={}
    for (task,b),rows in sorted(groups.items()):
        key=f"{task}_{b}"
        if not rows:continue
        current=analyze(rows)
        output[key]=current
        print(key,len(rows),current["agreement"])
        print("name,score,net-new-eos,delta-vs-M,read-pct")
        for k,v in current["methods"].items():
            print(k,v["score"],v["new_eos_vs_dense"],v["vs_M"],v["read_pct"])
        print("n EOS among locked new stops", {k:v["stopped"] for k,v in current["locked_controls_on_new_stops"].items()})
        if any(r["id"].startswith("92da01e7") for r in rows):
            output[key+"_omit_discovery_case"]=analyze([r for r in rows if not r["id"].startswith("92da01e7")])
        if b==10 and (task,7) in groups:
            common={r["id"] for r in groups[task,7]}
            output[key+"_on_7"]=analyze([r for r in rows if r["id"] in common])
    if args.final:
        save(dest/"verified_summary.json",output)
        with (dest/"verified_methods.csv").open("w",newline="",encoding="utf8") as f:
            writer=csv.writer(f)
            writer.writerow(["group","method","n","score","delta_vs_M","delta_vs_M_lo","delta_vs_M_hi","new_eos_vs_dense","read_pct","MB_per_step","MB_per_answer","steps","over"])
            for key,result in output.items():
                for name,row in result.get("methods",{}).items():
                    writer.writerow([key,name,row["n"],row["score"],row["vs_M"],*row["paired_95_bootstrap_vs_M"],
                                   *[row[k] for k in ("new_eos_vs_dense","read_pct","MB_per_step","MB_per_answer","steps","over")]])
        print("Verified every requested feasible input, tokenizer score, output length, archive match flags, and byte ledger.")
if __name__=="__main__":
    main()
