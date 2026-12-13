"""Recompute official LongBench metrics and decompose the paired gap on the frozen pilot."""
import csv, hashlib, json, os, sys
from pathlib import Path
from dataclasses import replace
from statistics import mean
from collections import Counter, defaultdict
import torch
from run_comrad_longchat import history_size, vector_burst, burst
from gqa_probe.round11_workpoints import M, allocation
from gqa_probe.page_read_budget import page_history
from gqa_probe.fixed_k_v import ranked_pages
from prepare_probe import ROOT, PILOT, OUT, read, save
sys.path.insert(0,str(ROOT/"vendor/twilight/benchmark/LongBench"))
from eval import scorer, dataset2metric

TASKS=("qasper","hotpotqa","gov_report")
METHODS=("dense_kv4","comrad_refresh","comrad_reuse2","comrad_reuse4","snapkv_kv4")
DT="ds_twilight_bf16"
SK="snapkv4096_bf16_fixed"
D,C,R2,R4,S=METHODS
def external(task,dirname):
    data=[read(f) for f in (dirname/"receipts"/task).glob("*.json")]
    assert len(data)==len({r["id"] for r in data})==16
    return {r["id"]:r for r in data}

def metric(task,pred,r):
    return 100*max(dataset2metric[task](pred,gt,all_classes=r["all_classes"]) for gt in r["answers"])

def exact_score(group,k):
    return round(mean(a["score"][k] for a in group),2) if group else None

def plan0(n,pct):
    h=page_history(n,32)
    rank=ranked_pages(torch.zeros(1,h.pages),h)
    plan=allocation(replace(M,budget=pct),rank,h)
    pages,pinned,dense=history_size(n)
    protect=len(h.protected)
    assert plan.cap==dense*pct//100 and pages==h.pages and plan.summary_bytes==burst(pages*112)
    return dict(pages=pages,pinned=protect,total_K=int(plan.count.item()),extra_K=int(plan.count.item())-protect,
                safe_extra=int(plan.safe_count.item())-protect,cap=plan.cap,mandatory_KV=pinned,summary=plan.summary_bytes,
                spare=plan.cap-pinned-plan.summary_bytes)

def describe(group):
    if not group:return {"n":0}
    n=len(group)
    new=[r for r in group if r["new_eos"]]
    other=[r for r in group if not r["new_eos"]]
    snap=[r for r in group if S in r["score"]]
    loss=sum(r["score"][D]-r["score"][C] for r in group)
    extra=sum(r["score"][D]-r["score"][C] for r in new)
    x=dict(n=n,score={k:exact_score(group,k) for k in (D,C,R2,R4,DT,SK)},
           scored_gap_D_minus_C=round(loss/n,4),
           steps={k:sum(r["steps"][k] for r in group) for k in (D,C,R2,R4)},
           first_eos={k:sum(r["eos"][k] for r in group) for k in (D,C,R2,R4)},
           new_eos=len(new),contribution_points=round(extra/n,4),remainder_points=round((loss-extra)/n,4),
           share_of_loss=round(extra/loss,5) if loss>0 else None,
           without_new_eos={k:exact_score(other,k) for k in (D,C)},count_without_new=len(other),
           reuse_agrees_on_step1=sum(r["second"][C]==r["second"][R2]==r["second"][R4] for r in group),
           snap_common=dict(n=len(snap),score={k:exact_score(snap,k) for k in (D,C,S,R2,R4)},
             new_eos=sum(r["eos"][S] and not r["eos"][D] for r in snap),
             new_eos_comrad=sum(r["new_eos"] for r in snap),
             overlap=sum(r["new_eos"] and r["eos"][S] for r in snap)),
           mean_read_ratio=round(sum(r["read"] for r in group)/sum(r["dense_for_C"] for r in group),6),
           over_budget=sum(r["over"] for r in group),fallback_groups=sum(r["fallback"] for r in group))
    for label,rows in (("all",group),("new",new)):
        if rows:
            x[label+"_stats"]=dict(mean_loss_given_K=sum(r["lost_all_sum"] for r in rows)/sum(r["heads"] for r in rows),
                                   max_loss_given_K=max(r["lost_all_max"] for r in rows),
                                   fallback_groups=sum(r["fallback"] for r in rows),
                                   mean_optional_K=mean(r["plan"]["extra_K"] for r in rows))
    return x

def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    data={}
    ext={}
    for t in TASKS:
        ext[t]={DT:external(t,PILOT/"ds_twilight"),SK:external(t,ROOT/"results_3090/positions_fixed/pilot/snapkv_4096")}
    summary={}
    ref={}
    mismatch=[]
    for b in (10,7,5):
        base=PILOT/f"kv4_{b}pct"
        original=read(base/"summary.json")
        for task in TASKS:
            files=sorted((base/"receipts"/task).glob("*.json"))
            assert len(files)==16
            rows=[]
            ids_seen=set()
            for path in files:
                item=read(path)
                uid=item["id"]
                assert uid==path.stem and item["task"]==task and uid not in ids_seen and uid in ext[task][DT] and uid in ext[task][SK]
                ids_seen.add(uid)
                if item["status"]=="infeasible":continue
                assert item["status"]=="complete"
                n=item["prompt_tokens"]
                res=item["results"]
                assert set(res).issuperset({D,C,R2,R4})
                assert len(set(v["token_ids"][0] for v in res.values()))==1
                scores={}
                for k,v in res.items():
                    assert len(v["token_ids"])==v["steps"]+1
                    scores[k]=metric(task,v["prediction"],item)
                    assert round(scores[k],2)==v["score"],(task,uid,k,scores[k],v["score"])
                for k,preds in ext[task].items():
                    x=preds[uid]
                    assert x["answers"]==item["answers"]
                    scores[k]=metric(task,x["pred"],item)
                if uid in ref and ref[uid]!=res[D]["token_ids"]:
                    mismatch.append([uid,b])
                ref[uid]=res[D]["token_ids"]
                st=res[C]["stats"]
                plan=plan0(n+1,b)
                assert st["over_budget_group_steps"]==0 and st["kv_group_calls"]==res[C]["steps"]*1024
                assert res[C]["read_bytes"]==st["read"]==sum(st[x] for x in ("k_bytes","v_bytes","summary_bytes","index_bytes"))
                if res[C]["steps"]==1:
                    assert st["k_pages"]==plan["total_K"]*1024
                    assert st["summary_bytes"]==plan["summary"]*1024
                eos={k:len(v["token_ids"])==2 and v["token_ids"][-1]==2 for k,v in res.items()}
                rows.append(dict(id=uid,task=task,budget=b,prompt=n,first=res[D]["token_ids"][0],plan=plan,
                   steps={k:v["steps"] for k,v in res.items()},second={k:v["token_ids"][1] for k,v in res.items()},
                   score=scores,eos=eos,new_eos=eos[C] and not eos[D],over=st["over_budget_group_steps"],
                   heads=st["query_head_calls"],lost_all_sum=st["lost_all_sum"],lost_all_max=st["lost_all_max"],
                   fallback=st["fallback_group_steps"],read=st["read"],dense_for_C=st["dense_comparator_bytes"]))
            rows.sort(key=lambda r:r["prompt"])
            key=f"{task}_{b}"
            data[key]=rows
            s=describe(rows)
            summary[key]=s
            for k in (D,C,R2,R4):
                assert original["comrad_paired"][task]["methods"][k]["score"]==s["score"][k]
            for k in (D,C,R2,R4,S):
                if s["snap_common"]["n"]:
                    assert original["snapkv_and_comrad_paired"][task]["methods"][k]["score"]==s["snap_common"]["score"][k]
            print(key,s["n"],"scores",*[s["score"][k] for k in (D,C)],"new_EOS",s["new_eos"],
                 "contribution",s["contribution_points"],"remainder",s["remainder_points"],"reuse_match",s["reuse_agrees_on_step1"],
                  "snap_common",s["snap_common"]["n"],s["snap_common"]["score"][S],"new",s["snap_common"]["new_eos"],"overlap",s["snap_common"]["overlap"])
    for task in TASKS:
        for low,high in ((7,10),(5,10)):
            group=data[f"{task}_{low}"]
            highrows={r["id"]:r for r in data[f"{task}_{high}"]}
            paired=[highrows[r["id"]] for r in group]
            s=describe(paired)
            summary[f"{task}_{high}_on_{low}"]=s
            print(task,f"{high}% on {low}% IDs",s["n"],"scores",s["score"][D],s["score"][C],"new",s["new_eos"])
    for b in (10,7):
        for r in data[f"qasper_{b}"]:
            st=r["plan"]
            print(b,r["id"][:8],r["prompt"],st["pinned"],st["extra_K"],st["safe_extra"],
                  *[r["steps"].get(k,"-") for k in (D,C,S)],round(r["score"][D]-r["score"][C],2),int(r["new_eos"]))
    print("dense_cross_budget_mismatches",len(mismatch))
    assert not mismatch
    save(OUT/"paired_detail.json",data)
    save(OUT/"paired_audit.json",summary)
    with (OUT/"pilot_diagnosis.csv").open("w",newline="",encoding="utf8") as stream:
        w=csv.writer(stream)
        w.writerow(["task","budget_pct","id","prompt","K_pinned","K_optional","safe_optional","new_immediate_eos",
                    *[k+"_score" for k in (*METHODS,DT,SK)],*[k+"_steps" for k in METHODS],
                    "fallback_groups","max_V_drop_given_K","read_pct"])
        for group in data.values():
            for r in group:
                w.writerow([r["task"],r["budget"],r["id"],r["prompt"],r["plan"]["pinned"],r["plan"]["extra_K"],
                            r["plan"]["safe_extra"],int(r["new_eos"]),
                            *[round(r["score"][k],4) if k in r["score"] else "" for k in (*METHODS,DT,SK)],
                            *[r["steps"].get(k,"") for k in METHODS],r["fallback"],r["lost_all_max"],
                            round(100*r["read"]/r["dense_for_C"],4)])
if __name__=="__main__":
    main()
