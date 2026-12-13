"""Audit the public LongChat pilot archive with Python 3.10+ and no dependencies."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import argparse
import csv
import hashlib
import io
import json
import math

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check(test, context):
    if not test:
        raise ValueError(str(context))


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest_check():
    names = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, path = line.split("  ", 1)
        check(path not in names and (ROOT / path).resolve().is_relative_to(ROOT), path)
        check(sha(ROOT / path) == expected, "Digest mismatch " + path)
        names.add(path)
    content = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"}
    check(names == content, names ^ content)


def group(rows, *keys):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    return buckets


def unique(rows, key):
    mapping = {r[key]: r for r in rows}
    check(len(mapping) == len(rows), ("duplicate", key))
    return mapping


def close(a, b, tol=.000051):
    check(math.isclose(a, b, abs_tol=tol), (a, b))


def verify_ledger(r, p):
    steps = int(r["steps"])
    check(int(r["groups"]) == steps * 1024, "KV group count")
    check(0 < steps < int(p["max_new"]), "output reservation")
    check(steps + 1 - int(r["eos"]) == int(r["content_tokens"]), "output length")
    check(int(r["immediate_eos"]) == int(steps == 1 and r["eos"] == "1"), "EOS")
    check(0 <= float(r["score"]) <= 100.000001, "score")
    check(int(r["over"]) == 0, "reported overrun")
    # Recompute the dense ledger and the sum of individual caps. The two
    # metadata planes are aligned independently at every page boundary.
    def kv(n):
        return 2 * (64*n + 32*((n+3)//4 + (n+7)//8))
    seq = [kv(int(p["prompt"])+i) for i in range(1,steps+1)]
    check(int(r["dense"]) == 1024 * sum(seq), "dense comparator")
    if r["method"] in ("dense", "dense_kv4"):
        check(r["read"] == r["dense"], "dense bytes")
        return
    b = int(r["budget"])
    cap = 1024 * sum(x*b//100 for x in seq)
    check(int(r["read"]) <= int(r["cap"]) == cap, "cap")
    check(int(r["read"]) == sum(int(r[k] or 0) for k in
          ("summary_bytes", "index_bytes", "k_bytes", "v_bytes")), "byte ledger")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-summary", action="store_true", help="regenerate the derived table before packaging")
    args = parser.parse_args()
    if not args.write_summary:
        digest_check()
    cfg = load("protocol")
    for files in (cfg["cpu"]["source"], cfg["cross_source"]):
        for name, digest in files.items():
            if not name.startswith("run_"):
                check(sha(ROOT / "scripts" / name) == digest, name)
    panel = unique(read("panel"), "id")
    check(Counter(x["task"] for x in panel.values()) ==
          {"gov_report":16, "hotpotqa":16, "qasper":16}, "panel")
    fit = {k for v in cfg["fit"].values() for k in v["ids"]}
    check(len(fit)==4 and not fit.intersection(panel), "fit/test overlap")
    pre = group(read("feasibility"), "budget")
    gpu = load("paired_audit")
    cpu = load("verified_summary")
    out = []
    def summarize(device, task, budget, methods, ref, cohort):
        for k, records in sorted(methods.items()):
            dense = {x["id"]:x for x in methods[ref]}
            check(set(dense) == set(unique(records,"id")), (device,task,k))
            n = len(records)
            s = mean(float(x["score"]) for x in records)
            used = sum(int(x["read"]) for x in records)
            dense_b = sum(int(x["dense"]) for x in records)
            steps = sum(int(x["steps"]) for x in records)
            early = sum(x["immediate_eos"]=="1" and dense[x["id"]]["immediate_eos"]=="0" for x in records)
            loops = sum(int(x["single_token_loop"]) for x in records)
            pct = 100*used/dense_b
            out.append([device,task,budget,cohort,k,n,f"{s:.6f}",early,loops,steps,
                        used,steps*1024,f"{pct:.6f}",f"{used/steps/1e6:.6f}",f"{used/n/1e6:.6f}"])
            if device=="cpu":
                audit = cpu[cohort]["methods"][k]
                check((audit["n"],audit["new_eos_vs_dense"],audit["steps"])==(n,early,steps), k)
                close(audit["score"],s)
                close(audit["read_pct"],pct)
                close(audit["vs_M"],s-mean(float(x["score"]) for x in methods["M"]))
            else:
                audit = gpu[f"{task}_{budget}"]
                if cohort=="paired_snap":
                    audit=audit["snap_common"]
                check(audit["n"]==n and round(s,2)==audit["score"][k],(task,budget,k,s))
                if k=="comrad_refresh" and cohort=="all":
                    check(audit["new_eos"]==early, (task,budget))
                    gap = sum(float(dense[x["id"]]["score"])-float(x["score"]) for x in records
                              if x["immediate_eos"]=="1" and dense[x["id"]]["immediate_eos"]=="0") / n
                    close(gap,audit["contribution_points"])
    gpu_count=0
    expected_cpu={}
    for b,eligible,both in [(5,11,7),(7,38,28),(10,46,40)]:
        masks = unique(pre[(str(b),)],"id")
        check(set(masks)==set(panel), "preflight coverage")
        ids = {u for u,r in masks.items() if r["eligible"]=="1"}
        shared = {u for u,r in masks.items() if r["snap_available"]=="1"}
        check(len(ids)==eligible and len(shared)==both and shared<=ids, "feasibility")
        for u,r in masks.items():
            check(r["prompt"]==panel[u]["prompt"] and r["task"]==panel[u]["task"], u)
            if u not in ids:
                check(int(r["required_bytes"])>int(r["cap_bytes"]), "failure budget")
            else:
                check(int(r["first_total_K"])-int(r["first_pinned"])==int(r["first_extra_K"]), u)
        if b>5:
            expected_cpu[str(b)] = {u for u in ids if panel[u]["task"]=="qasper"}
        rows = read(f"gpu_kv4_{b}pct")
        gpu_count+=len(rows)
        check({x["id"] for x in rows}==ids, "GPU IDs")
        for (uid,),rr in group(rows,"id").items():
            check(set(unique(rr,"method"))=={"dense_kv4","comrad_refresh","comrad_reuse2","comrad_reuse4"} |
                  ({"snapkv_kv4"} if uid in shared else set()), uid)
            for r in rr:
                check(int(r["budget"])==b and r["task"]==panel[uid]["task"],uid)
                verify_ledger(r,panel[uid])
        for (task,),rr in sorted(group(rows,"task").items()):
            for cohort,sub in (("all",[x for x in rr if x["method"]!="snapkv_kv4"]),
                               ("paired_snap",[x for x in rr if x["id"] in shared])):
                if not sub:continue
                summarize("gpu",task,b,{k[0]:v for k,v in group(sub,"method").items()},"dense_kv4",cohort)
    bf = read("bf16_reference")
    check(len(bf)==96,"BF16 rows")
    for (method,),rr in group(bf,"method").items():
        check(set(unique(rr,"id"))==set(panel),method)
        for (task,),xx in group(rr,"task").items():
            x=next(r for r in read("smoke_and_pilot_checks") if r["split"]=="pilot"
                   and r["method"]==method and r["task"]==task)
            close(mean(float(r["score"]) for r in xx),float(x["score"]),.005001)
    keys=set(cfg["cpu"]["routes"].split(","))|{"dense"}
    cr=read("cpu_generations")
    check(len(cr)==225,"CPU rows")
    check(set(unique(read("cpu_input_hashes"),"id"))==expected_cpu["10"],"CPU receipts")
    for (b,),rr in sorted(group(cr,"budget").items()):
        check({r["id"] for r in rr}==expected_cpu[b],b)
        for r in rr:verify_ledger(r,panel[r["id"]])
        subsets={"qasper_"+b:rr}
        if b=="10":
            subsets["qasper_10_on_7"]=[r for r in rr if r["id"] in expected_cpu["7"]]
            subsets["qasper_10_omit_discovery_case"]=[r for r in rr if not r["id"].startswith("92da01e7")]
        for cohort,sub in subsets.items():
            methods={k[0]:v for k,v in group(sub,"method").items()}
            check(set(methods)==keys,cohort)
            summarize("cpu","qasper",int(b),methods,"dense",cohort)
        tests=group(read(f"cpu_locked_{b}pct"),"id")
        check({k[0] for k in tests}==expected_cpu[b],b)
        inputs=[unique(v,"arm") for v in tests.values()]
        stops=[t for t in inputs if t["M"]["eos"]=="1" and t["dense"]["eos"]=="0"]
        check(len(stops)=={"7":8,"10":6}[b],"locked stops")
        for arm,rec in cpu["qasper_"+b]["locked_controls_on_new_stops"].items():
            check(sum(int(t[arm]["eos"]) for t in stops)==rec["stopped"],arm)
            check(sum(int(t[arm]["match_dense"]) for t in stops)==rec["dense_next_match"],arm)
    groups=sum(int(x["groups"]) for x in cr if x["method"]!="dense")
    check(groups==3671040,"CPU sparse groups")
    trials=group(read("cross_locked"),"id","budget")
    check(len(trials)==18 and len({k[0] for k in trials})==17,"cross coverage")
    cx=load("verified_cross")
    by={}
    for (uid,b),values in trials.items():
        a=unique(values,"arm")
        sig=a["M"]["expected"]
        key=f'{panel[uid]["task"]}_{b}_{sig}'
        by.setdefault(key,[]).append(a)
    for k,gs in by.items():
        case=cx[k]
        sig=gs[0]["M"]["expected"]
        sub=[a for a in gs if a["M"][sig]=="1" and a["dense"]["eos"]==a["dense"]["echo"]=="0"]
        check((len(gs),len(sub))==(case["n"],case["reproduced"]),k)
        for arm,rec in case["arms"].items():
            available=[a[arm] for a in sub if arm in a]
            check(len(available)==rec["n"],arm)
            check(sum(int(r["match_dense"]) for r in available)==rec["same_next_as_dense"],arm)
    buffer=io.StringIO()
    w=csv.writer(buffer,lineterminator="\n")
    w.writerow(["device","task","budget","cohort","method","n","score","extra_eos","loops","steps",
                "read_bytes","kv_group_steps","read_pct","MB_per_step","MB_per_answer"])
    w.writerows(out)
    path=DATA/"quality_cost.csv"
    if args.write_summary:
        path.write_bytes(buffer.getvalue().encode())
    else:
        check(path.read_bytes()==buffer.getvalue().encode(),"derived summary mismatch")
    print(f"PASS | 48 prompts | GPU KV4 {gpu_count} rows | BF16 {len(bf)} rows | "
          f"CPU {len(cr)} rows, {groups} sparse group-steps | 18 cross-task cases | {len(out)} summary rows")

if __name__=="__main__":
    main()
