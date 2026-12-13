"""Separate a mechanical shortening control from change of generated content."""
from pathlib import Path
from statistics import mean, median
import os
from transformers import AutoTokenizer
from prepare_probe import PILOT,MODEL,OUT,read,save
from audit_pairs import D,C,TASKS,metric

def tokens(r):
    a=r["token_ids"]
    return a[:-1] if a[-1]==2 else a

def repeat4(a):
    grams=list(zip(a,a[1:],a[2:],a[3:]))
    if not grams:return 0.
    return 1-len(set(grams))/len(grams)

def stat(rows):
    if not rows:return {}
    return dict(n=len(rows),**{k:round(mean(x[k] for x in rows),4) for k in
                ("dense","dense_clipped","M","length_control","remaining","D_tokens","M_tokens",
                 "D_repeat4","M_repeat4","common_prefix")},
                 d_no_eos=sum(r["d_truncated"] for r in rows),m_no_eos=sum(r["m_truncated"] for r in rows),
                 m_high_repetition=sum(r["M_repeat4"]>.5 for r in rows))

def main():
    os.umask(0o077)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    data={}
    for t in TASKS:
        for b in (10,7):
            rows=[]
            for path in (PILOT/f"kv4_{b}pct/receipts"/t).glob("*.json"):
                r=read(path)
                if r["status"]!="complete":continue
                d=r["results"][D]
                c=r["results"][C]
                di,ci=tokens(d),tokens(c)
                assert tok.decode(di,skip_special_tokens=True)==d["prediction"]
                assert tok.decode(ci,skip_special_tokens=True)==c["prediction"]
                clip=tok.decode(di[:len(ci)],skip_special_tokens=True)
                x,y,z=[metric(t,p,r) for p in (d["prediction"],clip,c["prediction"])]
                common=0
                for a,bb in zip(di,ci):
                    if a!=bb:break
                    common+=1
                rows.append(dict(id=r["id"],prompt=r["prompt_tokens"],new=len(ci)==1 and len(di)>1,
                                 dense=x,dense_clipped=y,M=z,length_control=x-y,remaining=y-z,
                                 D_tokens=len(di),M_tokens=len(ci),D_repeat4=repeat4(di),M_repeat4=repeat4(ci),
                                 common_prefix=common,d_truncated=d["token_ids"][-1]!=2,
                                 m_truncated=c["token_ids"][-1]!=2))
            key=f"{t}_{b}"
            non=[x for x in rows if not x["new"]]
            data[key]=dict(all=stat(rows),not_new=stat(non),new=stat([x for x in rows if x["new"]]),rows=rows)
            print(key,"all",*(data[key]["all"][k] for k in ("dense","dense_clipped","M")),
                  "not_new",data[key]["not_new"])
            if t=="gov_report":
                print("largest residuals",[(x["id"][:8],x["M_tokens"],round(x["remaining"],2),round(x["M_repeat4"],3))
                       for x in sorted(non,key=lambda x:-x["remaining"])[:4]])
    save(OUT/"length_controls.json",data)
if __name__=="__main__":
    main()
