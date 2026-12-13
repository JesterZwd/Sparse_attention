"""Reuse the frozen LongChat inputs. Local execution only, from the experiment root."""
import argparse, hashlib, json, time, os, sys
from pathlib import Path
from dataclasses import replace
import torch
from run_comrad_longchat import configure_model, examples
from gqa_probe.round13_models import load_local_model, prefill_generic
from gqa_probe.round11_workpoints import M
from gqa_probe.ruler_inference import _copy_prefix
from scripts.run_round10 import prefix_layers

ROOT = Path.cwd()
PILOT = ROOT / "results_3090/pilot"
OUT = ROOT / "results_3090/diagnostics/comrad_drop"
PANEL = ROOT / "panel"
CONF = ROOT / "vendor/twilight/benchmark/LongBench/config"
MODEL = ROOT / "models/LongChat-7B-v1.5-32K"

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def save(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(p)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_inputs(device, split="3090-pilot", tasks=("qasper",)):
    cfg = read(PILOT / "kv4_10pct/config.json")
    assert sha(PANEL/"manifest.json") == cfg["panel_sha256"]
    manifest = read(PANEL/"manifest.json")
    for task in tasks:
        assert sha(PANEL/split/(task+".jsonl")) == manifest[split][task]["sha256"]
    assert sha(CONF/"dataset2prompt.json") == cfg["prompt_sha256"]
    assert sha(CONF/"dataset2maxlen.json") == cfg["generation_sha256"]
    assert sha(ROOT/"run_comrad_longchat.py") == cfg["runner_sha256"]
    assert sha(ROOT/"vendor/comrad/scripts/run_round11.py") == cfg["source"]["scripts.run_round11"]
    assert sha(MODEL/"source_manifest.json") == cfg["model"]["source_manifest_sha256"]
    model, tok, eos, info = load_local_model(MODEL, device=device)
    configure_model(model)
    assert eos == {2}
    masks = [read(PILOT/f"kv4_{pct}pct/masks.json") for pct in (5,7,10)]
    assert masks[0] == masks[1] == masks[2]
    frozen = {"mr96_score":{int(k): torch.tensor(v,device=device) for k,v in masks[0]["mask"].items()}}
    items = list(examples(PANEL, split, tasks, read(CONF/"dataset2prompt.json"),read(CONF/"dataset2maxlen.json"),tok))
    return model, tok, frozen, {r["_id"]:(task,r,ids,maximum) for task,r,ids,maximum in items}

def receipt(task, uid, pct):
    return read(PILOT / f"kv4_{pct}pct/receipts/{task}/{uid}.json")

def forward(model, state, first, attn):
    cache = _copy_prefix(state.cache)
    dev = state.last_logits.device
    position=[]
    def hook(module, args, kwargs):
        pos = kwargs.get("position_ids")
        if pos is None and len(args)>1:
            pos = args[1]
        if pos is not None:
            position.extend(pos.detach().reshape(-1).tolist())
    h = model.model.rotary_emb.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with attn:
            attn.step=0
            logit = model(torch.tensor([[first]],device=dev),past_key_values=cache,
                          use_cache=True,logits_to_keep=1).logits[0,-1].float()
    finally:
        h.remove()
    assert position == [state.input_tokens], (position, state.input_tokens)
    assert cache.get_seq_length()==state.input_tokens+1 and state.cache.get_seq_length()==state.input_tokens
    return logit

def describe(logit, tok):
    top=logit.topk(3)
    best=int(logit.argmax())
    other=logit.clone()
    other[2]=-torch.inf
    return dict(second=best, eos=best==2, eos_margin=float(logit[2]-other.max()),
                eos_prob=float(logit.softmax(0)[2]), eos_rank=1+int((logit>logit[2]).sum()),
                best_content=int(other.argmax()),top3=top.indices.tolist(),top3_logits=top.values.tolist())

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("ids",nargs="+")
    p.add_argument("--tasks",default="qasper")
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("--cache",action="store_true",help="Retain locally generated trusted CPU prefill layers for repeat probes")
    p.add_argument("--suite",default="basic")
    p.add_argument("--prefix",default="probe")
    args=p.parse_args()
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    start=time.monotonic()
    model,tok,masks,items=load_inputs(args.device,tasks=args.tasks.split(","))
    print("frozen model, masks, prompts and panel verified",round(time.monotonic()-start,1),flush=True)
    for short in args.ids:
        hits=[x for x in items if x.startswith(short)]
        assert len(hits)==1, short
        uid=hits[0]
        task,row,ids,maximum=items[uid]
        receipts={pct:receipt(task, uid, pct) for pct in (5,7,10)}
        active={pct:r["results"] for pct,r in receipts.items() if "results" in r}
        assert active and all(r["prompt_tokens"]==len(ids) for r in receipts.values())
        first=active[10]["dense_kv4"]["token_ids"][0]
        assert all(result["token_ids"][0]==first for methods in active.values() for result in methods.values())
        key=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        cached=OUT/("prefix_"+key[:16]+"_"+args.device+".pt")
        stamp=time.monotonic()
        print("start",task,uid[:8],len(ids),"prefix",cached.exists(),flush=True)
        if args.cache and cached.exists():
            state=torch.load(cached,map_location=args.device,weights_only=False)
        else:
            state=prefill_generic(model, ids, max_new_tokens=maximum)
            if args.cache:
                temp=cached.with_suffix(".tmp")
                torch.save(state,temp)
                temp.replace(cached)
        assert state.input_tokens==len(ids)
        print("prefill ready",round(time.monotonic()-stamp,1),"s", "archived first",first,
              "native first",int(state.last_logits.argmax()),flush=True)
        prefixes=prefix_layers(state,replace(M,budget=10),masks)
        meta=dict(id=uid,task=task,prompt=len(ids),inputs_sha256=key,device=args.device,torch=torch.__version__,
                  dtype=str(state.last_logits.dtype),first_locked=first,first_native=int(state.last_logits.argmax()),
                  archived_second={str(pct):{k:v["token_ids"][1] for k,v in m.items()} for pct,m in active.items()},
                  prefill_s=state.elapsed_seconds,cache_position=len(ids),suite=args.suite)
        if args.suite=="basic":
            from gqa_probe.round13_models import NativeDenseAttention
            from scripts.run_round11 import WorkpointAttention
            trials={"dense":NativeDenseAttention("dense")}
            for b in sorted(active,reverse=True):
                trials[f"M{b}"]=WorkpointAttention(replace(M,budget=b),prefixes,masks,())
            for name,attn in trials.items():
                res=describe(forward(model,state,first,attn),tok)
                print(name,res,flush=True)
                meta[name]=res
        else:
            if args.suite.startswith(("layer","heads_")):
                from layer_diagnosis import run
            else:
                from probe_variants import run
            run(args.suite,model,tok,state,first,masks,prefixes,meta,active)
        save(OUT/f"{args.prefix}_{uid[:8]}_{args.device}.json",meta)
        print("done",uid[:8], round(time.monotonic()-stamp,1),flush=True)
        del prefixes,state

if __name__=="__main__":
    main()
