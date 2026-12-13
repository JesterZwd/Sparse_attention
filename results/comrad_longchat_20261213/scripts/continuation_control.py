"""Diagnostic on sealed CPU prefixes. Compare one-step and sustained interventions, no benchmark scores."""
import json,hashlib,time,os
from dataclasses import replace
import torch
from prepare_probe import (OUT,receipt,read,save,load_inputs,prefix_layers,forward,describe,
                           _copy_prefix,M)
from scripts.run_round11 import WorkpointAttention
from layer_diagnosis import FirstLayers

@torch.inference_mode()
def trace(model,state,first,att,forbid_once=False,limit=8):
    cache=_copy_prefix(state.cache)
    tokens=[first]
    steps=[]
    with att:
        while len(tokens)<limit and tokens[-1]!=2:
            step=len(tokens)-1
            att.step=step
            before=cache.get_seq_length()
            assert before==state.input_tokens+step
            raw=model(torch.tensor([[tokens[-1]]],device=state.last_logits.device),past_key_values=cache,
                      use_cache=True,logits_to_keep=1).logits[0,-1].float()
            desc=describe(raw,None)
            chosen=desc["best_content"] if forbid_once and step==0 else desc["second"]
            steps.append(dict(native=desc["second"],chosen=chosen,eos_prob=desc["eos_prob"]))
            tokens.append(chosen)
    assert state.cache.get_seq_length()==state.input_tokens
    stats=att.stats()
    assert stats["kv_group_calls"]==len(steps)*1024 and stats["over_budget_group_steps"]==0
    assert stats["read"]<=stats["cap_bytes"]
    return dict(tokens=tokens,steps=steps,stopped=tokens[-1]==2,echo=len(tokens)>2 and len(set(tokens))==1)

def main():
    os.umask(0o077)
    start=time.monotonic()
    model,tok,masks,items=load_inputs("cpu")
    torch.set_num_threads(1)
    results={}
    for short in ("92da01e7","4b9e15e7","159a474e"):
        uid=next(k for k in items if k.startswith(short))
        task,row,ids,maximum=items[uid]
        key=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        state=torch.load(OUT/("prefix_"+key[:16]+"_cpu.pt"),map_location="cpu",weights_only=False)
        first=receipt(task,uid,10)["results"]["dense_kv4"]["token_ids"][0]
        assert first==int(state.last_logits.argmax())
        prefix=prefix_layers(state,M,masks)
        for b in (10,7):
            raw=receipt(task,uid,b)
            if raw["status"]!="complete":continue
            if raw["results"]["comrad_refresh"]["token_ids"]!=[first,2]:continue
            policy=replace(M,budget=b)
            arms={"original":WorkpointAttention(policy,prefix,masks,()),
                  "skip_EOS_once":WorkpointAttention(policy,prefix,masks,()),
                  "weight_step0":FirstLayers(policy,prefix,masks,"top_scale",(0,1),only_first=True),
                  "weight_every_step":FirstLayers(policy,prefix,masks,"top_scale",(0,1))}
            probes={}
            for name,att in arms.items():
                probes[name]=trace(model,state,first,att,name=="skip_EOS_once")
            assert probes["original"]["tokens"]==[first,2]
            assert probes["weight_step0"]["tokens"][:2]==probes["weight_every_step"]["tokens"][:2]
            results[f"{short}_{b}"]=probes
            print(short,b,{k:(len(t["tokens"]),t["stopped"],t["echo"]) for k,t in probes.items()},flush=True)
            save(OUT/"continuation_controls.json",results)
        del state,prefix
    print("done",len(results),round(time.monotonic()-start),flush=True)

if __name__=="__main__":
    main()
