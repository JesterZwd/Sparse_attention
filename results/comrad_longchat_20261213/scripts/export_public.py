"""Export numeric evidence only from a verified LongChat workstation run."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path.cwd()
R = ROOT / 'results_3090'
P = R / 'pilot'
D = R / 'diagnostics/comrad_drop'
Q = D / 'qasper_pilot_cpu'
X = D / 'cross_cpu'
OUT = D / 'public_20261213'
os.umask(0o077)
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'vendor/twilight/benchmark/LongBench'))
from eval import dataset2metric

def get(f):
    return json.loads(f.read_text(encoding='utf-8'))

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def write(name, data):
    assert data
    cols = list(dict.fromkeys(k for r in data for k in r))
    with (OUT/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, cols, lineterminator='\n')
        w.writeheader()
        for r in data:
            for v in r.values():
                if isinstance(v, str):
                    assert re.fullmatch(r'[a-zA-Z0-9_.-]+', v), (name, cols)
                else:
                    assert v is None or isinstance(v,(float,int)) and math.isfinite(v)
            w.writerow({k:int(v) if type(v)==bool else v for k,v in r.items()})

def dump(name,obj):
    s=json.dumps(obj,allow_nan=False,indent=2,sort_keys=True,ensure_ascii=False)+'\n'
    assert not any(x in s.lower() for x in ('/home/',':\\','/users/', 'password','api_key','://','@'))
    (OUT/(name+'.json')).write_text(s,encoding='utf8')

def score(t,pred,r):
    return 100*max(dataset2metric[t](pred,a,all_classes=r['all_classes']) for a in r['answers'])

def traits(ids):
    return dict(steps=len(ids)-1,content_tokens=len(ids)-int(ids[-1]==2),
                eos=int(ids[-1]==2),immediate_eos=int(ids[1]==2),echo=int(ids[1]==ids[0]),
                single_token_loop=int(len(ids)>2 and len(set(ids))==1))

def ledger(st):
    fields=('k_bytes','v_bytes','summary_bytes','index_bytes','fallback_group_steps','k_pages',
            'shortlist_reuse_groups','pre_cap_over_budget_group_steps','prefill_vote_k_bytes',
            'prefill_repack_source_kv_bytes','prefill_repack_write_kv_bytes','summary_prefill_bytes','summary_append_bytes')
    return {k:st.get(k) for k in fields}

def probe(arm,x,first,dense):
    y=dict(arm=arm,eos=x['eos'],echo=x['second']==first,match_dense=x['second']==dense,
           eos_prob=x['eos_prob'],eos_margin=x['eos_margin'],eos_rank=x['eos_rank'])
    y.update({k:round(v,10) for k,v in x.get('mean',{}).items()})
    for i,r in enumerate(x.get('first_layers',[])):
        if 'K_mass' in r:y[f'K_mass_L{i}']=r['K_mass']
    if 'prefix' in x:
        ids=x['prefix']
        y.update(prefix_tokens=len(ids),prefix_distinct=len(set(ids)),prefix_eos=ids[-1]==2)
    return y

manifest=get(ROOT/'panel/manifest.json')
tasks=('qasper','hotpotqa','gov_report')
profiles={t:manifest['3090-pilot'][t] for t in tasks}
idx={uid:(t,i+1) for t,prof in profiles.items() for i,uid in enumerate(prof['ids'])}
assert len(idx)==48
panel=[]
for uid,(t,i) in idx.items():
    prof=profiles[t]
    panel.append(dict(task=t,id=uid,ordinal=i,prompt=prof['prompt_tokens'][i-1],max_new=prof['reserved_new_tokens']))
write('panel',panel)
cfg=get(P/'kv4_10pct/config.json')
model=cfg['model']
metadata=dict(model=manifest['model'],model_revision=manifest['model_revision'],
              dataset='THUDM/LongBench',data_revision=manifest['data_revision'],
              limits=manifest['workstation_limits'],fit=manifest['3090-fit'],
              panel_task_sha256={k:v['sha256'] for k,v in profiles.items()},
              model_metadata={k:model[k] for k in ('torch_version','transformers_version','source_manifest_sha256',
                                                     'weights_dtype','attention','geometry')},
              pilot={k:cfg[k] for k in ('source','routes','panel_sha256','runner_sha256','prompt_sha256','generation_sha256')},
              cpu=get(Q/'config.json'),cross_source=get(X/'config.json')['source'])
assert model['source_revision']==metadata['model_revision']
bf=[]; checks=[]
for method,root in [('ds_twilight',R),('snapkv_4096',R/'positions_fixed')]:
    d=root/'pilot'/method
    settings=get(d/'settings.json')
    settings['selector'].pop('config_path',None)
    metadata[method]=dict(settings=settings,config_sha256=digest(d/'config.json'))
    for t in tasks:
        for path in sorted((d/'receipts'/t).glob('*.json')):
            x=get(path);uid=x['id']
            assert idx[uid][0]==t
            bf.append(dict(task=t,id=uid,method=method,score=score(t,x['pred'],x),
                wall_seconds=x['wall_seconds'],peak_allocated=x['peak_cuda_allocated_bytes'],
                peak_reserved=x['peak_cuda_reserved_bytes']))
write('bf16_reference',bf)
for method,root in [('ds_twilight',R),('snapkv_4096',R/'positions_fixed'),('kv4_10pct',R)]:
    for split in ('smoke','pilot'):
        path=root/split/method/'summary.json'
        if not path.is_file():continue
        x=get(path)
        if 'tasks' in x:
            for t,y in x['tasks'].items():
                checks.append(dict(split=split,method=method,task=t,n=y['prompts'],score=y['score'],summary_sha256=digest(path)))
        else:
            for t,y in x['comrad_paired'].items():
                for k,v in y['methods'].items():
                    checks.append(dict(split=split,method=k,task=t,n=y['prompts'],score=v['score'],summary_sha256=digest(path)))
write('smoke_and_pilot_checks',checks)
aud=get(D/'paired_detail.json')
feas=[]
for b in (5,7,10):
    base=P/f'kv4_{b}pct'
    rows=[]
    for uid,(t,i) in idx.items():
        x=get(base/f'receipts/{t}/{uid}.json')
        n=x['prompt_tokens']; res=x.get('results',{})
        info=dict(task=t,id=uid,budget=b,prompt=n,eligible=x['status']=='complete',snap_available='snapkv_kv4' in res,
                  **{k:x.get(k) for k in ('failed_step','required_bytes','cap_bytes','active_summary_only_min_bytes')})
        if res:
            detail=next(r for r in aud[f'{t}_{b}'] if r['id']==uid)
            info.update({'first_'+k:v for k,v in detail['plan'].items()})
        feas.append(info)
        for name,arm in res.items():
            st=arm['stats'];dense=name=='dense_kv4'
            y=dict(task=t,id=uid,budget=b,method=name,score=detail['score'][name],**traits(arm['token_ids']),
                   read=arm['read_bytes'],dense=arm['read_bytes'] if dense else st['dense_comparator_bytes'],
                   cap=None if dense else st['cap_bytes'],groups=arm['steps']*1024,over=st.get('over_budget_group_steps',0),
                   **ledger(st),lost_all_sum=st.get('lost_all_sum'),lost_all_max=st.get('lost_all_max'))
            assert y['groups']==st.get('kv_group_calls',y['groups']) or dense
            assert round(y['score'],2)==arm['score']
            rows.append(y)
    write(f'gpu_kv4_{b}pct',rows)
    metadata[f'gpu_{b}pct']={f:digest(base/(f+'.json')) for f in ('config','masks','preflight','summary')}
write('feasibility',feas)
for name in ('paired_audit','verified_summary','verified_cross'):
    f={'paired_audit':D,'verified_summary':Q,'verified_cross':X}[name]/(name+'.json')
    dump(name,get(f))
lens=[]
for k,v in get(D/'length_controls.json').items():
    t,b=k.rsplit('_',1)
    lens.extend(dict(task=t,budget=int(b),**r) for r in v['rows'])
write('length_controls',lens)
cpu=[];probes=[];cross=[];hashes=[]
for f in sorted(Q.glob('????????.json')):
    x=get(f);uid=x['id']
    assert x['complete'] and uid.startswith(f.stem)
    hashes.append(dict(id=uid,input_sha256=x['input_sha256'],receipt_sha256=digest(f)))
    for b in x['active']:
        for name,y in x['results'].items():
            if name!='dense' and not name.endswith('_'+str(b)):continue
            st=y['ledger']
            cpu.append(dict(id=uid,budget=b,method=name if name=='dense' else name.rsplit('_',1)[0],score=y['score'],
                            **traits(y['token_ids']),first_match=x['native_first']==x['archived_first'],
                            first_two_match=y.get('same_3090_second'),sequence_match=y.get('same_3090_sequence'),
                            **{k:st[k] for k in ('read','dense','cap','groups','over')},**ledger(st)))
        for key,v in x['probes'].items():
            if key!='dense' and not key.endswith('_'+str(b)):continue
            a=key if key=='dense' else key.rsplit('_',1)[0]
            probes.append(dict(id=uid,budget=b,**probe(a,v,x['archived_first'],x['probes']['dense']['second'])))
write('cpu_input_hashes',hashes)
write('cpu_generations',cpu)
for b in (7,10):write(f'cpu_locked_{b}pct',[y for y in probes if y['budget']==b])
for f in sorted(X.glob('????????.json')):
    x=get(f);uid=x['id']
    for b,y in x['trials'].items():
        for arm,v in [('dense',x['dense']),*y.items()]:
            if arm=='expected':continue
            cross.append(dict(id=uid,task=x['task'],budget=int(b),expected=y['expected'],
                 first_match=x['first']==x['native'],dense_next_match=x['dense']['second']==x['archived_dense'],
                 **probe(arm,v,x['first'],x['dense']['second'])))
write('cross_locked',cross)
deep=[];layers=[];heads=[]
for name in ('deep','layer'):
    x=get(D/f'{name}_92da01e7_cpu.json')
    for arm,v in x.items():
        if not isinstance(v,dict) or 'second' not in v:continue
        deep.append(dict(id=x['id'],suite=name,**probe(arm,v,x['first_locked'],x['dense']['second']),
                         actual_read_pct=v.get('read_pct')))
        for row in v.get('layers',[]):
            layers.append(dict(arm=arm,**{k:round(z,9) for k,z in row.items()}))
        for row in v.get('details',[]):
            if 'mass' not in row:continue
            for h in range(32):
                heads.append(dict(arm=arm,layer=row['layer'],head=h,**{k:round(row[k][h],9) for k in ('mass','error','dense_norm','sparse_norm')}))
write('discovery_controls',deep)
write('discovery_layers',layers)
write('discovery_heads',heads)
cont=[]
for key,d in get(D/'continuation_controls.json').items():
    short,b=key.split('_');uid=next(x for x in idx if x.startswith(short))
    for arm,x in d.items():
        for i,st in enumerate(x['steps']):
            cont.append(dict(id=uid,budget=int(b),arm=arm,step=i,forced=st['native']!=st['chosen'],
                             eos_prob=st['eos_prob'],chosen_eos=st['chosen']==2,echo_first=st['chosen']==x['tokens'][0]))
write('continuation',cont)
dump('protocol',metadata)
for file in sorted(OUT.iterdir()):
    assert file.is_file() and file.suffix in ('.csv','.json')
    print(file.name,file.stat().st_size)
