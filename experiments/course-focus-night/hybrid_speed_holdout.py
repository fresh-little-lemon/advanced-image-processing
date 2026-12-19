"""Evaluate the development-selected search radius on fixed paired images.

No severity-dependent radius selection or change to the hybrid/frozen report.
Reference radius 5 scores come from the checked full-control run.
"""
import argparse
import csv
import fcntl
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from benchmark import ROOT,np,read_scene,degrade,relative_gain,estimate_crossfit,psnr,ssim_luma,sha
from baselines_gff import GFFConfig,fuse_gff
import denoise_baseline as nlm
from hybrid_gff_study import repair_b

CONDS=('clean','noise_b_strong','dark_b_noise','bright_b_noise')
NORM=float(np.linalg.norm([.299,.587,.114]))
PROFILE=GFFConfig(profile='continuous_shared_gray')

def eval_scene(x):
    s,root,seed,radius=x
    v=read_scene(s,root); sid=s['scene_id'];output=[]
    old=nlm.SEARCH_RADIUS
    nlm.SEARCH_RADIUS=radius
    try:
        for name in CONDS:
            a,b=degrade(v['A'],v['B'],name,seed,int(sid[-3:]))
            g=relative_gain(a,b); w=estimate_crossfit(a,b)[0]
            aa=nlm.denoise_nlm(a,w[0]/NORM)
            bb=nlm.denoise_nlm(np.clip(b/g,0,1),w[1]/(g*NORM))
            pred=fuse_gff([aa,repair_b(aa,b,bb,g)],PROFILE)
            output.append(dict(scene=sid,condition=name,radius=radius,seed=seed,
                               psnr=float(psnr(v['GT'],pred)),ssim=ssim_luma(v['GT'],pred)))
    finally:
        nlm.SEARCH_RADIUS=old
    return output

def save(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

def read(d):
    state=json.loads((d/'protocol.json').read_text())
    assert state['status']=='complete'
    assert state['metrics_sha256']==sha(d/'metrics.csv')
    return state

def main(a):
    dev=read(a.dev);ref=read(a.reference)
    setting=json.loads((a.dev/'summary.json').read_text())
    radius=setting['selected_radius_for_followup']
    assert radius in (3,4,5) and dev['scene_count']==13 and ref['scene_count']==94
    m=ROOT/'data/manifests/test_v1.json';assert sha(m)==ref['manifest_sha256']
    scenes=json.loads(m.read_text());assert all(s['split']=='test' for s in scenes)
    scores=a.output/'metrics.csv';p=a.output/'protocol.json'
    frozen=dict(split='post_primary_heldout',scene_count=94,conditions=list(CONDS),seed=ref['seed'],radius=radius,
                base_radius=5,selection_metrics_sha256=dev['metrics_sha256'],ref_metrics_sha256=ref['metrics_sha256'],
                manifest_sha256=sha(m),source_sha256=sha(Path(__file__)))
    if p.exists():
        s=json.loads(p.read_text());assert all(s[k]==v for k,v in frozen.items())
        if s['status']=='complete':assert sha(scores)==s['metrics_sha256'];return
    else:save(p,dict(status='running',**frozen))
    by={}
    fields=None
    if scores.exists() and scores.stat().st_size:
        with scores.open() as h:
            r=csv.DictReader(h);fields=r.fieldnames
            for row in r:by.setdefault(row['scene'],[]).append(row)
    done={sid:rr for sid,rr in by.items() if len(rr)==4 and {r['condition'] for r in rr}==set(CONDS)}
    if len(done)!=len(by):
        with scores.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=fields);w.writeheader()
            for rr in done.values():w.writerows(rr)
    with ProcessPoolExecutor(a.workers) as pool,scores.open('a',newline='') as f:
        futures={pool.submit(eval_scene,(s,a.data,ref['seed'],radius)):s['scene_id'] for s in scenes if s['scene_id'] not in done}
        for fut in as_completed(futures):
            sid=futures[fut];rr=fut.result();assert len(rr)==4
            if fields is None:
                fields=list(rr[0]);csv.DictWriter(f,fieldnames=fields).writeheader()
            csv.DictWriter(f,fieldnames=fields).writerows(rr);f.flush();os.fsync(f.fileno());done[sid]=rr
            print(sid,len(done),flush=True)
    base={(r['scene'],r['condition']):r for r in csv.DictReader((a.reference/'metrics.csv').open())
          if r['method']=='repair_before_gff_weights' and r['condition'] in CONDS}
    alt={(r['scene'],r['condition']):r for rr in done.values() for r in rr}
    assert len(base)==len(alt)==len(scenes)*len(CONDS)
    bs=np.random.default_rng(432).integers(0,94,(10000,94))
    ids=[s['scene_id'] for s in scenes]
    out={}
    for c in CONDS:
        v=np.array([float(alt[s,c]['psnr']) for s in ids])
        b=np.array([float(base[s,c]['psnr']) for s in ids])
        d=v-b;out[c]=dict(selected_mean=float(v.mean()),radius5_mean=float(b.mean()),delta=float(d.mean()),
                         interval=np.quantile(d[bs].mean(1),[.025,.975]).tolist())
    save(a.output/'summary.json',dict(scene_count=94,radius=radius,by_condition=out))
    save(p,dict(status='complete',rows=len(alt),metrics_sha256=sha(scores),**frozen))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','dev','reference','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(a)
