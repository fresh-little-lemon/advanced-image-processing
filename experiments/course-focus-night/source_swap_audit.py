"""Development order-invariance audit at equal true source exposures.

The auto arm includes gain estimates and ordered highlight repair. The
unity arm fixes equal exposure, disabling exposure-driven asymmetry.
No parameter of the previously frozen methods changes in this audit.
"""
import argparse
import csv
import json
import fcntl
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed

from benchmark import ROOT,np,read_scene,degrade,relative_gain,estimate_crossfit,psnr,sha
from baselines_gff import GFFConfig,fuse_gff
from refinement import refined
from hybrid_gff_study import repair_b
import denoise_baseline as nlm

CONDITIONS=('clean','noise_a','noise_b_strong','equal_noise')
METHODS=('gain_gff','r111','hybrid_radius3')
RADIUS=3
NORM=float(np.linalg.norm([.299,.587,.114]))
PROFILE=GFFConfig(profile='continuous_shared_gray')

def fusion(a,b,g,noise):
    gg=fuse_gff([a,np.clip(b/g,0,1)],PROFILE)
    rr=refined(a,b,g,noise,True,True)
    old=nlm.SEARCH_RADIUS;nlm.SEARCH_RADIUS=RADIUS
    try:
        aa=nlm.denoise_nlm(a,float(noise[0]/NORM))
        bb=nlm.denoise_nlm(np.clip(b/g,0,1),float(noise[1]/(NORM*g)))
    finally:
        nlm.SEARCH_RADIUS=old
    yy=fuse_gff([aa,repair_b(aa,b,bb,g)],PROFILE)
    return dict(zip(METHODS,(gg,rr,yy)))

def worker(job):
    s,data,seed=job
    name=s['scene_id']; imgs=read_scene(s,data); gt=imgs['GT']
    rows=[]
    for c in CONDITIONS:
        a,b=degrade(imgs['A'],imgs['B'],c,seed,int(name[-3:]))
        g1,g2=relative_gain(a,b),relative_gain(b,a)
        sig1,sig2=estimate_crossfit(a,b)[0],estimate_crossfit(b,a)[0]
        f0=fusion(a,b,1.,sig1);r0=fusion(b,a,1.,sig2)
        f1=f0 if g1==1. else fusion(a,b,g1,sig1)
        r1=r0 if g2==1. else fusion(b,a,g2,sig2)
        for mode,f,r,g in [('equal_reference',f0,r0,1.),('automatic',f1,r1,g1)]:
            for m in METHODS:
                diff=np.abs(f[m]-r[m])
                common=np.abs(f[m]-np.clip(r[m]/g,0,1))
                d=float(psnr(gt,f[m])-psnr(gt,r[m]))
                rows.append(dict(scene=name,condition=c,mode=mode,method=m,
                                 gain_forward=g1,gain_reverse=g2,
                                 gain_product_error=abs(g1*g2-1.),
                                 output_mae=float(np.mean(diff)),
                                 max_abs=float(np.max(diff)),
                                 inferred_common_scale_mae=float(np.mean(common)),
                                 psnr_forward_minus_reverse=d))
    return rows

def atom(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

def main(o):
    m=ROOT/'data/manifests/validation_v1.json'
    scenes=json.loads(m.read_text());assert len(scenes)==26 and all(s['split']=='validation' for s in scenes)
    f=o.output/'metrics.csv';p=o.output/'protocol.json'
    settings=dict(split='development_only',scene_count=26,seed=o.seed,conditions=list(CONDITIONS),methods=list(METHODS),
                  radius=RADIUS,manifest_sha256=sha(m),source_sha256=sha(Path(__file__)),
                  note='True exposure gain 1 for all comparisons. In the auto arm forward/reverse predictions use their own reference exposure; also report an estimated common-scale comparison.')
    if p.exists():
        previous=json.loads(p.read_text()); assert all(previous[k]==v for k,v in settings.items())
        if previous['status']=='complete':assert sha(f)==previous['metrics_sha256'];return
    else:atom(p,dict(status='running',**settings))
    prior={}; fields=None
    if f.exists() and f.stat().st_size:
        with f.open() as h:
            reader=csv.DictReader(h);fields=reader.fieldnames
            for row in reader:prior.setdefault(row['scene'],[]).append(row)
    done={sid:rr for sid,rr in prior.items() if len(rr)==24 and len({(r['condition'],r['mode'],r['method']) for r in rr})==24}
    if len(done)!=len(prior):
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=fields);w.writeheader()
            for r in done.values():w.writerows(r)
    with f.open('a',newline='') as h,ProcessPoolExecutor(o.workers) as pool:
        jobs={pool.submit(worker,(s,o.data,o.seed)):s['scene_id'] for s in scenes if s['scene_id'] not in done}
        for job in as_completed(jobs):
            sid=jobs[job];rr=job.result(); assert len(rr)==24
            if fields is None:fields=list(rr[0]);csv.DictWriter(h,fields).writeheader()
            csv.DictWriter(h,fields).writerows(rr);h.flush();os.fsync(h.fileno());done[sid]=rr
            print(sid,len(done),flush=True)
    rows=[r for s in scenes for r in done[s['scene_id']]]
    assert len(rows)==624
    out={}
    for c in CONDITIONS:
        out[c]={}
        cc=[r for r in rows if r['condition']==c]
        out[c]['scenes_with_auto_gain'] = sum(float(r['gain_forward'])!=1. for r in cc if r['mode']=='automatic' and r['method']=='r111')
        for m in METHODS:
            out[c][m]={}
            for mode in ('equal_reference','automatic'):
                g=[r for r in cc if r['method']==m and r['mode']==mode]
                z=lambda k:np.array([float(r[k]) for r in g])
                out[c][m][mode]=dict(
                  mean_output_mae=float(z('output_mae').mean()),
                  max_output_difference=float(z('max_abs').max()),
                  mean_estimated_common_scale_mae=float(z('inferred_common_scale_mae').mean()),
                  mean_abs_psnr_difference=float(np.abs(z('psnr_forward_minus_reverse')).mean()),
                  max_abs_psnr_difference=float(np.abs(z('psnr_forward_minus_reverse')).max()))
    atom(o.output/'summary.json',dict(scene_count=26,by_condition=out))
    atom(p,dict(status='complete',rows=len(rows),metrics_sha256=sha(f),**settings))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=20261297);p.add_argument('--workers',type=int,default=4)
    o=p.parse_args();o.output.mkdir(parents=True,exist_ok=True)
    with (o.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(o)
