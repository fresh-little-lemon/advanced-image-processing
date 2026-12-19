"""Exploratory spatial exposure extension, with the fusion backend held fixed."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter

from benchmark import psnr,ssim_luma,sha,gray,relative_gain
from kodak24_transfer import focus_pair
from fuse_hybrid_pair import fuse_linear_pair

CASES=('uniform_scale','affine_log_gain','local_shadow')
METHODS=('global','affine_estimated','oracle_spatial')
SEED=20261256

def grid(shape):
    y,x=np.ogrid[-1:1:complex(shape[0]),-1:1:complex(shape[1])]
    return np.broadcast_arrays(y,x)

def truth_field(shape,case):
    y,x=grid(shape)
    if case=='uniform_scale': return np.full(shape,1.11)
    if case=='affine_log_gain':return np.exp(-.15+.27*x-.12*y)
    if case=='local_shadow':return np.exp(-.08-.58*np.exp(-((x+.3)**2+(y-.2)**2)/.20))
    raise ValueError(case)

def estimate_field(a,b):
    """Fit an affine log-exposure field to robustly smoothed image ratios."""
    ga=gaussian_filter(gray(a),7);gb=gaussian_filter(gray(b),7)
    y,x=grid(ga.shape)
    g0=relative_gain(a,b)
    valid=(ga>.035)&(gb>.035)&(maximum_filter(a.max(axis=2),size=13)<.985)&(maximum_filter(b.max(axis=2),size=13)<.985)
    keep=valid[::8,::8]
    if np.count_nonzero(keep)<64:return np.full(ga.shape,g0)
    sy=y[::8,::8][keep];sx=x[::8,::8][keep]
    design=np.stack((np.ones_like(sx),sx,sy),axis=-1)
    z=np.log(gb[::8,::8][keep])-np.log(ga[::8,::8][keep])
    beta=np.linalg.lstsq(design,z,rcond=None)[0]
    for _ in range(4):
        d=z-design@beta
        mid=np.median(d);mad=1.4826*np.median(np.abs(d-mid))
        h=max(.02,1.345*mad)
        w=np.sqrt(np.minimum(1,h/np.maximum(abs(d),1e-7)))
        beta=np.linalg.lstsq(design*w[:,None],z*w,rcond=None)[0]
    # Do not fit a spatial gradient when the estimated spatial variation is weak.
    if abs(beta[1])+abs(beta[2])<.055:return np.full(ga.shape,g0)
    field=np.exp(beta[0]+beta[1]*x+beta[2]*y)
    return np.clip(field,.4,2.5)

def scene(job):
    cfg,path,idx=job
    a,b,ref,_,_=focus_pair(path/cfg['file'],cfg['sha256'],idx)
    rows=[];rng=np.random.default_rng(np.random.SeedSequence([SEED,idx]))
    da=rng.normal(0,2/255,a.shape);db=rng.normal(0,6/255,b.shape)
    an=np.clip(a+da,0.,1.)
    for c in CASES:
        t=truth_field(a.shape[:2],c)
        bn=np.clip(b*t[...,None]+db,0.,1.)
        methods=dict(global_method=np.full(t.shape,relative_gain(an,bn)),
                    affine_estimated=estimate_field(an,bn),oracle_spatial=t)
        for name in METHODS:
            scale=methods['global_method' if name=='global' else name]
            corrected=np.clip(bn/scale[...,None],0.,1.)
            result,_=fuse_linear_pair(an,corrected,gain=1.,radius=3)
            rows.append(dict(scene=cfg['file'],condition=c,method=name,psnr=float(psnr(ref,result)),
                ssim=ssim_luma(ref,result),gain_log_mae=float(np.mean(np.abs(np.log(scale)-np.log(t)))),
                clip_fraction=float(np.mean(bn.max(axis=2)>=.998))))
    return rows

def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)

def run(a):
    data=a.data/'manifest.json';x=json.loads(data.read_text());assert len(x)==24
    work=[(s,i+1) for i,s in enumerate(x) if i%2==1]
    p=a.output/'protocol.json';f=a.output/'metrics.csv'
    state=dict(split='external_photos_exploratory_spatial_exposure',scene_count=len(work),seed=SEED,conditions=list(CASES),
        methods=list(METHODS),manifest_sha256=sha(data),source_sha256=sha(Path(__file__)),
        note='Gain maps vary before common downstream fusion. Inputs are digitally defocused; no learned fitting or real local lighting claim. Spatial oracle is diagnostic only.')
    if p.exists():
        c=json.loads(p.read_text());assert all(c[k]==v for k,v in state.items())
        if c['status']=='complete':assert sha(f)==c['metrics_sha256'];return
    else:save(p,dict(status='running',**state))
    previous={};fields=None
    if f.exists() and f.stat().st_size:
        with f.open() as h:
            rd=csv.DictReader(h);fields=rd.fieldnames
            for r in rd:previous.setdefault(r['scene'],[]).append(r)
    done={s:v for s,v in previous.items() if len(v)==9 and len({(r['condition'],r['method']) for r in v})==9}
    if len(done)!=len(previous):
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fields);w.writeheader()
            for v in done.values():w.writerows(v)
    with ProcessPoolExecutor(a.workers) as pool,f.open('a',newline='') as h:
        jobs={pool.submit(scene,(s,a.data,i)):s['file'] for s,i in work if s['file'] not in done}
        for job in as_completed(jobs):
            sid=jobs[job];rr=job.result();assert len(rr)==9
            if fields is None:fields=list(rr[0]);csv.DictWriter(h,fields).writeheader()
            csv.DictWriter(h,fields).writerows(rr);h.flush();os.fsync(h.fileno());done[sid]=rr
            print(sid,len(done),flush=True)
    rows=[r for v in done.values() for r in v];assert len(rows)==108
    out={}
    for c in CASES:
        out[c]={m:{k:float(np.mean([float(r[k]) for r in rows if r['condition']==c and r['method']==m]))
            for k in ('psnr','ssim','gain_log_mae','clip_fraction')} for m in METHODS}
    save(a.output/'summary.json',dict(scene_count=len(work),by_condition=out))
    save(p,dict(status='complete',rows=len(rows),metrics_sha256=sha(f),**state))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    assert np.all(np.isfinite(estimate_field(np.ones((64,81,3))*.34,np.ones((64,81,3))*.4)))
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
