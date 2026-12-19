"""Screen whether range weighting avoids smearing an illumination boundary."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter

from benchmark import psnr,ssim_luma,gray,sha,relative_gain
from kodak24_transfer import focus_pair
from fuse_hybrid_pair import fuse_linear_pair
from local_exposure_audit import estimate_field,grid
from local_exposure_residual import smooth_residual

CASES=('curved_step','smooth_transition')
METHODS=('global','affine','spatial_only','range_weighted','oracle')
SEED=20261293

def map_and_mask(shape,idx,condition):
    y,x=grid(shape)
    # The signed approximate distance changes across photographs.
    theta=np.pi*(idx%5)/10
    dist=np.cos(theta)*x+np.sin(theta)*y-.16*np.sin(4*y+.13*idx)
    if condition=='curved_step':
        log_gain=-.05-.38*(dist>.08)
    else:
        log_gain=-.05-.19*(1+np.tanh((dist-.08)/.21))
    return np.exp(log_gain),abs(dist-.08)<.048,abs(dist-.08)>.10

def range_weighted(a,b,g0):
    q,r=gaussian_filter(gray(a),7),gaussian_filter(gray(b),7)
    good=(q>.035)&(r>.035)&(maximum_filter(a.max(axis=2),13)<.985)&(maximum_filter(b.max(axis=2),13)<.985)
    if int(good.sum())<1500:return g0
    z=np.log(np.maximum(r,1e-4))-np.log(np.maximum(q,1e-4))-np.log(g0)
    if np.median(abs(z[good]))<.031:return g0
    z=np.clip(z,-.32,.32)
    weights=good*np.clip(np.minimum(q,r)/.10,0.,1.)
    centers=np.linspace(-.32,.32,9)
    numer=[];denom=[]
    for mid in centers:
        w=weights*np.exp(-.5*((z-mid)/.09)**2)
        denom.append(gaussian_filter(w,32))
        numer.append(gaussian_filter(w*z,32))
    pos=(z+.32)/.08
    low=np.minimum(np.floor(pos).astype(int),7)
    alpha=np.clip(pos-low,0,1)
    select=lambda seq,k:np.take_along_axis(np.stack(seq),k[None,...],axis=0)[0]
    den=(1-alpha)*select(denom,low)+alpha*select(denom,low+1)
    num=(1-alpha)*select(numer,low)+alpha*select(numer,low+1)
    change=np.where((den>.13)&good,num/np.maximum(den,1e-8),0.)
    return np.clip(g0*np.exp(change),.4,2.5)

def per_image(job):
    row,data,i=job
    a,b,gt,_,_=focus_pair(data/row['file'],row['sha256'],i)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
    aa=np.clip(a+rng.normal(0,2/255,a.shape),0,1)
    n=rng.normal(0,6/255,b.shape)
    crop=(slice(20,-20),slice(20,-20)); rows=[]
    for cond in CASES:
        truth,near,far=map_and_mask(aa.shape[:2],i,cond)
        bb=np.clip(b*truth[...,None]+n,0,1)
        af=estimate_field(aa,bb)
        maps={'global':np.full(truth.shape,relative_gain(aa,bb)),'affine':af,
              'spatial_only':smooth_residual(aa,bb,af),'range_weighted':range_weighted(aa,bb,af),
              'oracle':truth}
        already=[]
        for m in METHODS:
            g=maps[m]
            out=None
            for q,z in already:
                if np.array_equal(q,g):out=z;break
            if out is None:
                out,_=fuse_linear_pair(aa,np.clip(bb/g[...,None],0,1),gain=1,radius=3)
                already.append((g,out))
            error=(out[crop]-gt[crop])**2
            rows.append(dict(scene=row['file'],condition=cond,method=m,psnr=float(psnr(gt[crop],out[crop])),
              ssim=ssim_luma(gt[crop],out[crop]),near_rmse=float(np.sqrt(error[near[crop]].mean())),
              far_rmse=float(np.sqrt(error[far[crop]].mean())),
              gain_log_mae=float(np.mean(np.abs(np.log(g[crop])-np.log(truth[crop]))))))
    return rows

def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)

def run(a):
    m=a.data/'manifest.json';scenes=json.loads(m.read_text());assert len(scenes)==24
    work=[(s,i+1) for i,s in enumerate(scenes) if i%2==1]
    path=a.output/'protocol.json';f=a.output/'metrics.csv'
    opts=dict(split='synthetic_exposure_boundary',scene_count=len(work),seed=SEED,conditions=list(CASES),methods=list(METHODS),
         crop_pixels=20,source_sha256=sha(Path(__file__)),manifest_sha256=sha(m),
         note='New fixed curved and smooth fields on Kodak photos; downstream equal-gain fusion fixed; spatial-only and range-weighted alternatives are post-primary diagnostics.')
    if path.exists():
        old=json.loads(path.read_text());assert all(old[k]==v for k,v in opts.items())
        if old['status']=='complete':assert old['metrics_sha256']==sha(f);return
    else:save(path,dict(status='running',**opts))
    cached={};fields=None
    if f.exists() and f.stat().st_size:
        with f.open() as h:
            read=csv.DictReader(h);fields=read.fieldnames
            for r in read:cached.setdefault(r['scene'],[]).append(r)
    done={s:rr for s,rr in cached.items() if len(rr)==10 and len({(r['condition'],r['method']) for r in rr})==10}
    if len(done)!=len(cached):
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=fields);w.writeheader()
            for rows in done.values():w.writerows(rows)
    with f.open('a',newline='') as h,ProcessPoolExecutor(a.workers) as pool:
        jobs={pool.submit(per_image,(s,a.data,i)):s['file'] for s,i in work if s['file'] not in done}
        for j in as_completed(jobs):
            sid=jobs[j];rr=j.result();assert len(rr)==10
            if fields is None:fields=list(rr[0]);csv.DictWriter(h,fields).writeheader()
            csv.DictWriter(h,fields).writerows(rr);h.flush();os.fsync(h.fileno());done[sid]=rr
            print(sid,len(done),flush=True)
    rows=[r for v in done.values() for r in v];assert len(rows)==120
    out={c:{m:{k:float(np.mean([float(r[k]) for r in rows if r['condition']==c and r['method']==m]))
              for k in ('psnr','ssim','near_rmse','far_rmse','gain_log_mae')} for m in METHODS} for c in CASES}
    save(a.output/'summary.json',dict(scene_count=12,by_condition=out))
    save(path,dict(status='complete',rows=len(rows),metrics_sha256=sha(f),**opts))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
