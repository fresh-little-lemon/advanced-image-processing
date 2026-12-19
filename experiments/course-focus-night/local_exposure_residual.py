"""Exploratory smooth residual over affine gain; downstream fusion is fixed."""
from pathlib import Path
import argparse
import csv
import fcntl
import json
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter

from benchmark import psnr,ssim_luma,gray,sha,relative_gain
from local_exposure_audit import estimate_field,grid
from kodak24_transfer import focus_pair
from fuse_hybrid_pair import fuse_linear_pair

MODES=('uniform','smooth_shadow','illumination_step')
METHODS=('global','affine','smooth_residual','oracle')
SEED=20261279

def field(shape,c,idx):
    y,x=grid(shape)
    if c=='uniform':return np.full(shape,1.07)
    if c=='smooth_shadow':
        phase=idx*2*np.pi/24
        cy,cx=.28*np.cos(phase),.30*np.sin(phase)
        q=.16+.11*(idx%3)/2
        return np.exp(-.02-.51*np.exp(-((x-cx)**2+(y-cy)**2)/q))
    if c=='illumination_step':return np.exp(-.04-.40*(x+.22*y>.10))
    raise ValueError(c)

def smooth_residual(a,b,g0):
    low_a=gaussian_filter(gray(a),7);low_b=gaussian_filter(gray(b),7)
    good=(low_a>.035)&(low_b>.035)&(maximum_filter(a.max(axis=2),size=13)<.985)&(maximum_filter(b.max(axis=2),size=13)<.985)
    if good.sum()<1500:return g0
    z=np.log(np.maximum(low_b,1e-4))-np.log(np.maximum(low_a,1e-4))-np.log(g0)
    # Guard a matched or well-explained affine reference before fitting spatially.
    if np.median(abs(z[good]))<.031:return g0
    weights=good.astype(float)*np.clip(np.minimum(low_a,low_b)/.10,0,1)
    den=gaussian_filter(weights,32)
    num=gaussian_filter(weights*np.clip(z,-.32,.32),32)
    correction=np.where(den>.38,num/np.maximum(den,1e-8),0.)
    return np.clip(g0*np.exp(correction),.4,2.5)

def evaluate(job):
    info,data,i=job
    a,b,gt,_,_=focus_pair(data/info['file'],info['sha256'],i)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
    aa=np.clip(a+rng.normal(0,2/255,a.shape),0,1)
    noise=rng.normal(0,6/255,b.shape)
    rows=[]
    roi=(slice(20,-20),slice(20,-20))
    for c in MODES:
        g=field(a.shape[:2],c,i)
        bb=np.clip(g[...,None]*b+noise,0,1)
        af=estimate_field(aa,bb)
        vals=dict(global_method=np.full(g.shape,relative_gain(aa,bb)),affine=af,
                  smooth_residual=smooth_residual(aa,bb,af),oracle=g)
        outputs=[]
        for name in METHODS:
            q=vals['global_method' if name=='global' else name]
            z=None
            for prev,fp in outputs:
                if np.array_equal(q,prev):z=fp;break
            if z is None:
                z,_=fuse_linear_pair(aa,np.clip(bb/q[...,None],0,1),gain=1,radius=3)
                outputs.append((q,z))
            rows.append(dict(scene=info['file'],condition=c,method=name,psnr=float(psnr(gt[roi],z[roi])),
                             ssim=ssim_luma(gt[roi],z[roi]),gain_log_mae=float(np.mean(abs(np.log(q[roi])-np.log(g[roi]))))))
    return rows

def save(path,x):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(path)

def run(a):
    m=a.data/'manifest.json';payload=json.loads(m.read_text());assert len(payload)==24
    scenes=[(s,i+1) for i,s in enumerate(payload) if i%2==0]
    p=a.output/'protocol.json'; f=a.output/'metrics.csv'
    info=dict(status='running',split='synthetic_spatial_exposure_followup',scene_count=12,seed=SEED,conditions=list(MODES),
         methods=list(METHODS),manifest_sha256=sha(m),source_sha256=sha(Path(__file__)),crop_pixels=20,
         note='New fixed exposure fields on the alternate 12 Kodak photographs. Not captured illumination; a known map is a diagnostic reference only; fusion stays fixed.')
    if p.exists():
        old=json.loads(p.read_text());assert all(old[k]==v for k,v in info.items() if k!='status')
        if old['status']=='complete':assert sha(f)==old['metrics_sha256'];return
    else:save(p,info)
    done={};fields=None
    if f.exists() and f.stat().st_size:
        with f.open() as h:
            rr=csv.DictReader(h);fields=rr.fieldnames
            for row in rr:done.setdefault(row['scene'],[]).append(row)
        ok={k:x for k,x in done.items() if len(x)==12 and len({(r['condition'],r['method']) for r in x})==12}
        if len(ok)!=len(done):
            with f.open('w',newline='') as h:
                w=csv.DictWriter(h,fields);w.writeheader()
                for x in ok.values():w.writerows(x)
            done=ok
    with f.open('a',newline='') as h, ProcessPoolExecutor(a.workers) as pool:
        jobs={pool.submit(evaluate,(s,a.data,i)):s['file'] for s,i in scenes if s['file'] not in done}
        for job in as_completed(jobs):
            s=jobs[job];rows=job.result();assert len(rows)==12
            if fields is None:fields=list(rows[0]);csv.DictWriter(h,fields).writeheader()
            csv.DictWriter(h,fields).writerows(rows);h.flush();os.fsync(h.fileno());done[s]=rows
            print(s,len(done),flush=True)
    rows=[r for x in done.values() for r in x];assert len(rows)==144
    h={}
    for c in MODES:
        h[c]={m:{k:float(np.mean([float(r[k]) for r in rows if r['condition']==c and r['method']==m]))
              for k in ('psnr','ssim','gain_log_mae')} for m in METHODS}
    save(a.output/'summary.json',dict(scene_count=12,by_condition=h))
    info.update(status='complete',rows=len(rows),metrics_sha256=sha(f));save(p,info)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
