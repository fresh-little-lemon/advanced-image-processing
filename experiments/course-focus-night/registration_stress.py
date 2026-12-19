"""Separate alignment precondition audit with known integer translations."""
import argparse
import csv
import json
import fcntl
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.ndimage import gaussian_filter

from benchmark import psnr,ssim_luma,sha,gray
from kodak24_transfer import focus_pair
from fuse_hybrid_pair import fuse_linear_pair

SHIFTS=((0,0),(2,0),(3,-2),(4,3))
WINDOW=5
CROP=20
SEED=20261251
METHODS=('unregistered','estimated','known_shift')

def shift_reflect(x,dy,dx):
    p=max(abs(dx),abs(dy))
    if p==0:return x.copy()
    y=np.pad(x,((p,p),(p,p),(0,0)),mode='reflect')
    h,w=x.shape[:2]
    return y[p-dy:p-dy+h,p-dx:p-dx+w]

def estimate_translation(a,b):
    """Return the displacement present in b, to be undone for alignment."""
    m=WINDOW+6
    left=gaussian_filter(gray(a),2.4); right=gaussian_filter(gray(b),2.4)
    h,w=left.shape
    ref=left[m:h-m:4,m:w-m:4].ravel().copy();ref-=ref.mean()
    nr=np.linalg.norm(ref)
    if nr<1e-14:return 0,0
    scores=[]
    for dy in range(-WINDOW,WINDOW+1):
        for dx in range(-WINDOW,WINDOW+1):
            tmp=right[m+dy:h-m+dy:4,m+dx:w-m+dx:4].ravel().copy();tmp-=tmp.mean()
            den=nr*np.linalg.norm(tmp)
            s=float(np.dot(ref,tmp)/den) if den>1e-14 else -np.inf
            # Ties prefer smaller shift, then deterministic coordinates.
            scores.append((s,-abs(dy)-abs(dx),dy,dx))
    score,_,dy,dx=max(scores)
    return (dy,dx) if np.isfinite(score) else (0,0)

def per_scene(job):
    row,base,idx=job
    a,b,gt,_,_=focus_pair(base/row['file'],row['sha256'],idx)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,idx]))
    a0=np.clip(a+rng.normal(0,2/255,a.shape),0,1)
    b0=np.clip(b+rng.normal(0,6/255,b.shape),0,1)
    region=(slice(CROP,-CROP),slice(CROP,-CROP))
    out=[]
    for dy,dx in SHIFTS:
        shifted=shift_reflect(b0,dy,dx)
        ey,ex=estimate_translation(a0,shifted)
        aligned={'unregistered':(0,0),'estimated':(ey,ex),'known_shift':(dy,dx)}
        results={}
        for name in METHODS:
            y,x=aligned[name]
            if (y,x) not in results:results[y,x]=fuse_linear_pair(a0,shift_reflect(shifted,-y,-x),gain=1.,radius=3)[0]
            r=results[y,x][region]
            out.append(dict(scene=row['file'],dy=dy,dx=dx,estimated_dy=ey,estimated_dx=ex,method=name,
                            psnr=float(psnr(gt[region],r)),ssim=ssim_luma(gt[region],r)))
    return out

def save(path,v):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(path)

def run(a):
    manifest=a.data/'manifest.json'
    scenes=json.loads(manifest.read_text());assert len(scenes)==24
    selected=[(s,i+1) for i,s in enumerate(scenes) if i%2==0]
    p=a.output/'protocol.json'; f=a.output/'metrics.csv'
    settings=dict(split='external_photo_synthetic_registration',scene_count=len(selected),seed=SEED,
                  shifts=[list(v) for v in SHIFTS],source='Kodak24, synthetic focus/exposure as defined',
                  manifest_sha256=sha(manifest),source_sha256=sha(Path(__file__)),
                  crop_pixels=CROP,ncc_max_window=WINDOW,
                  noise='A=2/255, B=6/255 added before shift, same fields paired across shift conditions',
                  note='Integer whole-frame translation only; measured inside common support. No camera breathing, motion or local parallax tested.')
    if p.exists():
        old=json.loads(p.read_text());assert all(old[k]==v for k,v in settings.items())
        if old['status']=='complete':assert sha(f)==old['metrics_sha256'];return
    else:save(p,dict(status='running',**settings))
    existing={}; fields=None
    if f.exists() and f.stat().st_size:
        with f.open() as h:
            read=csv.DictReader(h);fields=read.fieldnames
            for r in read: existing.setdefault(r['scene'],[]).append(r)
    done={sid:r for sid,r in existing.items() if len(r)==12 and len({(z['dy'],z['dx'],z['method']) for z in r})==12}
    if list(done)!=list(existing):
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fields);w.writeheader()
            for rows in done.values():w.writerows(rows)
    with ProcessPoolExecutor(a.workers) as pool,f.open('a',newline='') as h:
        pending={pool.submit(per_scene,(s,a.data,i)):s['file'] for s,i in selected if s['file'] not in done}
        for future in as_completed(pending):
            sid=pending[future];rows=future.result();assert len(rows)==12
            if fields is None:fields=list(rows[0]);csv.DictWriter(h,fields).writeheader()
            csv.DictWriter(h,fields).writerows(rows);h.flush();os.fsync(h.fileno());done[sid]=rows
            print(sid,len(done),flush=True)
    samples=[r for v in done.values() for r in v];assert len(samples)==144
    by={}
    for dy,dx in SHIFTS:
        rows=[r for r in samples if (int(r['dy']),int(r['dx']))==(dy,dx)]
        means={m:float(np.mean([float(r['psnr']) for r in rows if r['method']==m])) for m in METHODS}
        est=[r for r in rows if r['method']=='estimated']
        count=sum((int(r['estimated_dy']),int(r['estimated_dx']))==(dy,dx) for r in est)
        by[f'{dy},{dx}']=dict(psnr=means,estimated_correct=count,photos=len(est),
                              recovered_db=means['estimated']-means['unregistered'],
                              oracle_recovered_db=means['known_shift']-means['unregistered'])
    save(a.output/'summary.json',dict(scene_count=len(selected),shifts=by))
    save(p,dict(status='complete',rows=len(samples),metrics_sha256=sha(f),**settings))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    # Sign/unit test for the estimated and inverse shift on a textured fixture.
    image=np.random.default_rng(15).random((81,97,3))
    for dy,dx in SHIFTS:
        moved=shift_reflect(image,dy,dx)
        assert estimate_translation(image,moved)==(dy,dx)
        assert np.array_equal(shift_reflect(moved,-dy,-dx)[8:-8,8:-8],image[8:-8,8:-8])
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
