"""Cross-photo-collection check with deterministic synthetic focus masks.

Source PNGs: https://r0k.us/graphics/kodak/ (Kodak Lossless True Color Image Suite,
converted and archived by Rich Franzen). The synthetic dual-focus transform
below is not a captured optical or RAW benchmark. No parameters are fitted.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from PIL import Image
from scipy.ndimage import gaussian_filter

from benchmark import np,sha,decode_srgb,relative_gain,estimate_crossfit,psnr,ssim_luma
from baselines_gff import GFFConfig,fuse_gff
import denoise_baseline as nlm
from refinement import refined
from hybrid_gff_study import repair_b

CASES={'clean':(1.,0.,0.),'strong_B_noise':(1.,0.,10.),'brighter_B_and_noise':(1.5,2.,7.)}
METHODS=('gain_gff','r111','blind_denoise_gff','hybrid_radius5','hybrid_radius3')
NORM=float(np.linalg.norm([.299,.587,.114]))
GFF=GFFConfig(profile='continuous_shared_gray')
SEED=20261296

def focus_pair(path,checksum,idx):
    assert sha(path)==checksum
    with Image.open(path) as im:
        rgb=np.asarray(im.convert('RGB'),dtype=float)/255
    ref=decode_srgb(rgb)
    blur=gaussian_filter(ref,sigma=(2.4,2.4,0))
    h,w=ref.shape[:2]
    y,x=np.ogrid[-1:1:complex(h),-1:1:complex(w)]
    theta=(idx%4)*np.pi/4
    v=np.cos(theta)*x+np.sin(theta)*y+0.16*np.sin(4*y+idx/3)
    mask=.5+.5*np.tanh(v/.07)
    target=mask>.5; include=abs(mask-.5)>.4
    p=mask[...,None]
    return p*ref+(1-p)*blur,(1-p)*ref+p*blur,ref,target,include

def denoise_at(a,b,sa,sb,radius):
    old=nlm.SEARCH_RADIUS;nlm.SEARCH_RADIUS=radius
    try:return nlm.denoise_nlm(a,sa),nlm.denoise_nlm(b,sb)
    finally:nlm.SEARCH_RADIUS=old

def methods(a,b):
    g=relative_gain(a,b);bn=np.clip(b/g,0,1)
    sigmas,_=estimate_crossfit(a,b)
    z,d=fuse_gff([a,bn],GFF,return_diagnostics=True)
    yield 'gain_gff',z,d['detail_weights'][0]
    z,w=refined(a,b,g,sigmas,True,True,return_details=True)
    yield 'r111',z,w
    for r in (5,3):
        da,db=denoise_at(a,bn,sigmas[0]/NORM,sigmas[1]/(g*NORM),r)
        if r==5:
            z,d=fuse_gff([da,db],GFF,return_diagnostics=True)
            yield 'blind_denoise_gff',z,d['detail_weights'][0]
        repaired=repair_b(da,b,db,g)
        z,d=fuse_gff([da,repaired],GFF,return_diagnostics=True)
        yield f'hybrid_radius{r}',z,d['detail_weights'][0]

def evaluate(job):
    row,base,idx=job
    scene=row['file'].split('.')[0]
    a,b,gt,mask,use=focus_pair(base/row['file'],row['sha256'],idx)
    rows=[]
    for j,(c,(g,sa,sb)) in enumerate(CASES.items()):
        n=np.random.default_rng(np.random.SeedSequence([SEED,idx,j]))
        a0=np.clip(a+n.normal(0,sa/255,a.shape),0,1) if sa else a
        b0=np.clip(g*b+n.normal(0,sb/255,b.shape),0,1) if sb else np.clip(g*b,0,1)
        for m,estimate,w in methods(a0,b0):
            rows.append(dict(scene=scene,condition=c,method=m,psnr=float(psnr(gt,estimate)),
                         ssim=ssim_luma(gt,estimate),focus_accuracy=float(np.mean((w[use]>.5)==mask[use])),
                         bright_B_fraction=float(np.mean(b0.max(axis=2)>=.998))))
    return rows

def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)

def run(a):
    manifest=a.data/'manifest.json'; scenes=json.loads(manifest.read_text())
    assert len(scenes)==24 and len({r['sha256'] for r in scenes})==24
    f=a.output/'metrics.csv';p=a.output/'protocol.json'
    header=dict(split='external_photographs_synthetic_focus',scene_count=24,manifest_sha256=sha(manifest),
                seed=SEED,conditions={k:list(v) for k,v in CASES.items()},methods=list(METHODS),
                sources_sha256={Path(__file__).name:sha(Path(__file__)), 'denoise_baseline.py':sha(Path(__file__).with_name('denoise_baseline.py')),
                                'hybrid_gff_study.py':sha(Path(__file__).with_name('hybrid_gff_study.py'))},
                blur_sigma=2.4,focus_mask='Fixed smooth curves, score source selection only where complementary focus mask exceeds 0.9 or below 0.1',
                source='https://r0k.us/graphics/kodak/')
    if p.exists():
       prev=json.loads(p.read_text());assert all(prev[k]==v for k,v in header.items())
       if prev['status']=='complete': assert sha(f)==prev['metrics_sha256'];return
    else:save(p,dict(status='running',**header))
    done={};fs=None
    if f.exists() and f.stat().st_size:
        with f.open() as h:
            rr=csv.DictReader(h);fs=rr.fieldnames
            for r in rr:
                if r.get('scene'):done.setdefault(r['scene'],[]).append(r)
        kept={key:v for key,v in done.items() if len(v)==15 and len({(r['condition'],r['method']) for r in v})==15}
        if len(kept)!=len(done):
            with f.open('w',newline='') as h:
                w=csv.DictWriter(h,fs);w.writeheader()
                for v in kept.values():w.writerows(v)
            done=kept
    with ProcessPoolExecutor(a.workers) as pool,f.open('a',newline='') as h:
        pending={pool.submit(evaluate,(r,a.data,i+1)):r['file'].split('.')[0]
                 for i,r in enumerate(scenes) if r['file'].split('.')[0] not in done}
        for task in as_completed(pending):
            sid=pending[task];rr=task.result();assert len(rr)==15
            if fs is None:fs=list(rr[0]);csv.DictWriter(h,fs).writeheader()
            csv.DictWriter(h,fs).writerows(rr);h.flush();os.fsync(h.fileno());done[sid]=rr
            print(sid,len(done),flush=True)
    rows={(r['scene'],r['condition'],r['method']):r for rs in done.values() for r in rs}
    assert len(rows)==360
    ids=sorted(done);bs=np.random.default_rng(646).integers(0,24,(10000,24))
    summary={}
    for c in CASES:
        tab={}
        for m in METHODS:
            v=[rows[i,c,m] for i in ids]
            tab[m]={k:float(np.mean([float(r[k]) for r in v])) for k in ('psnr','ssim','focus_accuracy')}
        for m in ('r111','hybrid_radius5','hybrid_radius3'):
            d=np.array([float(rows[i,c,m]['psnr'])-float(rows[i,c,'blind_denoise_gff']['psnr']) for i in ids])
            tab[m]['delta_vs_blind_gff']=float(d.mean())
            tab[m]['paired_ci']=np.quantile(d[bs].mean(1),[.025,.975]).tolist()
        summary[c]=tab
    save(a.output/'summary.json',dict(scene_count=24,by_condition=summary))
    save(p,dict(status='complete',rows=360,metrics_sha256=sha(f),**header))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
