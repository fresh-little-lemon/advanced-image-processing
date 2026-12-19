"""Active exploration of spatially varying noise, on development photos only."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark import ROOT, np, read_scene, predictions, psnr, sha, estimate_crossfit, relative_gain
from local_noise import spatial_variance, fuse_local, LUMA_NORM

CONDITIONS=('clean','stationary','horizontal_noise','vertical_noise','checker_noise')


def perturb(a,b,mode,seed,i):
    rng=np.random.default_rng(np.random.SeedSequence([seed,i]))
    h,w=a.shape[:2]; yy,xx=np.ogrid[:h,:w]
    if mode=='clean':
        sa=np.zeros((h,w)); sb=sa.copy()
    elif mode=='stationary':
        sa=np.full((h,w),2.); sb=np.full((h,w),12.)
    else:
        u=(yy-h/2)/max(1,h*.10); v=(xx-w/2)/max(1,w*.10)
        field={'horizontal_noise':np.tanh(v)+np.zeros_like(u),
               'vertical_noise':np.tanh(u)+np.zeros_like(v),
               'checker_noise':np.tanh(u)*np.tanh(v)}[mode]
        sa=7+5*field; sb=7-5*field
    sa,sb=sa/255,sb/255
    aobs=np.clip(a+sa[...,None]*rng.standard_normal(a.shape),0.,1.)
    bobs=np.clip(b+sb[...,None]*rng.standard_normal(b.shape),0.,1.)
    return aobs,bobs,(LUMA_NORM*sa)**2,(LUMA_NORM*sb)**2


def task(job):
    scene,data,seed,conds=job
    x=read_scene(scene,data); sid=scene['scene_id']
    rows=[]
    for mode in conds:
        a,b,va,vb=perturb(x['A'],x['B'],mode,seed,int(sid[-3:]))
        g=relative_gain(a,b);sigmas,info=estimate_crossfit(a,b)
        v=spatial_variance(a,b,sigmas)
        methods=dict(predictions(a,b,['gff_gain_r','r100','r111']))
        methods['uniform_independent']=fuse_local(a,b,g,*[np.full(va.shape,s*s) for s in sigmas])
        methods['local_crossfit']=fuse_local(a,b,g,*v)
        methods['local_oracle_added_only']=fuse_local(a,b,g,va,vb)
        for method,im in methods.items():
            rows.append(dict(scene=sid,condition=mode,seed=seed,method=method,
                             psnr=float(psnr(x['GT'],im)),mae=float(np.mean(abs(x['GT']-im)))))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seed',type=int,default=20261249)
    p.add_argument('--conditions',nargs='+',default=CONDITIONS,choices=CONDITIONS)
    args=p.parse_args()
    manifest=ROOT/'data/manifests/validation_v1.json'
    scenes=json.loads(manifest.read_text())
    assert len(scenes)==26 and all(s['split']=='validation' for s in scenes)
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=dict(status='running',manifest=manifest.name,manifest_sha256=sha(manifest),
      source_sha256={str(Path(f).name):sha(f) for f in (Path(__file__),Path(__file__).with_name('local_noise.py'),
        Path(__file__).with_name('benchmark.py'),Path(__file__).with_name('refinement.py'))},
      seed=args.seed,conditions=list(args.conditions),scene_count=len(scenes),
      purpose='development-only spatial-noise exploration; r111 still frozen in primary holdout')
    prot=args.output/'protocol.json'
    prot.write_text(json.dumps(protocol,indent=2)+'\n')
    scores=args.output/'metrics.csv'
    with ProcessPoolExecutor(args.workers) as pool, scores.open('w',newline='') as f:
        writer=None
        for rows in pool.map(task,[(s,args.data,args.seed,args.conditions) for s in scenes]):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows); f.flush()
            print(rows[0]['scene'],flush=True)
    protocol.update(status='complete',metrics_sha256=sha(scores))
    prot.write_text(json.dumps(protocol,indent=2)+'\n')
