"""Development-only sweep across gain and noise tested one factor at a time."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark import ROOT,np,read_scene,predictions,psnr

METHODS=('gff_linear','gff_gain_r','001','r101','r111')
SETS=(('gain', (.55,.65,.8,.9,.96,1.,1.04,1.10,1.25,1.5,1.7,2.)),
      ('noise', (0.,2.,4.,6.,8.,11.,14.,18.)))


def run(job):
    scene,root=job
    x=read_scene(scene,root)
    a,b,ref=x['A'],x['B'],x['GT']
    rng=np.random.default_rng(np.random.SeedSequence([20261244,int(scene['scene_id'][-3:])]))
    noise_b=rng.standard_normal(b.shape)
    rows=[]
    for stress,values in SETS:
        for value in values:
            obs=np.clip(value*b if stress=='gain' else b+noise_b*value/255,0,1)
            for method,pred in predictions(a,obs,METHODS):
                rows.append(dict(scene=scene['scene_id'],axis=stress,value=value,method=method,
                                 psnr=float(psnr(ref,pred)),clip=float((obs.max(2)>=.998).mean())))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    manifest=json.loads((ROOT/'data/manifests/validation_v1.json').read_text())
    # Sort by ID then take every fourth scene; no method outcomes are used.
    scenes=sorted(manifest,key=lambda s:s['scene_id'])[::4]
    with args.output.open('x',newline='') as f, ProcessPoolExecutor(args.workers) as pool:
        w=None
        for rows in pool.map(run,[(s,args.data) for s in scenes]):
            if w is None:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
            w.writerows(rows);f.flush()
            print(rows[0]['scene'],flush=True)
