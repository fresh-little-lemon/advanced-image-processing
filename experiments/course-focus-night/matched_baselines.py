"""Give the same frozen exposure preprocessing to other traditional baselines."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark import ROOT, np, read_scene, degrade, psnr, ssim_luma, sha, fuse, Config
from refinement import relative_gain
from pyramid_baseline import fuse_pyramid

CONDITIONS=('clean','noise_b_strong','dark_b','bright_b','dark_b_noise','bright_b_noise')
METHODS=('sml_gain_r','pyramid_gain_r')

def record(job):
    scene,data,seed=job
    sid=scene['scene_id']
    x=read_scene(scene,data)
    rows=[]
    for c in CONDITIONS:
        a,b=degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        rg=relative_gain(a,b)
        norm=np.clip(b/rg,0.,1.)
        for m,pred in zip(METHODS,(fuse(a,norm,Config(method='sml')),fuse_pyramid(a,norm))):
            rows.append(dict(scene=sid,condition=c,method=m,seed=seed,
                             psnr=float(psnr(x['GT'],pred)),mae=float(np.mean(abs(x['GT']-pred))),
                             ssim=ssim_luma(x['GT'],pred)))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--freeze',required=True,type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261219)
    a=p.parse_args()
    freeze=json.loads(a.freeze.read_text())
    assert freeze['selected'] in ('r100','r101','r110','r111','001') and freeze['dev_scene_count']==26
    manifest=ROOT/'data/manifests/test_v1.json'
    scenes=json.loads(manifest.read_text())
    assert len(scenes)==94 and all(x['split']=='test' for x in scenes)
    code=Path(__file__).parent
    from benchmark import CONDITIONS as all_cond
    proto=dict(status='running',split='test',scenes=len(scenes),seed=a.seed,manifest=manifest.name,
              manifest_sha256=sha(manifest),fine_tuning=False,methods=list(METHODS),
              conditions={c:all_cond[c] for c in CONDITIONS},freeze_sha256=sha(a.freeze),
              sources={p.name:sha(p) for p in [Path(__file__),code/'benchmark.py',
                 code/'refinement.py',code/'pyramid_baseline.py',ROOT/'src/reliable_focus/core.py']})
    a.output.mkdir(parents=True,exist_ok=False)
    p=a.output/'protocol.json'
    p.write_text(json.dumps(proto,indent=2)+'\n')
    scores=a.output/'metrics.csv'
    count=0
    t=time.monotonic()
    jobs=[(s,a.data,a.seed) for s in scenes]
    with ProcessPoolExecutor(a.workers) as pool,scores.open('w',newline='') as h:
        writer=None
        for rows in pool.map(record,jobs):
            if writer is None:
                writer=csv.DictWriter(h,fieldnames=rows[0]);writer.writeheader()
            writer.writerows(rows);h.flush()
            count+=len(rows)
            print(rows[0]['scene'],count,round(time.monotonic()-t,1),flush=True)
    assert count==94*len(CONDITIONS)*len(METHODS)
    proto.update(status='complete',rows=count,metrics_sha256=sha(scores))
    p.write_text(json.dumps(proto,indent=2)+'\n')
