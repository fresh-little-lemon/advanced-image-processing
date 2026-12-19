"""Development-only: isolate focus selection from final noise suppression."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import laplace

from benchmark import ROOT, np, degrade, read_scene, relative_gain, estimate_crossfit, psnr, sha, gray, CONDITIONS
from baselines_gff import GFFConfig, fuse_gff
from denoise_baseline import denoise_nlm
from refinement import refined

LUMA_NORM=float(np.linalg.norm([.299,.587,.114]))
MODES=('clean','noise_b_strong','equal_noise','dark_b_noise','bright_b_noise')


def after_selection(a,b,da,db,weight,g):
    """Keep raw-input weights. Only replace the samples being blended."""
    if g>1.:
        db=np.where(b>=.998,np.maximum.reduce([db,da,b/g]),db)
    return np.clip(weight[...,None]*da+(1.-weight[...,None])*db,0.,1.)

def scene_run(job):
    scene,data,seed=job
    x=read_scene(scene,data)
    sid=scene['scene_id']; rows=[]
    profile=GFFConfig(profile='continuous_shared_gray')
    for c in MODES:
        a,b=degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        g=relative_gain(a,b); estimate,_=estimate_crossfit(a,b)
        full,w=refined(a,b,g,estimate,support=True,correction=True,return_details=True)
        bn=np.clip(b/g,0,1)
        methods={'frozen_r111':full,'gain_gff':fuse_gff([a,bn],profile)}
        for label,sigma in [('estimated',(estimate[0]/LUMA_NORM,estimate[1]/(g*LUMA_NORM))),
                            ('known_injected',(CONDITIONS[c][1]/255,CONDITIONS[c][2]/(255*g)))]:
            da,db=denoise_nlm(a,sigma[0]),denoise_nlm(bn,sigma[1])
            methods['first_denoise_'+label]=fuse_gff([da,db],profile)
            methods['after_weights_'+label]=after_selection(a,b,da,db,w,g)
        for label, pred in methods.items():
            # Also measure high frequency error; penalize erased fine details and
            # residual noise, not just low-frequency brightness mismatches.
            d=laplace(gray(pred))-laplace(gray(x['GT']))
            rows.append(dict(scene=sid,condition=c,seed=seed,method=label,
                 psnr=float(psnr(x['GT'],pred)),detail_mse=float(np.mean(d[1:-1,1:-1]**2)),
                 mae=float(np.mean(abs(pred-x['GT'])))))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seed',type=int,default=20261219)
    a=p.parse_args()
    dev=ROOT/'data/manifests/validation_v1.json'
    scenes=sorted(json.loads(dev.read_text()),key=lambda s:s['scene_id'])[::3]
    assert all(s['split']=='validation' for s in scenes)
    a.output.mkdir(parents=True,exist_ok=False)
    prot=a.output/'protocol.json'; scores=a.output/'metrics.csv'
    summary=dict(status='running',split='development_only',scene_count=len(scenes),
                 scene_ids=[s['scene_id'] for s in scenes],source_sha256=sha(Path(__file__)),
                 manifest_sha256=sha(dev),seed=a.seed,conditions=list(MODES),
                 study='Fix fusion weights, compare denoising before GFF and after source selection.')
    prot.write_text(json.dumps(summary,indent=2)+'\n')
    all_rows=[]
    with ProcessPoolExecutor(a.workers) as pool, scores.open('w',newline='') as f:
        w=None
        for rows in pool.map(scene_run,[(s,a.data,a.seed) for s in scenes]):
            if w is None:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
            w.writerows(rows);f.flush();all_rows.extend(rows)
            print(rows[0]['scene'],flush=True)
    stats={c:{k:{m:float(np.mean([r[m] for r in all_rows if r['condition']==c and r['method']==k]))
                 for m in ('psnr','mae','detail_mse')}
              for k in sorted({r['method'] for r in all_rows})} for c in MODES}
    (a.output/'summary.json').write_text(json.dumps(dict(means=stats,scene_count=len(scenes),seed=a.seed),indent=2)+'\n')
    summary.update(status='complete',rows=len(all_rows),metrics_sha256=sha(scores))
    prot.write_text(json.dumps(summary,indent=2)+'\n')
