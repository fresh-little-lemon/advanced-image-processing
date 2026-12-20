"""Development study: compose blind denoising, GFF, and censored reconstruction.

GFF's weights are fixed before repairing clipped B channels. Compare repair
at reconstruction only with repair before saliency/weight estimation. The
extension is separate from the previously frozen r111 experiment.
"""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import uniform_filter

from benchmark import setup_run,np,read_scene,degrade,psnr,ssim_luma,relative_gain,estimate_crossfit,sha
from baselines_gff import GFFConfig,fuse_gff
from denoise_baseline import denoise_nlm
from refinement import refined

MODES=('clean','bright_b','bright_b_noise','dark_b_noise')
NORM=float(np.linalg.norm([.299,.587,.114]))


def repair_b(a,b,bd,g):
    """Saturated B gives a lower bound in the first image's exposure scale."""
    if g<=1.:
        return bd
    return np.where(b>=.998,np.maximum.reduce([bd,a,b/g]),bd)


def reconstruct(a,b,weights,base_size):
    out=np.zeros_like(a)
    for i,image in enumerate((a,b)):
        base=uniform_filter(image,size=(base_size,base_size,1),mode='nearest')
        out+=weights['base_weights'][i][...,None]*base+weights['detail_weights'][i][...,None]*(image-base)
    return np.clip(out,0,1)


def evaluate(job):
    s,data,seed=job
    x=read_scene(s,data); sid=s['scene_id'];gt=x['GT'];rows=[]
    cfg=GFFConfig(profile='continuous_shared_gray')
    for c in MODES:
        a,b=degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        g=relative_gain(a,b);sigmas,_=estimate_crossfit(a,b)
        p=refined(a,b,g,sigmas,support=True,correction=True)
        da=denoise_nlm(a,sigmas[0]/NORM)
        db=denoise_nlm(np.clip(b/g,0,1),sigmas[1]/(g*NORM))
        base,w=fuse_gff([da,db],cfg,return_diagnostics=True)
        r=repair_b(da,b,db,g)
        if np.array_equal(r,db):
            post=pre=base
        else:
            np.testing.assert_allclose(reconstruct(da,db,w,cfg.base_size),base,rtol=1e-12,atol=1e-12)
            post=reconstruct(da,r,w,cfg.base_size)
            pre=fuse_gff([da,r],cfg)
        for m,pred in [('r111',p),('denoise_gff',base),('repair_after_gff_weights',post),
                       ('repair_before_gff_weights',pre)]:
            rows.append(dict(scene=sid,condition=c,method=m,seed=seed,psnr=float(psnr(gt,pred)),
                             ssim=ssim_luma(gt,pred),mae=float(np.mean(abs(gt-pred)))))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('demo','dev'),default='demo')
    p.add_argument('--data',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261283)
    a=p.parse_args()
    try:
        manifest,scenes,data=setup_run(a.split,a.data,a.output)
    except (ValueError, FileExistsError) as error:
        p.error(str(error))
    proto=a.output/'protocol.json'; f=a.output/'metrics.csv'
    state=dict(status='running',split=a.split,scene_count=len(scenes),
               manifest_sha256=sha(manifest),method_file_sha256=sha(Path(__file__)),
               seed=a.seed,conditions=list(MODES),setting='Same denoising; change where censored-channel repair enters GFF')
    proto.write_text(json.dumps(state,indent=2)+'\n')
    rows=[]
    with ProcessPoolExecutor(a.workers) as pool,f.open('w',newline='') as h:
        wr=None
        for batch in pool.map(evaluate,[(s,data,a.seed) for s in scenes]):
            if wr is None:
                wr=csv.DictWriter(h,fieldnames=batch[0]);wr.writeheader()
            wr.writerows(batch);h.flush();rows.extend(batch)
            print(batch[0]['scene'], len(rows), flush=True)
    assert len(rows)==len(scenes)*len(MODES)*4
    state.update(status='complete',rows=len(rows),metrics_sha256=sha(f))
    proto.write_text(json.dumps(state,indent=2)+'\n')
