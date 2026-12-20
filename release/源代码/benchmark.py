"""Scene-level benchmark. Development and held-out test never mix."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from PIL import __version__ as pillow_version
import scipy
from scipy.ndimage import gaussian_filter

from local_datasets import ROOT, MANIFESTS, COUNTS, setup_run

HERE=ROOT
from baselines_gff import GFFConfig, fuse_gff
from reliable_focus.core import Config, decode_srgb, encode_srgb, fuse, gray
from reliable_focus.io import read_rgb
from reliable_focus.metrics import psnr
from fusion import estimate_gain, weights_pair
from reliable_focus.crossfit_floor import estimate_crossfit
from refinement import relative_gain, refined

# (relative exposure of second image; sigma of RGB noise on A and B, in 1/255)
CONDITIONS = {
    'clean': (1., 0, 0),
    'noise_a': (1., 5, 0),
    'noise_b': (1., 0, 5),
    'noise_b_strong': (1., 0, 11),
    'equal_noise': (1., 5, 5),
    'dark_b': (.65, 0, 0),
    'bright_b': (1.7, 0, 0),
    'dark_b_noise': (.65, 2, 8),
    'bright_b_noise': (1.7, 2, 8),
}
FLAGS = {
    f'{i}{j}{k}': (bool(i), bool(j), bool(k))
    for i in (0,1) for j in (0,1) for k in (0,1)
}
REFINED = {'r'+k: v for k,v in FLAGS.items() if v[0]}
DEFAULT_METHODS = ['gff_author', 'gff_linear', 'sml', 'gff_gain', 'pyramid', 'gff_gain_r', *FLAGS, *REFINED]
MATCHED_METHODS = ['sml_gain_r', 'pyramid_gain_r', 'gff_gain_r', 'nlm_blind_gff_gain_r', 'r111']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_scene(scene, data):
    output={}
    for item in scene['files']:
        p=data/item['path']
        if sha(p)!=item['sha256']:
            raise RuntimeError(f'Scene file checksum mismatch: {p}')
        output[item['role']]=decode_srgb(read_rgb(p,profile_policy='encoded_ignore'))
    return output


def degrade(a,b,condition,seed,index):
    gain, sa, sb=CONDITIONS[condition]
    rng=np.random.default_rng(np.random.SeedSequence([seed,index]))
    # Regenerate the same two source noise fields for all conditions of a scene.
    obs_a=a if not sa else np.clip(a+rng.standard_normal(a.shape)*(sa/255),0,1)
    if not sa:
        # Advance the generator by the same count (not equivalent to discard
        # via bit_generator.advance, because the normal sampler may reject).
        rng.standard_normal(a.shape)
    obs_b=b if condition=='clean' else np.clip(gain*b+(rng.standard_normal(b.shape)*(sb/255) if sb else 0.),0,1)
    return obs_a,obs_b


def ssim_luma(a,b):
    x,y=gray(a),gray(b)
    conv=lambda a: gaussian_filter(a,1.5,radius=5,mode='reflect')
    xx,yy=conv(x),conv(y)
    v,w=np.maximum(conv(x*x)-xx*xx,0),np.maximum(conv(y*y)-yy*yy,0)
    cov=conv(x*y)-xx*yy
    z=(2*xx*yy+.01**2)*(2*cov+.03**2)/((xx*xx+yy*yy+.01**2)*(v+w+.03**2))
    return float(np.mean(z[5:-5,5:-5]))


def predictions(a,b,methods):
    g=estimate_gain(a,b) if any(m.startswith('1') or m=='gff_gain' for m in methods) else 1.
    rg=relative_gain(a,b) if any(m in REFINED or m in MATCHED_METHODS for m in methods) else 1.
    needs_sigma=any((m in FLAGS and FLAGS[m][2]) or (m in REFINED and REFINED[m][2]) or m=='nlm_blind_gff_gain_r' for m in methods)
    sigmas,info=estimate_crossfit(a,b) if needs_sigma else ((0.,0.),{})
    for m in methods:
        if m in FLAGS:
            gain,support,noise=FLAGS[m]
            scale=g if gain else 1.
            w,c=weights_pair(a,b,sigmas,support,noise,scale)
            pred=np.clip(w[...,None]*a+(1-w[...,None])*(b/scale),0,1)
        elif m in REFINED:
            _,support,noise=REFINED[m]
            pred=refined(a,b,rg,sigmas,support,noise)
        elif m=='gff_gain_r':
            pred=fuse_gff([a,np.clip(b/rg,0,1)],GFFConfig(profile='continuous_shared_gray'))
        elif m=='gff_author':
            pred=decode_srgb(fuse_gff([encode_srgb(a),encode_srgb(b)],GFFConfig(profile='author_aligned')))
        elif m=='gff_linear':
            pred=fuse_gff([a,b],GFFConfig(profile='continuous_shared_gray'))
        elif m=='gff_gain':
            pred=fuse_gff([a,np.clip(b/g,0,1)],GFFConfig(profile='continuous_shared_gray'))
        elif m=='pyramid':
            from pyramid_baseline import fuse_pyramid
            pred=fuse_pyramid(a,b)
        elif m=='sml':
            pred=fuse(a,b,Config(method='sml'))
        elif m=='sml_gain_r':
            pred=fuse(a,np.clip(b/rg,0,1),Config(method='sml'))
        elif m=='pyramid_gain_r':
            from pyramid_baseline import fuse_pyramid
            pred=fuse_pyramid(a,np.clip(b/rg,0,1))
        elif m=='nlm_blind_gff_gain_r':
            from denoise_baseline import denoise_nlm
            q_norm = float(np.linalg.norm([.299,.587,.114]))
            a_d=denoise_nlm(a,sigmas[0]/q_norm)
            b_d=denoise_nlm(np.clip(b/rg,0,1),sigmas[1]/(rg*q_norm))
            pred=fuse_gff([a_d,b_d],GFFConfig(profile='continuous_shared_gray'))
        else:
            raise ValueError(m)
        yield m,pred


def eval_scene(job):
    scene,data,conditions,methods,seed,split,score_ssim=job
    x=read_scene(scene,data)
    sid=scene['scene_id']
    n=int(sid.rsplit('-',1)[-1])
    rows=[]
    anchors={}
    for name in conditions:
        a,b=degrade(x['A'],x['B'],name,seed,n)
        for method,pred in predictions(a,b,methods):
            row=dict(scene=sid,condition=name,method=method,seed=seed)
            if split=='external':
                # Change relative to the method's output before added perturbation;
                # not a ground truth, and not a correctness comparison.
                if name=='clean':
                    anchors[method]=pred
                row['stability_mae']=float(np.mean(np.abs(anchors[method]-pred)))
            else:
                row['psnr']=float(psnr(x['GT'],pred))
                row['mae']=float(np.mean(abs(x['GT']-pred)))
                if score_ssim:
                    row['ssim']=ssim_luma(x['GT'],pred)
            rows.append(row)
    return sid,rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split',choices=('demo', *MANIFESTS),default='demo')
    ap.add_argument('--data',type=Path,help='Local image directory for a paper split; omit for demo.')
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=list(CONDITIONS))
    ap.add_argument('--methods',nargs='+',choices=tuple(dict.fromkeys(DEFAULT_METHODS+MATCHED_METHODS)),default=DEFAULT_METHODS)
    ap.add_argument('--seed',type=int,default=20261219)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--no-ssim',action='store_true')
    args=ap.parse_args()
    if args.split=='external' and args.conditions[0]!='clean':
        raise SystemExit('First external condition must be clean.')
    out=args.output
    if args.workers < 1:
        ap.error('--workers must be at least 1')
    try:
        manifest,scenes,data=setup_run(args.split,args.data,out)
    except (ValueError, FileExistsError) as error:
        ap.error(str(error))
    sources=[HERE/'fusion.py',HERE/'refinement.py',Path(__file__).resolve(),HERE/'local_datasets.py',HERE/'generate_demo.py',
             ROOT/'baselines_gff.py',ROOT/'reliable_focus/core.py',
             ROOT/'reliable_focus/crossfit_floor.py',
             ROOT/'reliable_focus/residual_floor.py',
             ROOT/'reliable_focus/diagnostic.py',
             ROOT/'reliable_focus/io.py',ROOT/'reliable_focus/metrics.py']
    if set(args.methods) & {'pyramid','pyramid_gain_r'}:
        sources.append(HERE/'pyramid_baseline.py')
    if 'nlm_blind_gff_gain_r' in args.methods:
        sources.append(HERE/'denoise_baseline.py')
    protocol=dict(status='running',split=args.split,scenes=len(scenes),methods=args.methods,
                  conditions={c:CONDITIONS[c] for c in args.conditions},seed=args.seed,
                  manifest=manifest.name,manifest_sha256=sha(manifest),
                  sources={str(p.relative_to(ROOT)):sha(p) for p in sources},
                  software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                pillow=pillow_version),score_ssim=not args.no_ssim)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    jobs=[(s,data,args.conditions,args.methods,args.seed,args.split,not args.no_ssim) for s in scenes]
    start=time.monotonic()
    count=0
    with ProcessPoolExecutor(args.workers) as pool, (out/'metrics.csv').open('w',newline='') as f:
        writer=None
        for sid,rows in pool.map(eval_scene,jobs):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows);f.flush()
            count+=len(rows)
            print(sid,count,round(time.monotonic()-start,1),flush=True)
    assert count==len(scenes)*len(args.conditions)*len(args.methods)
    protocol.update(status='complete',rows=count,metrics_sha256=sha(out/'metrics.csv'))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')


if __name__=='__main__':
    main()
