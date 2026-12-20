"""Separate development-only test of pixelwise NLM before matched GFF.

Buades, Coll, Morel, "A Non-Local Algorithm for Image Denoising", CVPR
2005, DOI 10.1109/CVPR.2005.38; pixelwise RGB equations of their IPOL
article, DOI 10.5201/ipol.2011.bcm_nlm. Independently implemented here.

3x3 color MSE, exponent max(MSE - 2*sigma^2,0)/h^2, center takes the
maximum noncenter weight. We fix h=0.55*sigma (Table 1 color scale)
and an 11x11 search (smaller than Table 1's 21x21 patchwise window
for CPU cost). This is pixelwise NLM, not the IPOL patchwise executable.
Sigma is the injected noise in the benchmark, adjusted by the same
exposure division as the GFF input. This is an oracle-noise control.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import time

import benchmark as bench
import numpy as np
from scipy.ndimage import uniform_filter

CONDITIONS = ('clean', 'noise_b_strong', 'equal_noise', 'dark_b_noise')
SEED = 20261219
SEARCH_RADIUS = 5
PATCH_RADIUS = 1
H_FACTOR = .55


def denoise_nlm(rgb, sigma):
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be nonnegative and finite")
    if sigma == 0:
        return rgb
    r, p = SEARCH_RADIUS, PATCH_RADIUS
    src = np.asarray(rgb, dtype=np.float32)
    height, width, _ = src.shape
    canvas = np.pad(src, ((r+p,r+p),(r+p,r+p),(0,0)), mode='reflect')
    def view(dy, dx):
        return canvas[r+dy:r+dy+height+2*p, r+dx:r+dx+width+2*p]
    anchor = view(0, 0)
    candidates = np.zeros_like(src)
    weights = np.zeros(src.shape[:2], dtype=np.float32)
    largest = np.zeros_like(weights)
    h_sq = (H_FACTOR*sigma)**2
    noise_distance = 2*sigma*sigma
    for dy in range(-r,r+1):
        for dx in range(-r,r+1):
            if (dx,dy)==(0,0):
                continue
            shifted = view(dy,dx)
            dif = np.square(anchor-shifted)
            d2 = uniform_filter((dif[:,:,0]+dif[:,:,1]+dif[:,:,2])/3,
                                size=2*p+1)[p:-p,p:-p]
            w = np.exp(-np.maximum(d2-noise_distance,0)/h_sq)
            # Patches use mirror extension; candidate centers themselves
            # remain in bounds, avoiding repeated border pixels.
            if dy > 0:
                w[-dy:,:] = 0
            elif dy < 0:
                w[:-dy,:] = 0
            if dx > 0:
                w[:,-dx:] = 0
            elif dx < 0:
                w[:,:-dx] = 0
            candidates += w[:,:,None]*shifted[p:-p,p:-p]
            weights += w
            np.maximum(largest,w,out=largest)
    candidates += largest[:,:,None]*src
    weights += largest
    out = np.divide(candidates,weights[:,:,None],out=src.copy(),
                    where=weights[:,:,None]>1e-14)
    return np.asarray(np.clip(out,0,1),dtype=np.float64)


def evaluate(args):
    scene, data = args
    im=bench.read_scene(scene,data)
    sid=scene['scene_id']
    rows=[]
    profile=bench.GFFConfig(profile='continuous_shared_gray')
    for name in CONDITIONS:
        a,b=bench.degrade(im['A'],im['B'],name,SEED,int(sid.rsplit('-',1)[-1]))
        gain=bench.relative_gain(a,b)
        _,sa,sb=bench.CONDITIONS[name]
        matched=np.clip(b/gain,0,1)
        now=time.monotonic()
        base=bench.fuse_gff([a,matched],profile)
        base_seconds=time.monotonic()-now
        now=time.monotonic()
        out=bench.fuse_gff([denoise_nlm(a,sa/255),denoise_nlm(matched,sb/(255*gain))],profile)
        nlm_seconds=time.monotonic()-now
        for method,pred,seconds in [('gff_gain_r',base,base_seconds),('nlm_oracle_gff_gain_r',out,nlm_seconds)]:
            rows.append(dict(scene=sid,condition=name,method=method,
                             seed=SEED,psnr=float(bench.psnr(im['GT'],pred)),
                             ssim=bench.ssim_luma(im['GT'],pred),
                             mae=float(np.mean(abs(im['GT']-pred))),
                             gain=gain,sigma_a_input=sa/255,
                             sigma_b_input=sb/(255*gain),seconds=seconds))
    return sid,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("demo", "dev"), default="demo")
    parser.add_argument("--data", type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    out=args.output
    try:
        manifest,scenes,data=bench.setup_run(args.split,args.data,out)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    state=dict(status='running',split=args.split,scene_count=len(scenes),
               manifest_sha256=bench.sha(manifest),conditions=CONDITIONS,seed=SEED,
               parameters=dict(search=2*SEARCH_RADIUS+1,patch=2*PATCH_RADIUS+1,h_factor=H_FACTOR,sigma='oracle per-source injected RGB, exposure-adjusted'),
               software=dict(numpy=np.__version__,scipy=bench.scipy.__version__,pillow=bench.pillow_version),
               source_sha256={str(p.relative_to(bench.ROOT)):bench.sha(p)
                              for p in [Path(__file__).resolve(),bench.HERE/'benchmark.py',
                                        bench.HERE/'refinement.py',bench.ROOT/'baselines_gff.py']})
    (out/'protocol.json').write_text(json.dumps(state,indent=2)+'\n')
    records=[]
    with ProcessPoolExecutor(args.workers) as pool,(out/'metrics.csv').open('w',newline='') as handle:
        writer=None
        for sid, rows in pool.map(evaluate,[(s,data) for s in scenes]):
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=rows[0]); writer.writeheader()
            writer.writerows(rows); handle.flush()
            records.extend(rows)
            print(sid,len(records),flush=True)
    assert len(records)==len(scenes)*len(CONDITIONS)*2
    summary={}
    for cond in CONDITIONS:
        rows=[row for row in records if row['condition']==cond]
        pairs=np.array([[row['psnr'] for row in rows if row['method']==name]
                        for name in ('gff_gain_r','nlm_oracle_gff_gain_r')])
        delta=pairs[1]-pairs[0]
        rng=np.random.default_rng(23)
        ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
        summary[cond]=dict(raw_psnr=float(pairs[0].mean()),nlm_psnr=float(pairs[1].mean()),
                           delta=float(delta.mean()),paired_interval=ci.tolist(),
                           wins=int(np.sum(delta>1e-10)),losses=int(np.sum(delta < -1e-10)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    state.update(status='complete',rows=len(records),csv_sha256=bench.sha(out/'metrics.csv'))
    (out/'protocol.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
