"""Frozen supplement: oracle/estimated NLM before matched GFF on 94 scenes.

No fitting on this split; parameters imported unchanged from the development
comparator. The blind variant estimates noise in luma from cross-fitted 2x2
residuals. In the benchmark's independent equal-variance RGB noise model,
sigma_rgb = sigma_luma / norm(luma coefficients). The same brightness
division used by GFF then scales the estimated RGB std for the second input.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time

import benchmark as bench
import numpy as np
from denoise_baseline import CONDITIONS, H_FACTOR, PATCH_RADIUS, SEARCH_RADIUS, SEED, denoise_nlm

LUMA_NORM = np.linalg.norm([.299,.587,.114])
METHODS=('gff_gain_r','nlm_oracle_gff_gain_r','nlm_blind_gff_gain_r')


def evaluate(args):
    scene, data = args
    im=bench.read_scene(scene,data)
    sid=scene['scene_id']
    rows=[]
    profile=bench.GFFConfig(profile='continuous_shared_gray')
    for name in CONDITIONS:
        a,b=bench.degrade(im['A'],im['B'],name,SEED,int(sid.rsplit('-',1)[-1]))
        now=time.monotonic()
        gain=bench.relative_gain(a,b)
        matched=np.clip(b/gain,0,1)
        exposure_seconds=time.monotonic()-now
        _,sa,sb=bench.CONDITIONS[name]
        oracle=(sa/255,sb/(255*gain))
        now=time.monotonic()
        sy,diag=bench.estimate_crossfit(a,b)
        blind=(sy[0]/LUMA_NORM,sy[1]/(LUMA_NORM*gain))
        estimation_seconds=time.monotonic()-now
        for method, sig in zip(METHODS,(None,oracle,blind)):
            now=time.monotonic()
            left,right=(a,matched) if sig is None else (denoise_nlm(a,sig[0]),denoise_nlm(matched,sig[1]))
            pred=bench.fuse_gff([left,right],profile)
            seconds=time.monotonic()-now+exposure_seconds
            if method==METHODS[2]:
                seconds+=estimation_seconds
            rows.append(dict(scene=sid,condition=name,method=method,
                             seed=SEED,psnr=float(bench.psnr(im['GT'],pred)),
                             ssim=bench.ssim_luma(im['GT'],pred),
                             mae=float(np.mean(abs(im['GT']-pred))),
                             gain=gain,sigma_a_input=None if sig is None else sig[0],
                             sigma_b_input=None if sig is None else sig[1],
                             crossfit_available=diag['available'],
                             crossfit_eligible_blocks=diag['eligible_blocks'],seconds=seconds))
    return sid,rows


def summarize(records, primary_dir=None):
    methods=list(METHODS)
    base_metrics={(r['scene'],r['condition'],r['method']):r for r in records}
    scene_ids=sorted({r['scene'] for r in records})
    if primary_dir:
        p=primary_dir/'protocol.json'
        metrics=primary_dir/'metrics.csv'
        primary=json.loads(p.read_text())
        if (primary.get('status')!='complete' or primary.get('split')!='test' or
            primary.get('scenes')!=94 or primary.get('seed')!=SEED or
            any(tuple(primary['conditions'][name])!=bench.CONDITIONS[name] for name in CONDITIONS) or
            primary['manifest_sha256']!=bench.sha(bench.ROOT/'data/manifests/test_v1.json') or
            primary['metrics_sha256']!=bench.sha(metrics)):
            raise ValueError("Frozen main result provenance mismatch")
        loaded={(r['scene'],r['condition'],r['method']):r for r in csv.DictReader(metrics.open())
                if r['method'] in ('r111','gff_gain_r') and r['condition'] in CONDITIONS}
        for name in CONDITIONS:
            for sid in scene_ids:
                x=base_metrics[sid,name,'gff_gain_r']
                y=loaded[sid,name,'gff_gain_r']
                if abs(float(x['psnr'])-float(y['psnr']))>1e-10:
                    raise ValueError(f"GFF equivalence mismatch on {sid}, {name}")
        base_metrics.update({k:v for k,v in loaded.items() if k[2]=='r111'})
        methods.append('r111')
    summary={}
    for cond in CONDITIONS:
        result={}
        for method in methods:
            rs=[base_metrics[sid,cond,method] for sid in scene_ids]
            result[method]={metric:float(np.mean([float(r[metric]) for r in rs]))
                            for metric in ('psnr','mae','ssim')}
            if method in METHODS:
                result[method]['seconds_median']=float(np.median([r['seconds'] for r in rs]))
        for first,second in [(METHODS[1],METHODS[0]),(METHODS[2],METHODS[0])]+(
                [(METHODS[1],'r111'),(METHODS[2],'r111')] if 'r111' in methods else []):
            d=np.array([float(base_metrics[sid,cond,first]['psnr'])-
                        float(base_metrics[sid,cond,second]['psnr']) for sid in scene_ids])
            rng=np.random.default_rng(23)
            ci=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975])
            result[f'{first}_vs_{second}']=dict(delta=float(d.mean()),paired_interval=ci.tolist(),
                                                wins=int(np.count_nonzero(d>1e-10)),
                                                losses=int(np.count_nonzero(d< -1e-10)),n=len(d))
        summary[cond]=result
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--primary',type=Path)
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    manifest=bench.ROOT/'data/manifests/test_v1.json'
    scenes=json.loads(manifest.read_text())
    assert len(scenes)==len({s['scene_id'] for s in scenes})==94 and all(s['split']=='test' for s in scenes)
    state=dict(status='running',split='heldout_supplement',scene_count=94,
               manifest_sha256=bench.sha(manifest),conditions={c:bench.CONDITIONS[c] for c in CONDITIONS},
               seed=SEED,params=dict(search_radius=SEARCH_RADIUS,patch_radius=PATCH_RADIUS,h_factor=H_FACTOR),
               blind_policy='crossfit luma std divided by Euclidean RGB luma coefficient norm; then second divided by gain',
               software=dict(numpy=np.__version__,scipy=bench.scipy.__version__,pillow=bench.pillow_version),
               source_sha256={str(p.relative_to(bench.ROOT)):bench.sha(p)
                              for p in [Path(__file__).resolve(),bench.HERE/'denoise_baseline.py',
                                        bench.HERE/'benchmark.py',bench.HERE/'refinement.py',
                                        bench.ROOT/'src/reliable_focus/crossfit_floor.py',
                                        bench.ROOT/'baselines_gff.py']})
    (out/'protocol.json').write_text(json.dumps(state,indent=2)+'\n')
    records=[]
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool,(out/'metrics.csv').open('w',newline='') as handle:
        writer=None
        for sid, rows in pool.map(evaluate,[(s,args.data) for s in scenes]):
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=rows[0]); writer.writeheader()
            writer.writerows(rows); handle.flush()
            records.extend(rows)
            print(sid,len(records),round(time.monotonic()-start,1),flush=True)
    assert len(records)==len(scenes)*len(CONDITIONS)*len(METHODS)
    state.update(rows=len(records),metrics_sha256=bench.sha(out/'metrics.csv'))
    (out/'protocol.json').write_text(json.dumps(state,indent=2)+'\n')
    summary=summarize(records,args.primary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if args.primary:
        state['primary_metrics_sha256']=bench.sha(args.primary/'metrics.csv')
    state['status']='complete'
    (out/'protocol.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
