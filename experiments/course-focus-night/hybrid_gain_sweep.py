"""Development-only fine exposure sweep for the clipped-channel follow-up."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import benchmark as bench
import hybrid_gff_study as hybrid

GAINS=(.95,1.,1.04,1.08,1.2,1.4,1.7)
C={f'gain_{g:g}': (g,2,8) for g in GAINS}

def evaluate(job):
    s,data,seed=job
    bench.CONDITIONS.update(C)
    sid=s['scene_id']
    hybrid.MODES=tuple(C)
    x=bench.read_scene(s,data)
    f={}
    for c,(g,_,_) in C.items():
        a,b=bench.degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        e=bench.relative_gain(a,b)
        f[c]=dict(actual_gain=g,estimated_gain=e,clipped_fraction=float((b.max(axis=2)>=.998).mean()))
    return [dict(r,**f[r['condition']]) for r in hybrid.evaluate((s,data,seed))]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--seed',type=int,default=20261299)
    a=p.parse_args()
    manifest=bench.ROOT/'data/manifests/validation_v1.json'
    scenes=sorted(json.loads(manifest.read_text()),key=lambda s:s['scene_id'])[::3]
    assert len(scenes)==9 and all(x['split']=='validation' for x in scenes)
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',split='development_only',scene_count=9,scenes=[s['scene_id'] for s in scenes],
        seed=a.seed,config=C,manifest_sha256=bench.sha(manifest),stage='non-deployable fixed scan of exposure amplitudes')
    p=a.output/'protocol.json';p.write_text(json.dumps(state,indent=2)+'\n')
    f=a.output/'metrics.csv';all_rows=[]
    with ProcessPoolExecutor(a.workers) as pool,f.open('w',newline='') as stream:
        writer=None
        for rows in pool.map(evaluate,[(s,a.data,a.seed) for s in scenes]):
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader()
            writer.writerows(rows);stream.flush();all_rows.extend(rows)
            print(rows[0]['scene'],len(all_rows),flush=True)
    assert len(all_rows)==252
    means={}
    for c in C:
        group=[r for r in all_rows if r['condition']==c]
        vals={m:{k:float(bench.np.mean([r[k] for r in group if r['method']==m])) for k in ('psnr','ssim','mae','clipped_fraction','actual_gain','estimated_gain')}
              for m in sorted({r['method'] for r in group})}
        means[c]=vals
    p.write_text(json.dumps(dict(state,status='complete',rows=len(all_rows),metrics_sha256=bench.sha(f)),indent=2)+'\n')
    (a.output/'summary.json').write_text(json.dumps(dict(scene_count=9,seed=a.seed,means=means),indent=2)+'\n')
