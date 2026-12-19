"""Interleaved end-to-end hybrid timing for the two audited search radii."""
import argparse
import csv
import json
import time
from pathlib import Path
import benchmark as bench
import denoise_baseline as nlm
from timed_hybrid import infer

def timing(a,b,radius):
    old=nlm.SEARCH_RADIUS
    try:
        nlm.SEARCH_RADIUS=radius
        s=time.perf_counter()
        image=infer(a,b,'hybrid')
        return time.perf_counter()-s,image
    finally:
        nlm.SEARCH_RADIUS=old

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--reference-timing',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args()
    state=json.loads((a.reference_timing/'protocol.json').read_text())
    assert state['status']=='complete' and state['metrics_sha256']==bench.sha(a.reference_timing/'metrics.csv')
    cases=json.loads((a.reference_timing/'summary.json').read_text());assert len(cases)==6
    m=bench.ROOT/'data/manifests/validation_v1.json'
    scenes={s['scene_id']:s for s in json.loads(m.read_text())}
    a.output.mkdir(parents=True,exist_ok=False)
    rng=bench.np.random.default_rng(914);rows=[];stats=[]
    for c in cases:
        sid=c['scene'];cond=c['condition'];x=bench.read_scene(scenes[sid],a.data)
        u,v=bench.degrade(x['A'],x['B'],cond,20261219,int(sid[-3:]))
        for k in (3,5):timing(u,v,k)
        for i in range(a.repeats):
            for r in rng.permutation([3,5]):
                t,z=timing(u,v,int(r))
                assert bench.np.isfinite(z).all()
                rows.append(dict(scene=sid,condition=cond,radius=int(r),repeat=i,seconds=t))
        med={k:float(bench.np.median([r['seconds'] for r in rows if r['scene']==sid and r['condition']==cond and r['radius']==k])) for k in (3,5)}
        stats.append(dict(scene=sid,condition=cond,shape=c['size'],median_seconds=med,full_speedup=med[5]/med[3]))
        print(stats[-1],flush=True)
    f=a.output/'metrics.csv'
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    state=dict(status='complete',split='development_only',cases=len(cases),seed=20261219,repeats=a.repeats,
               note='Whole fusion pipeline excluding decode. CPU single process and one numeric library thread. Warmups then interleaved repeats; not hardware benchmark for a target device.',
               metrics_sha256=bench.sha(f),manifest_sha256=bench.sha(m),sources_sha256=bench.sha(Path(__file__)))
    (a.output/'protocol.json').write_text(json.dumps(state,indent=2)+'\n')
    (a.output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
