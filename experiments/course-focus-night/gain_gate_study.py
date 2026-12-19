"""Development-only exploratory confidence gate for global exposure scaling."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import minimum_filter
from benchmark import ROOT, np, read_scene, degrade, psnr, sha, estimate_crossfit
from reliable_focus.core import gray, box
from refinement import relative_gain, refined

TESTS=('clean','noise_b_strong','dark_b','bright_b','dark_b_noise','bright_b_noise')


def gain_with_consensus(a,b):
    """Same gain estimator as r111, with extra agreement across image tiles."""
    v=minimum_filter(((a.max(2)<.985)&(b.max(2)<.985)).astype(np.uint8),size=11)!=0
    ya,yb=box(gray(a),11),box(gray(b),11)
    v &= (ya>=.04)&(yb>=.04)
    if v.sum()<32:
        return 1.,0.,0.
    logratio=np.log(np.maximum(yb,1e-6))-np.log(np.maximum(ya,1e-6))
    center=float(np.median(logratio[v]))
    ny,nx=a.shape[:2]; my=np.linspace(0,ny,5,dtype=int); mx=np.linspace(0,nx,5,dtype=int)
    patches=[]
    for y1,y2 in zip(my[:-1],my[1:]):
        for x1,x2 in zip(mx[:-1],mx[1:]):
            m=v[y1:y2,x1:x2]
            if m.sum()>=max(32,m.size//10):
                patches.append(float(np.median(logratio[y1:y2,x1:x2][m])))
    dispersion=float(np.median(np.abs(np.asarray(patches)-center))) if patches else 0.
    # Gate an exposure change whose size is comparable to patch disagreement.
    threshold=max(.04,2.*dispersion)
    gain=1. if abs(center)<threshold else float(np.exp(np.clip(center,-np.log(4),np.log(4))))
    return gain,dispersion,threshold


def batch(args):
    s,data,seed=args
    x=read_scene(s,data); sid=s['scene_id']
    out=[]
    for c in TESTS:
        a,b=degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        gain=relative_gain(a,b)
        maybe,dispersion,threshold=gain_with_consensus(a,b)
        sd,_=estimate_crossfit(a,b)
        ordinary=refined(a,b,gain,sd,True,True)
        guarded=ordinary if maybe==gain else refined(a,b,maybe,sd,True,True)
        out.append(dict(scene=sid,condition=c,seed=seed,original_gain=gain,guarded_gain=maybe,
                        dispersion=dispersion,threshold=threshold,original_psnr=float(psnr(x['GT'],ordinary)),
                        guarded_psnr=float(psnr(x['GT'],guarded))))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seed',type=int,default=20261219)
    o=p.parse_args()
    manifest=ROOT/'data/manifests/validation_v1.json'
    scenes=json.loads(manifest.read_text())
    assert len(scenes)==26 and all(s['split']=='validation' for s in scenes)
    o.output.mkdir(parents=True,exist_ok=False)
    protocol=dict(status='running',data_manifest=manifest.name,manifest_sha256=sha(manifest),
                  source_sha256=sha(Path(__file__)),seed=o.seed,conditions=list(TESTS))
    proto=o.output/'protocol.json'
    proto.write_text(json.dumps(protocol,indent=2)+'\n')
    scores=o.output/'metrics.csv'
    seen=[]
    with ProcessPoolExecutor(o.workers) as pool,scores.open('w',newline='') as h:
        w=None
        for rows in pool.map(batch,[(s,o.data,o.seed) for s in scenes]):
            if w is None:
                w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader()
            w.writerows(rows);h.flush()
            seen.extend(rows)
            print(rows[0]['scene'],flush=True)
    stats={}
    for c in TESTS:
        r=[z for z in seen if z['condition']==c]
        d=np.array([z['guarded_psnr']-z['original_psnr'] for z in r])
        stats[c]=dict(changed_gains=sum(z['original_gain']!=z['guarded_gain'] for z in r),
                      dpsnr=float(d.mean()),wins=int((d>0).sum()),losses=int((d<0).sum()))
    protocol.update(status='complete',scene_count=len(scenes),metrics_sha256=sha(scores))
    proto.write_text(json.dumps(protocol,indent=2)+'\n')
    (o.output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
