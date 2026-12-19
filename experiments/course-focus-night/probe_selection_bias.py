"""Paired synthetic independence experiment: hold stencil and sample count fixed.

Every image contains luminance N(0, 1) noise over a constant signal. Compare
on the same selected blocks the MAD of the selection fold and of the held-out
fold; then exchange folds and average. No images or benchmark data are used.
"""
import csv
import json
from pathlib import Path
import numpy as np

rng_out=Path(__file__).resolve().parent
n=96
blocks=np.arange(2,n-9,8)
parity=(np.indices((4,4)).sum(axis=0)%2).ravel()

def mad(x,axis=None):
    return np.median(np.abs(x-np.median(x,axis=axis,keepdims=True)),axis=axis)

def var(x):
    return float((mad(x)/(2*.6744897501960817))**2)

def experiment(seed):
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((n,n))
    d=z[1:,1:]-z[1:,:-1]-z[:-1,1:]+z[:-1,:-1]
    res=np.stack([d[i:i+8:2,j:j+8:2].ravel() for i in blocks for j in blocks])
    k=int(np.ceil(.2*len(res)))
    reuse=[]
    heldout=[]
    for fold in (0,1):
        one=res[:,parity==fold]
        two=res[:,parity!=fold]
        low=np.argsort(mad(one,axis=1),kind='stable')[:k]
        reuse.append(var(one[low]))
        heldout.append(var(two[low]))
    return {'seed':seed,'reuse':np.mean(reuse),'heldout':np.mean(heldout)}

if __name__=='__main__':
    rows=[experiment(seed) for seed in range(128)]
    with (rng_out/'selection-probe.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    out={k:float(np.mean([r[k] for r in rows])) for k in ('reuse','heldout')}
    q=np.quantile([r['heldout']-r['reuse'] for r in rows],[.05,.95]).tolist()
    out={'settings':{'seeds':128,'size':96,'variance':1,'blocks':len(blocks)**2,
         'used_blocks':int(np.ceil(.2*len(blocks)**2))},**out,'paired_diff_p05_p95':q}
    (rng_out/'selection-probe.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
