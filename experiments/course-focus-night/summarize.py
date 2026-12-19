"""Summarize paired differences with scene-level bootstrap intervals."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def summarize(paths):
    rows=[r for path in paths for r in csv.DictReader(path.open())]
    if not rows:
        raise ValueError('No experiment rows.')
    index={(r['scene'],r['condition'],r['method'],r['seed']):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError('Duplicate measurements.')
    scenes=sorted({r['scene'] for r in rows})
    conditions=list(dict.fromkeys(r['condition'] for r in rows))
    methods=list(dict.fromkeys(r['method'] for r in rows))
    seed,=set(r['seed'] for r in rows)
    metrics=[k for k in ('psnr','ssim','mae','stability_mae') if k in rows[0]]
    rng=np.random.default_rng(617)
    bootstrap=rng.integers(0,len(scenes),(10000,len(scenes)))
    out=dict(scene_count=len(scenes),seed=int(seed),means={},paired_psnr={})
    cube={}
    for c in conditions:
        cc=out['means'].setdefault(c,{})
        pp=out['paired_psnr'].setdefault(c,{})
        for m in methods:
            tab=[index[(s,c,m,seed)] for s in scenes]
            cc[m]={k:float(np.mean([float(r[k]) for r in tab])) for k in metrics}
            if 'psnr' in metrics:
                cube[c,m]=np.array([float(r['psnr']) for r in tab])
        if 'psnr' not in metrics:
            continue
        for first,second in [('111','001'),('111','110'),('111','101'),('111','011'),
                             ('111','gff_linear'),('111','gff_author'),('111','gff_gain'),
                             ('111','sml'),('111','pyramid'),
                             ('001','gff_linear'),('101','gff_gain'),
                             *[(m,b) for m in ('r100','r101','r110','r111')
                               for b in ('001','111','gff_linear','gff_author','gff_gain_r','sml','pyramid')],
                             ('r111','r110'),('r111','r101'),('r111','r100'),
                             ('r101','r100'),('r110','r100')]:
            if first not in methods or second not in methods:
                continue
            d=cube[c,first]-cube[c,second]
            pp[f'{first} minus {second}']=dict(mean=float(d.mean()),
              interval=np.quantile(d[bootstrap].mean(axis=1),[.025,.975]).tolist(),
              wins=int(np.sum(d>0)),ties=int(np.sum(d==0)),losses=int(np.sum(d<0)))
    if 'psnr' in metrics:
        out['macro_psnr']={m:float(np.mean([out['means'][c][m]['psnr'] for c in conditions]))
                           for m in methods}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    result=summarize(args.paths)
    with args.output.open('x') as f:
        f.write(json.dumps(result,indent=2)+'\n')
