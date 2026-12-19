"""Analyze clipping exposure conditions after the frozen held-out comparison."""
import argparse
import csv
import json
from pathlib import Path
from benchmark import ROOT, np, read_scene, degrade, sha

STRESS=('bright_b','bright_b_noise')
COMPARE=('gff_gain_r','r101','111')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',required=True,type=Path)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--freeze',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    freeze=json.loads(args.freeze.read_text())
    test=json.loads((args.test/'protocol.json').read_text())
    f=args.test/'metrics.csv'
    assert test['status']=='complete' and test['scenes']==94
    assert sha(f)==test['metrics_sha256']
    manifest=ROOT/'data/manifests'/test['manifest']
    assert sha(manifest)==test['manifest_sha256']
    rows={(x['scene'],x['condition'],x['method']):float(x['psnr']) for x in csv.DictReader(f.open())}
    candidates=[freeze['selected'],*COMPARE]
    out=[]
    for scene in json.loads(manifest.read_text()):
        sid=scene['scene_id']; x=read_scene(scene,args.data)
        for c in STRESS:
            a,b=degrade(x['A'],x['B'],c,test['seed'],int(sid[-3:]))
            r=dict(scene=sid,condition=c,clipped_fraction=float(np.mean(b.max(2)>=.998)))
            for m in candidates:
                r[m]=rows[sid,c,m]
            out.append(r)
    with args.output.open('x',newline='') as h:
        w=csv.DictWriter(h,out[0]);w.writeheader();w.writerows(out)
    chosen=candidates[0]
    for c in STRESS:
        sel=sorted([r for r in out if r['condition']==c],key=lambda r:r['clipped_fraction'])
        for j,group in enumerate(np.array_split(np.array(sel,dtype=object),3)):
            print(c, j+1, len(group), f'{group[0]["clipped_fraction"]:.5f}', f'{group[-1]["clipped_fraction"]:.5f}',
                  {b:round(float(np.mean([r[chosen]-r[b] for r in group])),3) for b in COMPARE})
