"""Single-process timing and per-area error on fixed development scenes."""
import argparse
import csv
import json
from pathlib import Path
import time
from benchmark import ROOT, np, read_scene, degrade, predictions, psnr

DEV_IDS=('WHU-018','WHU-077','WHU-097')
ALGORITHMS=('gff_author','gff_linear','gff_gain_r','sml','pyramid','001','111','r101','r111')
CONDITIONS=('clean','noise_b_strong','bright_b','bright_b_noise')

def test(data,output):
    scenes={s['scene_id']:s for s in json.loads((ROOT/'data/manifests/validation_v1.json').read_text())}
    rows=[]
    for sid in DEV_IDS:
        x=read_scene(scenes[sid],data)
        for c in CONDITIONS:
            a,b=degrade(x['A'],x['B'],c,20261219,int(sid[-3:]))
            clip=b.max(2)>=.998
            for m in ALGORITHMS:
                next(iter(predictions(a,b,[m])))  # Warm up each condition and method.
                times=[]
                for _ in range(3):
                    t=time.perf_counter()
                    _,o=next(iter(predictions(a,b,[m])))
                    times.append((time.perf_counter()-t)*1000.)
                e=np.mean((o-x['GT'])**2,axis=2)
                rows.append(dict(scene=sid,condition=c,method=m,height=a.shape[0],width=a.shape[1],
                                 runtime_ms_median=float(np.median(times)),psnr=float(psnr(x['GT'],o)),
                                 clip_fraction=float(clip.mean()),
                                 mse_clip=float(e[clip].mean()) if clip.any() else '',
                                 mse_other=float(e[~clip].mean()) if (~clip).any() else ''))
            print(sid,c,flush=True)
    with output.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    test(a.data,a.output)
