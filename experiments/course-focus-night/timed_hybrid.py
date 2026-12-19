"""Paired CPU timing on three development image sizes; image IO excluded."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

from benchmark import ROOT,np,read_scene,degrade,relative_gain,estimate_crossfit,sha
from baselines_gff import fuse_gff,GFFConfig
from denoise_baseline import denoise_nlm
from hybrid_gff_study import repair_b
from refinement import refined

PROFILE=GFFConfig(profile='continuous_shared_gray')
NORM=float(np.linalg.norm([.299,.587,.114]))
METHODS=('gain_gff','r111','blind_denoise_gff','hybrid')
CONDS=('noise_b_strong','bright_b_noise')


def infer(a,b,name):
    g=relative_gain(a,b)
    if name=='gain_gff':
        return fuse_gff([a,np.clip(b/g,0,1)],PROFILE)
    sigmas,_=estimate_crossfit(a,b)
    if name=='r111':
        return refined(a,b,g,sigmas,True,True)
    d1=denoise_nlm(a,sigmas[0]/NORM)
    d2=denoise_nlm(np.clip(b/g,0,1),sigmas[1]/(NORM*g))
    if name=='hybrid':
        d2=repair_b(d1,b,d2,g)
    return fuse_gff([d1,d2],PROFILE)


def input_dimensions(s):
    for row in s['files']:
        if row['role']=='A':
            if 'width' in row and 'height' in row:
                return int(row['width'])*int(row['height'])
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=ROOT/'data/manifests/validation_v1.json'
    scenes=json.loads(manifest.read_text()); assert len(scenes)==26 and all(s['split']=='validation' for s in scenes)
    if min(input_dimensions(s) for s in scenes)>0:
        ranked=sorted(scenes,key=lambda s:(input_dimensions(s),s['scene_id']))
    else:
        # Decode dimensions if the manifest uses a different schema.
        ranked=sorted(scenes,key=lambda s:(np.prod(read_scene(s,a.data)['A'].shape[:2]),s['scene_id']))
    selection=[ranked[j] for j in (len(ranked)//10,len(ranked)//2,len(ranked)*9//10)]
    rng=np.random.default_rng(810);rows=[];rpt=[]
    for s in selection:
        sid=s['scene_id'];x=read_scene(s,a.data)
        for c in CONDS:
            l,r=degrade(x['A'],x['B'],c,20261219,int(sid[-3:]))
            for m in METHODS:infer(l,r,m)
            for rep in range(a.repeats):
                for m in rng.permutation(METHODS):
                    t=time.perf_counter()
                    z=infer(l,r,m)
                    elapsed=time.perf_counter()-t
                    assert z.shape==l.shape and np.isfinite(z).all()
                    rows.append(dict(scene=sid,condition=c,method=m,repeat=rep,width=z.shape[1],height=z.shape[0],seconds=elapsed))
            stats={m:float(np.median([v['seconds'] for v in rows if v['scene']==sid and v['condition']==c and v['method']==m])) for m in METHODS}
            rpt.append(dict(scene=sid,condition=c,size=list(z.shape[:2]),seconds_median=stats))
            print(rpt[-1],flush=True)
    f=a.output/'metrics.csv'
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    doc=dict(status='complete',rows=len(rows),split='development_only',metrics_sha256=sha(f),
             manifest_sha256=sha(manifest),seed=20261219,repeats=a.repeats,
             source_sha256=sha(Path(__file__)),software=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__),
             conditions=list(CONDS),notes='Algorithm only including noise/gain estimation. One process with one numeric-library thread, warm-up then interleaved methods, not an absolute hardware claim.')
    (a.output/'protocol.json').write_text(json.dumps(doc,indent=2)+'\n')
    (a.output/'summary.json').write_text(json.dumps(rpt,indent=2)+'\n')
