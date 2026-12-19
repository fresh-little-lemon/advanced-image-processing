"""Out-of-model development stress test: shot noise plus sensor read noise."""
import argparse
import csv
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl

from benchmark import ROOT,np,read_scene,relative_gain,estimate_crossfit,psnr,ssim_luma,sha
from baselines_gff import GFFConfig,fuse_gff
from denoise_baseline import denoise_nlm
from hybrid_gff_study import repair_b
from refinement import refined

# Exposure B; expected photons per unit intensity for input A and B;
# additive read noise (common, in units of 1/255).
CASES={'matched':(1.,500,500,1.5),
       'lower_B_photons':(1.,800,180,1.5),
       'dark_B':(.65,800,220,1.5),
       'bright_B_and_clip':(1.7,800,220,1.5)}
METHODS=('gff','r111','blind_denoise_gff','blind_denoise_clip_gff','known_mean_noise_diagnostic')
NORM=float(np.linalg.norm([.299,.587,.114]))


def expose(x,g,q,s,rng):
    x=g*x
    v=rng.poisson(x*q)/q+rng.normal(0,s/255,x.shape)
    return np.clip(v,0,1)


def evaluate(job):
    scene,root,seed=job
    x=read_scene(scene,root);sid=scene['scene_id']
    gt=x['GT'];profile=GFFConfig(profile='continuous_shared_gray');rows=[]
    for i,(name,(gtrue,qa,qb,read)) in enumerate(CASES.items()):
        rng=np.random.default_rng(np.random.SeedSequence([seed,int(sid[-3:]),i]))
        a=expose(x['A'],1.,qa,read,rng); b=expose(x['B'],gtrue,qb,read,rng)
        g=relative_gain(a,b);bn=np.clip(b/g,0,1)
        sa,sb=estimate_crossfit(a,b)[0]
        da=denoise_nlm(a,sa/NORM);db=denoise_nlm(bn,sb/(NORM*g))
        rp=repair_b(da,b,db,g)
        dx=(float(np.mean(x['A']))/qa+(read/255)**2)**.5
        dy=(gtrue*float(np.mean(x['B']))/qb+(read/255)**2)**.5/g
        diag_a=denoise_nlm(a,dx);diag_b=denoise_nlm(bn,dy)
        out=[fuse_gff([a,bn],profile),refined(a,b,g,(sa,sb),True,True),fuse_gff([da,db],profile),
             fuse_gff([da,rp],profile),fuse_gff([diag_a,repair_b(diag_a,b,diag_b,g)],profile)]
        for mid,z in zip(METHODS,out):
            rows.append(dict(scene=sid,condition=name,method=mid,seed=seed,
                  psnr=float(psnr(gt,z)),ssim=ssim_luma(gt,z),mae=float(np.mean(abs(gt-z))),
                  actual_gain=gtrue,estimated_gain=g,clipped_fraction=float((b.max(axis=2)>=.998).mean())))
    return rows

def save(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--seed',type=int,default=20261272)
    o=p.parse_args();o.output.mkdir(parents=True,exist_ok=True)
    with (o.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=ROOT/'data/manifests/validation_v1.json'
        scenes=json.loads(manifest.read_text())
        assert len(scenes)==26 and all(s['split']=='validation' for s in scenes)
        assert abs(np.var(np.random.default_rng(76).poisson(0.25*300,50000)/300)/(0.25/300)-1)<.04
        proto=o.output/'protocol.json';metrics=o.output/'metrics.csv'
        conf=dict(split='development_only',scene_count=26,conditions={c:list(v) for c,v in CASES.items()},
           seed=o.seed,methods=list(METHODS),source_sha256=sha(Path(__file__)),manifest_sha256=sha(manifest),
           sim_note='Linear RGB Poisson+Gaussian proxy, not unprocessed camera sensor measurements or a learned dataset.')
        old={};fields=None
        if proto.exists():
            s=json.loads(proto.read_text()); assert all(s[k]==v for k,v in conf.items())
            if s['status']=='complete':
                assert s['metrics_sha256']==sha(metrics);raise SystemExit(0)
        else:save(proto,dict(status='running',**conf))
        if metrics.exists() and metrics.stat().st_size:
            with metrics.open() as f:
                r=csv.DictReader(f);fields=r.fieldnames
                for row in r:old.setdefault(row['scene'],[]).append(row)
        done={k:v for k,v in old.items() if len(v)==20 and len({(r['condition'],r['method']) for r in v})==20}
        if len(done)!=len(old):
            with metrics.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for r in done.values():w.writerows(r)
        with ProcessPoolExecutor(o.workers) as pool,metrics.open('a',newline='') as f:
            tasks={pool.submit(evaluate,(s,o.data,o.seed)):s['scene_id'] for s in scenes if s['scene_id'] not in done}
            for task in as_completed(tasks):
                sid=tasks[task];rows=task.result();assert len(rows)==20
                if fields is None:
                    fields=list(rows[0]);csv.DictWriter(f,fieldnames=fields).writeheader()
                csv.DictWriter(f,fieldnames=fields).writerows(rows);f.flush();os.fsync(f.fileno())
                done[sid]=rows
                print(sid,len(done),flush=True)
        values={(r['scene'],r['condition'],r['method']):r for rr in done.values() for r in rr}
        assert len(values)==26*len(CASES)*len(METHODS)
        bs=np.random.default_rng(681).integers(0,len(scenes),(10000,len(scenes)))
        summary={}
        for c in CASES:
            p={k:np.array([float(values[s['scene_id'],c,k]['psnr']) for s in scenes]) for k in METHODS}
            d=p['blind_denoise_clip_gff']-p['blind_denoise_gff']
            summary[c]={'means':{k:float(v.mean()) for k,v in p.items()},
                        'clip_added_mean':float(d.mean()),'clip_added_interval':np.quantile(d[bs].mean(1),[.025,.975]).tolist()}
        save(o.output/'summary.json',dict(scene_count=26,by_condition=summary))
        save(proto,dict(status='complete',rows=len(values),metrics_sha256=sha(metrics),**conf))
