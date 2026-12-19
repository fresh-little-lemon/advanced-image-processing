"""Fixed bright-input holdout: blind NLM GFF with and without clip repair."""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from benchmark import ROOT,sha,np
import hybrid_gff_study as hybrid

CONDS=('bright_b','bright_b_noise')
METHODS=('r111','denoise_gff','repair_after_gff_weights','repair_before_gff_weights')

def worker(job):
    hybrid.MODES=CONDS
    return hybrid.evaluate(job)

def save(path,s):
    p=path.with_suffix('.tmp')
    p.write_text(json.dumps(s,indent=2)+'\n')
    p.replace(path)

def run(o):
    proto=o.output/'protocol.json'; scores=o.output/'metrics.csv'
    main=o.primary/'protocol.json'; m=json.loads(main.read_text())
    assert m['status']=='complete' and m['scenes']==94
    key={(r['scene'],r['condition']):float(r['psnr']) for r in csv.DictReader((o.primary/'metrics.csv').open())
         if r['method']=='r111' and r['condition'] in CONDS}
    assert len(key)==188 and sha(o.primary/'metrics.csv')==m['metrics_sha256']
    manifest=ROOT/'data/manifests/test_v1.json'
    assert sha(manifest)==m['manifest_sha256']
    scenes=json.loads(manifest.read_text()); assert len(scenes)==94 and all(s['split']=='test' for s in scenes)
    config=dict(split='heldout_supplement',scene_count=94,seed=m['seed'],conditions=list(CONDS),methods=list(METHODS),
                manifest_sha256=sha(manifest),primary_metrics_sha256=m['metrics_sha256'],
                source_sha256={p.name:sha(p) for p in [Path(__file__),Path(hybrid.__file__),ROOT/'baselines_gff.py',
                    Path(hybrid.__file__).with_name('denoise_baseline.py'),Path(hybrid.__file__).with_name('refinement.py')]})
    if proto.exists():
        previous=json.loads(proto.read_text())
        assert all(previous[k]==v for k,v in config.items()), 'Resume configuration changed'
        if previous['status']=='complete':
            assert sha(scores)==previous['metrics_sha256'];return
    else:
        save(proto,dict(status='running',**config))
    existing={}
    fields=None
    if scores.exists() and scores.stat().st_size:
        with scores.open() as f:
            p=csv.DictReader(f);fields=p.fieldnames
            for r in p: existing.setdefault(r['scene'],[]).append(r)
    cond_method=set(itertools.product(CONDS,METHODS))
    def validate(sid,rs):
        if len(rs)!=8 or {(r['condition'],r['method']) for r in rs}!=cond_method:
            return False
        for r in rs:
            assert int(r['seed'])==m['seed'] and all(np.isfinite(float(r[k])) for k in ('psnr','mae','ssim'))
            if r['method']=='r111':
                assert abs(float(r['psnr'])-key[sid,r['condition']])<1e-9
        return True
    done={s:r for s,r in existing.items() if validate(s,r)}
    if len(done)!=len(existing):
        with scores.open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
            for rs in done.values():wr.writerows(rs)
    print('Validated existing scenes:',len(done),flush=True)
    with ProcessPoolExecutor(o.workers) as pool,scores.open('a',newline='') as f:
        jobs={pool.submit(worker,(s,o.data,m['seed'])):s['scene_id'] for s in scenes if s['scene_id'] not in done}
        for job in as_completed(jobs):
            sid=jobs[job]; rs=job.result()
            assert validate(sid,rs)
            if fields is None:
                fields=list(rs[0]); csv.DictWriter(f,fieldnames=fields).writeheader()
            csv.DictWriter(f,fieldnames=fields).writerows(rs)
            f.flush();os.fsync(f.fileno())
            done[sid]=rs
            print(sid,len(done),flush=True)
    rng=np.random.default_rng(208)
    bs=rng.integers(0,94,(10000,94))
    stats={}
    for c in CONDS:
        vals={method:np.array([float(next(r['psnr'] for r in done[s['scene_id']] if r['condition']==c and r['method']==method)) for s in scenes]) for method in METHODS}
        stats[c]={}
        for method,x in vals.items():
            d=x-vals['denoise_gff']
            stats[c][method]=dict(psnr=float(x.mean()),delta=float(d.mean()),
                interval=np.quantile(d[bs].mean(1),[.025,.975]).tolist())
    save(o.output/'summary.json',dict(scene_count=94,by_condition=stats))
    save(proto,dict(status='complete',rows=sum(len(rs) for rs in done.values()),metrics_sha256=sha(scores),**config))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--primary',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    o=p.parse_args();o.output.mkdir(parents=True,exist_ok=True)
    with (o.output/'resume.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(o)
