"""Complete the nine-condition audit of the hybrid; preserve original frozen results.

Primary r111, bright-case follow-up, and blind NLM are read from verified runs.
When clipping cannot activate, the hybrid equals the blind NLM+GFF baseline.
Those exact existing observations need not be recomputed.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from benchmark import ROOT, read_scene, degrade,relative_gain,sha,np
import hybrid_gff_study as hybrid

NEW=tuple(c for c in ('clean','noise_a','noise_b','noise_b_strong','equal_noise','dark_b','dark_b_noise'))
METHODS=('r111','denoise_gff','repair_after_gff_weights','repair_before_gff_weights')
COND_FIELDS=['scene','condition','method','seed','psnr','ssim','mae','evaluated']

def verified(directory):
    p=directory/'protocol.json'
    t=json.loads(p.read_text())
    scores=directory/'metrics.csv'
    assert t['status']=='complete' and t['metrics_sha256']==sha(scores)
    return t,list(csv.DictReader(scores.open()))

def worker(job):
    s,root,seed,blind,raw=job
    sid=s['scene_id']; x=read_scene(s,root)
    reuse={};need=[]
    for c in NEW:
        if c not in blind:
            need.append(c); continue
        a,b=degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        g=relative_gain(a,b)
        # In either of these cases repair_b returns precisely the same RGB array.
        if g<=1. or not (b>=.998).any():
            for method in METHODS:
                row=raw[c] if method=='r111' else blind[c]
                reuse[c,method]=dict(scene=sid,condition=c,method=method,seed=seed,
                   psnr=float(row['psnr']),ssim=float(row['ssim']),mae=float(row['mae']),
                   evaluated='verified_equivalence')
        else:
            need.append(c)
    if need:
        hybrid.MODES=tuple(need)
        for row in hybrid.evaluate((s,root,seed)):
            c=row['condition']; m=row['method']
            if m=='r111': assert abs(row['psnr']-float(raw[c]['psnr']))<1e-9
            if m=='denoise_gff' and c in blind:
                assert abs(row['psnr']-float(blind[c]['psnr']))<1e-9
            reuse[c,m]=dict(row,evaluated='recomputed')
    assert len(reuse)==len(NEW)*len(METHODS)
    return [reuse[c,m] for c in NEW for m in METHODS]

def save(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(p)

def main(o):
    t,base=verified(o.primary); n,nlm=verified(o.nlm); h,bright=verified(o.bright)
    assert t['scenes']==n['scene_count']==h['scene_count']==94
    assert t['manifest_sha256']==n['manifest_sha256']==h['manifest_sha256']
    assert t['seed']==n['seed']==h['seed']
    assert h['primary_metrics_sha256']==t['metrics_sha256']
    manifest=ROOT/'data/manifests/test_v1.json'; assert sha(manifest)==t['manifest_sha256']
    scenes=json.loads(manifest.read_text()); assert len(scenes)==94 and all(x['split']=='test' for x in scenes)
    raw={(r['scene'],r['condition']):r for r in base if r['method']=='r111' and r['condition'] in NEW}
    bn={(r['scene'],r['condition']):r for r in nlm if r['method']=='nlm_blind_gff_gain_r'}
    protocol=o.output/'protocol.json';f=o.output/'metrics-new-conditions.csv'
    config=dict(split='post_primary_additional_heldout',scene_count=94,seed=t['seed'],conditions=list(NEW),
                manifest_sha256=sha(manifest),primary_metrics_sha256=t['metrics_sha256'],
                nlm_metrics_sha256=n['metrics_sha256'],bright_metrics_sha256=h['metrics_sha256'],
                source_file_sha256=sha(Path(__file__)),hybrid_file_sha256=sha(Path(hybrid.__file__)),
                note='Do not reinterpret this post-primary control as selection or adjustment of frozen r111.')
    if protocol.exists():
        state=json.loads(protocol.read_text())
        assert all(state[k]==v for k,v in config.items())
        if state['status']=='complete':
            assert sha(o.output/'metrics.csv')==state['metrics_sha256'];return
    else:save(protocol,dict(status='running',**config))
    old={}
    if f.exists() and f.stat().st_size:
        for r in csv.DictReader(f.open()):
            if r.get('scene'): old.setdefault(r['scene'],[]).append(r)
    done={sid:rr for sid,rr in old.items() if len(rr)==28 and {(r['condition'],r['method']) for r in rr}==set(itertools.product(NEW,METHODS))}
    if len(done)!=len(old):
        with f.open('w',newline='') as fd:
            w=csv.DictWriter(fd,COND_FIELDS);w.writeheader()
            for rr in done.values():w.writerows(rr)
    print('Reused completed scenes:',len(done),flush=True)
    with ProcessPoolExecutor(o.workers) as pool,f.open('a',newline='') as fd:
        w=csv.DictWriter(fd,COND_FIELDS)
        if f.stat().st_size==0:w.writeheader()
        jobs={}
        for s in scenes:
            sid=s['scene_id']
            if sid not in done:
                jobs[pool.submit(worker,(s,o.data,t['seed'],{c:bn[sid,c] for c in NEW if (sid,c) in bn},
                                        {c:raw[sid,c] for c in NEW}))]=sid
        for job in as_completed(jobs):
            sid=jobs[job]; rr=job.result();done[sid]=rr
            w.writerows(rr);fd.flush();os.fsync(fd.fileno())
            print(sid,len(done),flush=True)
    merged=[r for s in scenes for r in done[s['scene_id']]]+[dict(r,evaluated='bright_holdout') for r in bright]
    assert len(merged)==3384
    with (o.output/'metrics.csv').open('w',newline='') as fd:
        w=csv.DictWriter(fd,COND_FIELDS);w.writeheader();w.writerows(merged)
    index={(r['scene'],r['condition'],r['method']):r for r in merged};assert len(index)==len(merged)
    bs=np.random.default_rng(712).integers(0,94,(10000,94))
    ids=[s['scene_id'] for s in scenes]
    summary={}
    for c in t['conditions']:
        metrics={k:np.array([float(index[s,c,k]['psnr']) for s in ids]) for k in METHODS}
        ssim={k:float(np.mean([float(index[s,c,k]['ssim']) for s in ids])) for k in METHODS}
        d=(metrics['repair_before_gff_weights']-metrics['denoise_gff'])
        against_primary=metrics['repair_before_gff_weights']-metrics['r111']
        summary[c]=dict(psnr={k:float(v.mean()) for k,v in metrics.items()},ssim=ssim,
                        hybrid_minus_denoise=float(d.mean()),hybrid_minus_denoise_ci=np.quantile(d[bs].mean(1),[.025,.975]).tolist(),
                        hybrid_minus_r111=float(against_primary.mean()),
                        hybrid_minus_r111_ci=np.quantile(against_primary[bs].mean(1),[.025,.975]).tolist(),
                        clipped_response_changed_scenes=int(np.count_nonzero(abs(d)>1e-10)))
    save(o.output/'summary.json',dict(scene_count=94,by_condition=summary))
    save(protocol,dict(status='complete',rows=len(merged),metrics_sha256=sha(o.output/'metrics.csv'),**config))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','primary','nlm','bright','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--workers',type=int,default=3)
    o=p.parse_args();o.output.mkdir(parents=True,exist_ok=True)
    with (o.output/'resume.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main(o)
