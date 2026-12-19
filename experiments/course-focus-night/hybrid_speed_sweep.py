"""Development ablation: vary only NLM search radius in the validated hybrid."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import time

from benchmark import ROOT,np,read_scene,degrade,relative_gain,estimate_crossfit,psnr,ssim_luma,sha
from baselines_gff import GFFConfig,fuse_gff
import denoise_baseline as denoise
from hybrid_gff_study import repair_b

RADII=(3,4,5)
CONDS=('clean','noise_b_strong','dark_b_noise','bright_b_noise')
NORM=float(np.linalg.norm([.299,.587,.114]))
PROFILE=GFFConfig(profile='continuous_shared_gray')

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def scene_values(scene,root,seed):
    sid=scene['scene_id'];x=read_scene(scene,root);gt=x['GT']
    rng=np.random.default_rng(np.random.SeedSequence([78,int(sid[-3:])]))
    res=[]
    for c in CONDS:
        a,b=degrade(x['A'],x['B'],c,seed,int(sid[-3:]))
        g=relative_gain(a,b)
        bn=np.clip(b/g,0.,1.)
        sa,sb=estimate_crossfit(a,b)[0]
        for r in rng.permutation(RADII):
            previous=denoise.SEARCH_RADIUS
            try:
                denoise.SEARCH_RADIUS=int(r)
                t=time.perf_counter()
                aa=denoise.denoise_nlm(a,sa/NORM)
                bb=denoise.denoise_nlm(bn,sb/(g*NORM))
                elapsed=time.perf_counter()-t
            finally:
                denoise.SEARCH_RADIUS=previous
            repaired=repair_b(aa,b,bb,g)
            z=fuse_gff([aa,repaired],PROFILE)
            res.append(dict(scene=sid,condition=c,radius=int(r),seed=seed,psnr=float(psnr(gt,z)),
                            ssim=ssim_luma(gt,z),nlm_seconds=elapsed))
    return res

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=20261299)
    a=p.parse_args()
    root=a.output;root.mkdir(parents=True,exist_ok=True)
    with (root/'resume.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=ROOT/'data/manifests/validation_v1.json'
        scenes=sorted(json.loads(manifest.read_text()),key=lambda s:s['scene_id'])[::2]
        assert len(scenes)==13 and all(s['split']=='validation' for s in scenes)
        source=Path(__file__).resolve()
        conf=dict(split='development_only',scene_count=13,conditions=list(CONDS),parameters=list(RADII),seed=a.seed,
                  manifest_sha256=sha(manifest),source_sha256=sha(source),
                  select_rule='Smallest radius whose mean PSNR tax is <=0.10 dB over nonclean conditions and <=0.20 per condition.',
                  timing='NLM stage only, one process, interleaved order on each scene, not independent timing repetitions for one scene.')
        proto=root/'protocol.json';f=root/'metrics.csv'
        done={};field=None
        if proto.exists():
            old=json.loads(proto.read_text());assert all(old[k]==v for k,v in conf.items())
            if old['status']=='complete':assert old['metrics_sha256']==sha(f);raise SystemExit(0)
        else:save(proto,dict(status='running',**conf))
        if f.exists() and f.stat().st_size:
            with f.open() as z:
                reader=csv.DictReader(z);field=reader.fieldnames
                for row in reader: done.setdefault(row['scene'],[]).append(row)
            kept={s:rr for s,rr in done.items() if len(rr)==12 and len({(r['condition'],int(r['radius'])) for r in rr})==12}
            if len(done)!=len(kept):
                with f.open('w',newline='') as z:
                    w=csv.DictWriter(z,field);w.writeheader()
                    for rr in kept.values():w.writerows(rr)
                done=kept
        with f.open('a',newline='') as h:
            writer=csv.DictWriter(h,field) if field else None
            for s in scenes:
                sid=s['scene_id']
                if sid in done:continue
                rows=scene_values(s,a.data,a.seed)
                if not writer:
                    writer=csv.DictWriter(h,list(rows[0]));writer.writeheader()
                writer.writerows(rows);h.flush();os.fsync(h.fileno());done[sid]=rows
                print(sid,len(done),flush=True)
        d={(r['scene'],r['condition'],int(r['radius'])):r for rs in done.values() for r in rs}
        assert len(d)==13*len(CONDS)*len(RADII)
        by={}
        choices=[]
        for r in RADII:
            by[r]={}
            for c in CONDS:
                ps=np.array([float(d[s['scene_id'],c,r]['psnr']) for s in scenes])
                ref=np.array([float(d[s['scene_id'],c,5]['psnr']) for s in scenes])
                seconds=np.array([float(d[s['scene_id'],c,r]['nlm_seconds']) for s in scenes])
                t5=np.array([float(d[s['scene_id'],c,5]['nlm_seconds']) for s in scenes])
                by[r][c]=dict(psnr=float(ps.mean()),delta_vs_radius5=float((ps-ref).mean()),
                         median_nlm_speedup=float(np.median(t5/seconds)))
            ds=[by[r][c]['delta_vs_radius5'] for c in CONDS if c!='clean']
            if np.mean(ds)>=-.10 and min(ds)>=-.20:choices.append(r)
        save(root/'summary.json',dict(scene_count=13,selected_radius_for_followup=min(choices),by_radius=by))
        save(proto,dict(status='complete',rows=len(d),metrics_sha256=sha(f),**conf))
