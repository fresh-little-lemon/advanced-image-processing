"""Resume an interrupted frozen benchmark without replaying completed scenes."""
import argparse
import csv
import fcntl
import itertools
import json
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

import benchmark as bench


def atomic_text(path, payload):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(payload)
    tmp.replace(path)


def atomic_csv(path, rows, fields):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader(); w.writerows(rows)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)


def check_sources(state):
    source_map=state.get('source_sha256') or state.get('sources') or {}
    if isinstance(source_map,str):
        source_map={'reconstruction_study.py':source_map}
    for p,checksum in source_map.items():
        if '/' in p:
            target=bench.ROOT/p
        elif p=='baselines_gff.py':
            target=bench.ROOT/p
        elif p=='core.py':
            target=bench.ROOT/'src/reliable_focus'/p
        else:
            target=bench.HERE/p
        if not target.exists() or bench.sha(target)!=checksum:
            raise RuntimeError('Frozen source mismatch: '+p)


def resume(kind,out,data,workers,primary):
    q=out/'protocol.json'; csv_path=out/'metrics.csv'
    state=json.loads(q.read_text())
    check_sources(state)
    dev=kind=='reconstruction-dev'
    manifest=bench.ROOT/'data/manifests'/('validation_v1.json' if dev else state.get('manifest','test_v1.json'))
    assert bench.sha(manifest)==state['manifest_sha256']
    if state['status']=='complete':
        assert state.get('metrics_sha256',state.get('csv_sha256'))==bench.sha(csv_path)
        print('already complete and checksum verified')
        return
    assert state['status']=='running'
    scenes=json.loads(manifest.read_text())
    if kind in ('test','test-seed-2'):
        methods=state['methods']; conditions=list(state['conditions'])
        jobs=lambda s:(s,data,conditions,methods,state['seed'],'test',state['score_ssim'])
        evaluate=bench.eval_scene
    elif kind=='matched-test':
        from matched_baselines import record,METHODS,CONDITIONS
        methods=list(METHODS);conditions=list(CONDITIONS)
        jobs=lambda s:(s,data,state['seed'])
        evaluate=record
    elif kind=='denoise-holdout':
        from denoise_heldout import evaluate,summarize,METHODS,CONDITIONS,SEED
        assert state['seed']==SEED
        methods=list(METHODS);conditions=list(CONDITIONS)
        jobs=lambda s:(s,data)
    elif dev:
        from reconstruction_study import scene_run,MODES
        subset=set(state['scene_ids'])
        scenes=[s for s in scenes if s['scene_id'] in subset]
        assert len(scenes)==len(subset)==state['scene_count']
        conditions=list(MODES)
        methods=['frozen_r111','gain_gff','first_denoise_estimated','after_weights_estimated',
                 'first_denoise_known_injected','after_weights_known_injected']
        jobs=lambda s:(s,data,state['seed'])
        evaluate=scene_run
    else:
        raise ValueError(kind)
    for c in conditions:
        if not dev:
            assert tuple(state['conditions'][c])==bench.CONDITIONS[c]
    expected=set(itertools.product(conditions,methods))
    sid_set={s['scene_id'] for s in scenes}
    assert len(sid_set)==state.get('scenes',state.get('scene_count'))
    by={}
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open() as f:
            read=csv.DictReader(f); fields=read.fieldnames
            for row in read:
                sid=row.get('scene')
                if sid not in sid_set:
                    raise ValueError(f'Unexpected scene: {sid}')
                by.setdefault(sid,[]).append(row)
    else:
        fields=None
    numeric=['psnr','mae']+(['detail_mse'] if dev else [])
    if kind not in ('test-seed-2','reconstruction-dev'):
        numeric.append('ssim')
    if kind=='denoise-holdout':
        numeric.append('seconds')
    def row_set(records,sid):
        keys={(r.get('condition'),r.get('method')) for r in records}
        if keys-expected or len(keys)!=len(records):
            raise ValueError(f'Duplicate or unknown rows: {sid}')
        if keys!=expected:
            return False
        for r in records:
            if int(r['seed'])!=state['seed']:
                raise ValueError(f'Unexpected seed: {sid}')
            for k in numeric:
                if not math.isfinite(float(r[k])):
                    raise ValueError((sid,k))
        return True
    kept={sid:rs for sid,rs in by.items() if row_set(rs,sid)}
    incomplete=sorted(set(by)-set(kept))
    restart_pre=list(state.get('resume_checkpoints',[]))
    state['resume_checkpoints']=restart_pre+[{'preserved_scenes':len(kept),'partial_scenes_repeated':incomplete,
       'previous_metrics_sha256':bench.sha(csv_path) if csv_path.exists() else None}]
    if incomplete:
        atomic_csv(csv_path,[r for rs in kept.values() for r in rs],fields)
    atomic_text(q,json.dumps(state,indent=2)+'\n')
    if kept and not fields:
        raise RuntimeError('No header on existing data')
    start=time.monotonic()
    print(kind,'preserved',len(kept),'of',len(scenes),flush=True)
    pending=[s for s in scenes if s['scene_id'] not in kept]
    with ProcessPoolExecutor(workers) as pool,csv_path.open('a',newline='') as h:
        futures={pool.submit(evaluate,jobs(s)):s['scene_id'] for s in pending}
        for fut in as_completed(futures):
            sid=futures[fut]
            result=fut.result()
            rows=result[1] if isinstance(result,tuple) else result
            assert all(r['scene']==sid for r in rows) and row_set(rows,sid)
            if fields is None:
                fields=list(rows[0]); csv.DictWriter(h,fields).writeheader()
            csv.DictWriter(h,fields).writerows(rows)
            h.flush()
            import os
            os.fsync(h.fileno())
            kept[sid]=rows
            print(sid,len(kept),round(time.monotonic()-start,1),flush=True)
    ordered=[r for s in scenes for r in kept[s['scene_id']]]
    atomic_csv(csv_path,ordered,fields)
    state.update(rows=len(ordered),metrics_sha256=bench.sha(csv_path))
    if kind=='denoise-holdout':
        typed=[{**r,'seconds':float(r['seconds'])} for r in ordered]
        summary=summarize(typed,primary)
        if primary:
            state['primary_metrics_sha256']=bench.sha(primary/'metrics.csv')
    elif dev:
        import numpy as np
        summary=dict(scene_count=len(scenes),seed=state['seed'],
                     means={c:{m:{k:float(np.mean([float(r[k]) for r in ordered if r['condition']==c and r['method']==m]))
                                  for k in ('psnr','detail_mse','mae')}
                               for m in methods} for c in conditions})
    elif kind in ('test','test-seed-2'):
        from summarize import summarize
        summary=summarize([csv_path])
    else:
        summary=None
    if summary is not None:
        atomic_text(out/'summary.json',json.dumps(summary,indent=2)+'\n')
    state['status']='complete'
    atomic_text(q,json.dumps(state,indent=2)+'\n')
    print('complete',kind,len(scenes),len(ordered),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('test','test-seed-2','matched-test','denoise-holdout','reconstruction-dev'))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--primary',type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    with (a.output/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        resume(a.kind,a.output,a.data,a.workers,a.primary)
