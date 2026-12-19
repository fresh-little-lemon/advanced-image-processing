"""Select a fixed candidate on development scenes before held-out evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
from summarize import summarize

STRESS=('dark_b','bright_b','dark_b_noise','bright_b_noise')
UNSCALED=('clean','noise_a','noise_b','noise_b_strong','equal_noise')
# Simpler alternatives first: each extra module must add at least .05 dB.
CANDIDATES=('r100','r101','r110','r111')

def main(dev,output):
    paths=[p/'metrics.csv' for p in dev]
    for p in dev:
        run=json.loads((p/'protocol.json').read_text())
        assert run['status']=='complete' and run['split']=='dev' and run['scenes']==26
        assert hashlib.sha256((p/'metrics.csv').read_bytes()).hexdigest()==run['metrics_sha256']
    result=summarize(paths)
    scores={}
    best='001'; current=-float('inf')
    for m in CANDIDATES:
        stress=sum(result['means'][c][m]['psnr'] for c in STRESS)/len(STRESS)
        delta=sum(result['means'][c][m]['psnr']-result['means'][c]['001']['psnr']
                  for c in UNSCALED)/len(UNSCALED)
        scores[m]=dict(stress_psnr=stress, unscaled_delta_vs_001=delta)
        if delta>=-.20 and stress>current+.05:
            best,current=m,stress
    freeze=dict(candidates=scores, selected=best, dev_scene_count=result['scene_count'],
                metric='equal-weight mean of the four exposure stress conditions',
                parsimony_min_increment_db=.05,
                nonexposure_guard='Mean over five no-gain conditions no more than 0.20 dB below 001',
                note='Freeze this choice before any test run. Keep all ablations in the report.',
                dev_hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
    with output.open('x') as f:
        f.write(json.dumps(freeze,indent=2)+'\n')
    print(json.dumps(freeze,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('development_runs',nargs='+',type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    main(a.development_runs,a.output)
