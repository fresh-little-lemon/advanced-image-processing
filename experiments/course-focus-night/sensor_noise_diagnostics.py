"""Compare blind global noise estimates with the injected spatial variance."""
import argparse
import csv
import json
from pathlib import Path
from benchmark import ROOT,np,read_scene,estimate_crossfit,gray,sha
from hybrid_sensor_noise_study import CASES, expose

LUMA2=float(np.sum(np.array([.299,.587,.114])**2))

def analyze(a,b,seed,index,cid):
    g,qa,qb,read=CASES[cid]
    rng=np.random.default_rng(np.random.SeedSequence([seed,index,list(CASES).index(cid)]))
    aobs=expose(a,1,qa,read,rng);bobs=expose(b,g,qb,read,rng)
    sa,sb=estimate_crossfit(aobs,bobs)[0]
    # Sum independent RGB channel variances under the injected signal model.
    v=(a/qa+(read/255)**2)@np.square(np.array([.299,.587,.114]))
    w=(g*b/qb+(read/255)**2)@np.square(np.array([.299,.587,.114]))
    q=lambda z:np.quantile(z,[.1,.9])
    pa,pb=q(v),q(w)
    return dict(a_estimate=sa**2,b_estimate=sb**2,a_true_avg=float(v.mean()),b_true_avg=float(w.mean()),
                a_90_10=float(pa[1]/pa[0]),b_90_10=float(pb[1]/pb[0]),
                a_est_true_ratio=float(sa**2/v.mean()),b_est_true_ratio=float(sb**2/w.mean()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261272)
    args=p.parse_args()
    scenes=json.loads((ROOT/'data/manifests/validation_v1.json').read_text())
    assert len(scenes)==26 and all(x['split']=='validation' for x in scenes)
    out=[]
    for s in scenes:
        x=read_scene(s,args.data);sid=s['scene_id']
        for c in CASES:
            out.append(dict(scene=sid,seed=args.seed,condition=c,**analyze(x['A'],x['B'],args.seed,int(sid[-3:]),c)))
    with args.output.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    summary={}
    for c in CASES:
        rr=[x for x in out if x['condition']==c]
        summary[c]={k:float(np.median([x[k] for x in rr])) for k in
                    ('a_90_10','b_90_10','a_est_true_ratio','b_est_true_ratio')}
    path=args.output.with_suffix('.json')
    with path.open('x') as f:f.write(json.dumps(dict(csv_sha256=sha(args.output),scene_count=26,summary=summary),indent=2)+'\n')
