"""Controlled noise autocorrelation changes Laplacian energy amplification."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import laplace, gaussian_filter

SHAPE=(128,128)
SEEDS=128
CASES=('independent','smooth_0.7','smooth_1.3','row_common')

def correlate(x,kind):
    if kind=='independent':
        return x
    if kind=='row_common':
        return np.repeat(x[:,0,None],x.shape[1],axis=1)
    return gaussian_filter(x,float(kind.split('_')[1]),mode='wrap')

def gain_theory(kind):
    if kind=='row_common':
        # Horizontal neighbors are equal to the center, so the Laplacian
        # reduces to the one-dimensional [1,-2,1] vertical stencil.
        return 6.
    impulse=np.zeros(SHAPE)
    impulse[SHAPE[0]//2,SHAPE[1]//2]=1.
    k=correlate(impulse,kind)
    return float(np.sum(laplace(k,mode='wrap')**2)/np.sum(k*k))

def run():
    metrics={}
    for kind in CASES:
        expected=gain_theory(kind)
        ratios=[]
        for seed in range(SEEDS):
            z=correlate(np.random.default_rng(seed).standard_normal(SHAPE),kind)
            z-=z.mean()
            ratios.append(float(np.mean(laplace(z,mode='wrap')**2)/np.mean(z*z)))
        observed=float(np.mean(ratios))
        assert abs(observed/expected-1.)<.025
        metrics[kind]=dict(expected_gain=expected,empirical_gain=observed,
                           empirical_q05_q95=np.quantile(ratios,[.05,.95]).tolist(),
                           iid_formula_over_actual=20/expected)
    return dict(samples_per_condition=SEEDS,shape=SHAPE,metrics=metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    value=run()
    with args.output.open('x') as f:
        f.write(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value,indent=2))
