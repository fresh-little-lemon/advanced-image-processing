"""Fuse one aligned pair using the tested NLM + GFF + highlight-repair pipeline.

Use --gain 1 when the images have the same measured exposure scale.
Without --gain, use the same relative-gain estimator as the experiments.
The output is on the first image's exposure scale.
"""
import argparse
from pathlib import Path
from PIL import Image
from benchmark import np,decode_srgb,encode_srgb,read_rgb,relative_gain,estimate_crossfit
from baselines_gff import GFFConfig,fuse_gff
from hybrid_gff_study import repair_b
from nlm_exact_buffers import denoise_buffered

PROFILE=GFFConfig(profile='continuous_shared_gray')
NORM=float(np.linalg.norm([.299,.587,.114]))

def fuse_linear_pair(a,b,gain=None,radius=5):
    """Return (linear RGB, exposure gain used); gain is B divided by A."""
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<16:
        raise ValueError('aligned inputs must have the same RGB shape and at least 16 rows/columns')
    for x in (a,b):
        if not np.isfinite(x).all() or (x<0).any() or (x>1).any():
            raise ValueError('expected finite linear RGB values in [0, 1]')
    if radius not in (3,5):
        raise ValueError('radius 3 (faster) or 5 (default) only')
    g=float(relative_gain(a,b) if gain is None else gain)
    if not np.isfinite(g) or g<=0:
        raise ValueError('gain must be positive and finite')
    (s1,s2),_=estimate_crossfit(a,b)
    aa=denoise_buffered(a,float(s1/NORM),radius=radius)
    bb=denoise_buffered(np.clip(b/g,0,1),float(s2/(NORM*g)),radius=radius)
    result=fuse_gff([aa,repair_b(aa,b,bb,g)],PROFILE)
    return result,g

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path);p.add_argument('second',type=Path)
    p.add_argument('output',type=Path,help='new .png output (no overwrite)')
    p.add_argument('--gain',type=float)
    p.add_argument('--radius',type=int,choices=(3,5),default=5)
    o=p.parse_args()
    if o.output.suffix.lower()!='.png': p.error('output must be a .png file')
    if o.output.exists():raise FileExistsError(o.output)
    x,y=(decode_srgb(read_rgb(f,profile_policy='encoded_ignore')) for f in (o.first,o.second))
    out,g=fuse_linear_pair(x,y,gain=o.gain,radius=o.radius)
    result=Image.fromarray(np.uint8(np.round(255*np.clip(encode_srgb(out),0,1))))
    with o.output.open('xb') as h:result.save(h,format='PNG')
    print(f'B/A exposure gain used: {g:.8g}')

if __name__=='__main__':
    main()
