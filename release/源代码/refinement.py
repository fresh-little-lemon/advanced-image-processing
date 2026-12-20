"""Exposure-gated clipping repair; changes scoped to the brightened input."""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, laplace, median_filter
from reliable_focus.core import box, gray, guided_filter, noise_sigma
from fusion import LAP_NOISE_GAIN, SIZE, MIN_SUPPORT

GAIN_DEADBAND = 0.04  # |log(B/A)|, approximately a 4 percent gain.
SATURATION = .998


def relative_gain(a, b):
    # Larger smooth neighborhoods reduce the impact of different focus blur.
    # Exclude saturated footprints before averaging ratios.
    v=(a.max(axis=2)<.985)&(b.max(axis=2)<.985)
    support=minimum_filter(v.astype(np.uint8),size=11)!=0
    va,vb=box(gray(a),11),box(gray(b),11)
    support &= (va>=.04)&(vb>=.04)
    if support.sum()<32:
        return 1.
    d=float(np.median(np.log(vb[support])-np.log(va[support])))
    return 1. if abs(d)<GAIN_DEADBAND else float(np.exp(np.clip(d,-np.log(4),np.log(4))))


def refined(a, b, gain, sigmas, support, correction, return_details=False):
    # Keep the exposure convention explicit: A is always the output scale,
    # so only B clipping caused by an upward exposure change is repaired.
    ya,yb=gray(a),gray(b)/gain
    ea,eb=laplace(ya)**2,laplace(yb)**2
    nu=[LAP_NOISE_GAIN*noise_sigma(y)**2 for y in (ya,yb)]
    var=sum(4*box(2*v*v+4*v*np.maximum(e-v,0),SIZE)/SIZE**2
            for e,v in zip((ea,eb),nu))
    delta=ea-eb
    if correction:
        delta-=LAP_NOISE_GAIN*(sigmas[0]**2-(sigmas[1]/gain)**2)
    gap=box(delta,SIZE)
    clip=(b>=SATURATION) if support and gain>1. else np.zeros_like(b,dtype=bool)
    use=clip.any()
    if use:
        common=maximum_filter(clip.any(2).astype(np.uint8),size=3)==0
        coverage=box(common.astype(float),SIZE).clip(0.,1.)
        # With sparse valid samples keep the original score rather than
        # imposing a decision from a handful of partially observed responses.
        stable=coverage>=MIN_SUPPORT
        reduced=box(np.where(common,delta,0.),SIZE)/np.maximum(coverage,MIN_SUPPORT)
        strength=np.where(stable,coverage,0.)
        gap=gap+strength*(reduced-gap)
        var=var/np.maximum(np.where(stable,coverage,1.),MIN_SUPPORT)
    score=gap/np.sqrt(var+1e-8)
    w=guided_filter((ya+yb)/2,median_filter(1/(1+np.exp(-np.clip(score,-30,30))),size=SIZE,mode='reflect'))
    bn=b/gain
    # Unclipped channels are unchanged. In clipped channels, B/gain is a
    # radiometric lower bound; use reference-exposure A only when it exceeds it.
    if use:
        bn=np.where(clip,np.maximum(bn,a),bn)
    fused=np.clip(w[...,None]*a+(1-w[...,None])*bn,0.,1.)
    return (fused,w) if return_details else fused
