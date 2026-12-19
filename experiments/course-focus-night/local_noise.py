"""Exploratory spatial noise extension. Do not use to fit the frozen test.

The global method assumes the same noise variance at every pixel of each input.
This extension estimates a coarse variance field from fixed tiles with the
existing cross-fit estimator, then subtracts the per-position variance
contributed by the filter stencil.
"""
import numpy as np
from scipy.ndimage import convolve, laplace, maximum_filter, median_filter, map_coordinates

from reliable_focus.core import box, gray, guided_filter, noise_sigma
from reliable_focus.crossfit_floor import estimate_crossfit
from fusion import LAP_NOISE_GAIN, SIZE, MIN_SUPPORT

K2=np.array([[0.,1.,0.],[1.,16.,1.],[0.,1.,0.]])
LUMA_NORM=np.linalg.norm([.299,.587,.114])


def noise_contribution(variance):
    """Squared filter coefficients for uncorrelated samples; exact in interior."""
    return convolve(variance,K2,mode='reflect')


def spatial_variance(a,b,global_sigmas,tile=96,prior_blocks=8.):
    h,w=a.shape[:2]
    gy=np.linspace(0,h,max(1,round(h/tile))+1,dtype=int)
    gx=np.linspace(0,w,max(1,round(w/tile))+1,dtype=int)
    grid=np.zeros((2,len(gy)-1,len(gx)-1))
    gv=np.asarray(global_sigmas)**2
    for y,(y0,y1) in enumerate(zip(gy[:-1],gy[1:])):
        for x,(x0,x1) in enumerate(zip(gx[:-1],gx[1:])):
            if min(y1-y0,x1-x0)<12:
                grid[:,y,x]=gv
                continue
            sigmas,info=estimate_crossfit(a[y0:y1,x0:x1],b[y0:y1,x0:x1])
            n=info['selected_blocks_per_source_per_fold'] if info['available'] else 0
            weight=n/(n+prior_blocks)
            grid[:,y,x]=(1-weight)*gv+weight*np.asarray(sigmas)**2
    yy=np.interp(np.arange(h),(gy[1:]+gy[:-1]-1)/2, np.arange(len(gy)-1))
    xx=np.interp(np.arange(w),(gx[1:]+gx[:-1]-1)/2, np.arange(len(gx)-1))
    yy,xx=np.meshgrid(yy,xx,indexing='ij')
    return tuple(map_coordinates(g,[yy,xx],order=1,mode='nearest') for g in grid)


def fuse_local(a,b,gain,va,vb):
    ya,yb=gray(a),gray(b)/gain
    ea,eb=laplace(ya)**2,laplace(yb)**2
    # Keep the same score scaling and reconstruction as r111. Only the spatial
    # subtraction term is changed, isolating the experiment's causal factor.
    nu=[LAP_NOISE_GAIN*noise_sigma(y)**2 for y in (ya,yb)]
    var=sum(4*box(2*v*v+4*v*np.maximum(e-v,0),SIZE)/SIZE**2
            for e,v in zip((ea,eb),nu))
    delta=ea-eb-noise_contribution(va-vb/gain**2)
    gap=box(delta,SIZE)
    clip=b>=.998 if gain>1. else np.zeros_like(b,dtype=bool)
    if clip.any():
        common=maximum_filter(clip.any(2).astype(np.uint8),size=3)==0
        coverage=box(common.astype(float),SIZE).clip(0.,1.)
        stable=coverage>=MIN_SUPPORT
        reduced=box(np.where(common,delta,0.),SIZE)/np.maximum(coverage,MIN_SUPPORT)
        strength=np.where(stable,coverage,0.)
        gap=gap+strength*(reduced-gap)
        var=var/np.maximum(np.where(stable,coverage,1.),MIN_SUPPORT)
    score=gap/np.sqrt(var+1e-8)
    wa=guided_filter((ya+yb)/2,median_filter(1/(1+np.exp(-np.clip(score,-30,30))),size=SIZE,mode='reflect'))
    bn=b/gain
    if clip.any():
        bn=np.where(clip,np.maximum(bn,a),bn)
    return np.clip(wa[...,None]*a+(1-wa[...,None])*bn,0.,1.)
