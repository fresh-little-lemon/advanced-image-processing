"""Exposure-normalized, support-aware focus fusion in linear RGB."""
from itertools import product

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, laplace, median_filter

from reliable_focus.core import box, gray, guided_filter, noise_sigma, validate
from reliable_focus.crossfit_floor import estimate_crossfit

# In a five-point Laplacian the center coefficient is -4 and its four
# neighbors have coefficient +1, so IID noise variance is amplified by 20.
LAP_NOISE_GAIN = 20
RADIUS = 3
SIZE = 2 * RADIUS + 1
MIN_SUPPORT = 0.5


def estimate_gain(a, b):
    """Estimate brighter/darker source B relative to output exposure A."""
    valid = lambda im: (im.max(axis=2) < 0.985)
    common = minimum_filter((valid(a) & valid(b)).astype(np.uint8), size=5) != 0
    ya, yb = box(gray(a), 5), box(gray(b), 5)
    common &= (ya >= 0.04) & (yb >= 0.04)
    if np.count_nonzero(common) < 32:
        return 1.0
    d = np.median(np.log(yb[common]) - np.log(ya[common]))
    return float(np.exp(np.clip(d, -np.log(4), np.log(4))))


def weights_pair(a, b, sigmas, use_support, correction, gain):
    """Return the map of A weights and support fraction.

    Partial support affects only the comparison of focus responses. At a
    clipped pixel, prefer the other source if that source is not clipped.
    """
    ya, yb = gray(a), gray(b) / gain
    ya2, yb2 = laplace(ya)**2, laplace(yb)**2
    y2 = (ya2, yb2)
    nu = [LAP_NOISE_GAIN * noise_sigma(y)**2 for y in (ya, yb)]
    varproxy = sum(4 * box(2*v*v + 4*v*np.maximum(e-v, 0), SIZE)/SIZE**2 for e, v in zip(y2, nu))
    d = ya2-yb2
    if correction:
        d = d - LAP_NOISE_GAIN*(sigmas[0]**2 - (sigmas[1]/gain)**2)
    raw_gap = box(d, SIZE)
    a_clipped = a.max(axis=2) >= .998
    b_clipped = b.max(axis=2) >= .998
    common = maximum_filter((a_clipped|b_clipped).astype(np.uint8), size=3) == 0
    coverage = box(common.astype(float), SIZE).clip(0., 1.)
    if use_support:
        supported = box(np.where(common, d, 0.), SIZE)/np.maximum(coverage, MIN_SUPPORT)
        raw_gap = np.where(coverage>=MIN_SUPPORT, supported, raw_gap)
        # Approximate variance inflation as support decreases. As in the
        # original model this is a score scale, not a posterior calibration.
        varproxy = np.where(coverage>=MIN_SUPPORT, varproxy/np.maximum(coverage, MIN_SUPPORT), varproxy)
    score = raw_gap / np.sqrt(varproxy + 1e-8)
    soft = 1/(1+np.exp(-np.clip(score, -30., 30.)))
    wa = guided_filter((ya+yb)/2, median_filter(soft, size=SIZE, mode="reflect"))
    if use_support:
        wa = np.where(a_clipped & ~b_clipped, 0., wa)
        wa = np.where(b_clipped & ~a_clipped, 1., wa)
    return wa, float(np.mean(coverage>=MIN_SUPPORT))


def fuse_variants(a, b, flags, return_details=False):
    """All flags tuples are (gain normalization, support mask, noise subtraction)."""
    a, b = validate(a), validate(b)
    if a.shape != b.shape:
        raise ValueError("Aligned same-size RGB inputs required.")
    gain = estimate_gain(a,b) if any(i[0] for i in flags) else 1.
    sigmas, info = estimate_crossfit(a,b) if any(i[2] for i in flags) else ((0.,0.), {})
    out = {}
    for flag in flags:
        ng, support, corr = flag
        g = gain if ng else 1.
        wa, coverage = weights_pair(a,b,sigmas,support,corr,g)
        fused = np.clip(wa[...,None]*a+(1-wa[...,None])*(b/g), 0., 1.)
        out[flag] = (fused, wa, coverage) if return_details else fused
    return out, dict(gain_b_over_a=gain, sigmas_luma=list(sigmas), **info)


def fuse(a,b,**kw):
    flag = (True,True,True)
    return fuse_variants(a,b,[flag],**kw)[0][flag]
