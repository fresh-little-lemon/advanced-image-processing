"""Gradient-pyramid baseline after Burt and Kolczynski (ICCV 1993).

P. J. Burt and R. J. Kolczynski, "Enhanced Image Capture Through Fusion",
Proc. Fourth International Conference on Computer Vision, pp. 173–182.
DOI: 10.1109/ICCV.1993.378222.
Paper: https://faculty.runi.ac.il/toky/old_courses/videoproc-07/Handouts/fusion_ICCV93.pdf

This independently implements the fusion rule in Eqs. (2)–(5) with the
original 3x3 support and 0.85 match threshold, and the four directional
bands, binomial filters, and approximate synthesis in Appendix A. No
parameters are fitted or conditioned on the dataset. Implementation
choices: four detail levels (fewer for very small images), mirror
boundaries, RGB detail bands using a shared linear-luma weight, tied
salience averaged, and coarsest Gaussian images averaged. The published
FSD-to-RE approximation does not ensure exact reconstruction when the
two inputs are identical. This is not an official author implementation.
"""
import numpy as np
from scipy.ndimage import convolve1d, uniform_filter

_LUMA = np.array([0.299, 0.587, 0.114])
_BINOM3 = np.array([1, 2, 1]) / 4
_BINOM5 = np.array([1, 4, 6, 4, 1]) / 16
# Axis, diagonal-down, axis, diagonal-up. Scales correspond to d_1..d_4.
_DIRS = ((0, 1, 1.0), (1, -1, 2**-0.5), (1, 0, 1.0), (1, 1, 2**-0.5))


def _smooth(image, kernel):
    return convolve1d(convolve1d(image, kernel, axis=0, mode="mirror"),
                      kernel, axis=1, mode="mirror")


def _mirror_index(length, offset):
    if length == 1:
        return np.zeros(1, dtype=np.intp)
    i = (np.arange(length) + offset) % (2*length - 2)
    return np.minimum(i, 2*length - 2 - i)


def _shift(image, dy, dx):
    return image[np.ix_(_mirror_index(image.shape[0], dy),
                        _mirror_index(image.shape[1], dx))]


def _expand(coarse, output_shape):
    mid = np.zeros(output_shape, dtype=coarse.dtype)
    mid[::2, ::2] = coarse
    return 4 * _smooth(mid, _BINOM5)


def _weight(g1, g2):
    """Eqs. (2),(3),(5): linear transition from selection to averaging."""
    def energy(x):
        return uniform_filter(x, size=3, mode="mirror")
    s1 = np.maximum(energy(g1 * g1), 0)
    s2 = np.maximum(energy(g2 * g2), 0)
    power = s1+s2
    match = np.divide(2*energy(g1*g2), power, out=np.ones_like(power),
                      where=power > 1e-14)
    small = 0.5*np.clip((match - 0.85)/(1 - 0.85), 0, 1)
    return np.where(s1 > s2+1e-14, 1-small,
                    np.where(s2 > s1+1e-14, small, 0.5))


def fuse_pyramid(a, b):
    """Fuse two aligned finite HxWx3 linear RGB arrays in [0,1]."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3
            or min(a.shape[:2]) < 2):
        raise ValueError("Two equally shaped HxWx3 inputs (H,W >= 2) required")
    if any(not np.all(np.isfinite(x)) or np.min(x) < 0 or np.max(x) > 1
           for x in (a, b)):
        raise ValueError("Expected finite linear RGB in [0,1]")
    # Extend before computing differences: reflecting a staggered derivative
    # instead of the source would change the signs of boundary details.
    pad = ((6, 6), (6, 6), (0, 0))
    levels = []
    for _ in range(4):
        if min(a.shape[:2]) < 4:
            break
        ap, bp = np.pad(a, pad, mode="reflect"), np.pad(b, pad, mode="reflect")
        u = ap + _smooth(ap, _BINOM3)
        v = bp + _smooth(bp, _BINOM3)
        lap = np.zeros_like(ap)
        for dy, dx, scale in _DIRS:
            ga = scale * (_shift(u, dy, dx) - u)
            gb = scale * (_shift(v, dy, dx) - v)
            w = _weight(ga @ _LUMA, gb @ _LUMA)[..., None]
            grad = w*ga + (1-w)*gb
            # Eq. (A10) recentered: backward minus forward is -D^2.
            lap += (scale/8) * (_shift(grad, -dy, -dx) - grad)
        # A11 plus A6 approximate FSD-to-reduce-expand conversion.
        levels.append((lap + _smooth(lap, _BINOM5))[6:-6, 6:-6])
        a = _smooth(a, _BINOM5)[::2, ::2]
        b = _smooth(b, _BINOM5)[::2, ::2]
    out = (a+b)*0.5
    for residual in reversed(levels):
        out = _expand(out, residual.shape) + residual
    return np.clip(out, 0, 1)
