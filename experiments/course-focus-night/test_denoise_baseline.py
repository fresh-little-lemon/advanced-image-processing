"""Denoise baseline checks independent of the fusion datasets."""
import unittest
import numpy as np
from denoise_baseline import denoise_nlm


def slow_nlm(x, sigma):
    """Direct pixelwise formula for small fields (search covers the image)."""
    padded=np.pad(x,((1,1),(1,1),(0,0)),mode='reflect')
    out=np.zeros_like(x)
    for i,j in np.ndindex(x.shape[:2]):
        patch=padded[i:i+3,j:j+3]
        w=[]
        rgb=[]
        for u,v in np.ndindex(x.shape[:2]):
            if (i,j)==(u,v):
                continue
            sq=np.mean((patch-padded[u:u+3,v:v+3])**2)
            w.append(np.exp(-max(sq-2*sigma**2,0)/(.55*sigma)**2))
            rgb.append(x[u,v])
        w.append(max(w))
        rgb.append(x[i,j])
        out[i,j]=np.average(rgb,weights=w,axis=0)
    return out


class TestDenoiseBaseline(unittest.TestCase):
    def test_matrix_against_brute_force(self):
        x=np.random.default_rng(19).normal(.55,.08,(4,3,3)).clip(0,1)
        np.testing.assert_allclose(denoise_nlm(x,.07),slow_nlm(x,.07),
                                   rtol=1e-6,atol=3e-7)

    def test_dc_and_no_noise(self):
        for h,w in ((63,65),(3,4),(1,5),(32,20)):
            x=np.tile(np.array([.25,.5,.75]),(h,w,1))
            np.testing.assert_allclose(x,denoise_nlm(x,.02),rtol=0,atol=1e-6)
            self.assertIs(denoise_nlm(x,0),x)

    def test_stationary_noise(self):
        x=np.random.default_rng(5).normal(.45,.043,(63,71,3))
        y=denoise_nlm(x,.043)
        self.assertLess(np.mean((y-.45)**2),.7*np.mean((x-.45)**2))

    def test_transpose(self):
        x=np.random.default_rng(27).normal(.35,.06,(49,67,3))
        np.testing.assert_allclose(denoise_nlm(x,.06),
                                   denoise_nlm(x.transpose(1,0,2),.06).transpose(1,0,2),
                                   rtol=1e-6,atol=3e-7)
