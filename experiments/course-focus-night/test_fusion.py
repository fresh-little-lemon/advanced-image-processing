"""Physics and numerical checks; no dataset or private state required."""
import unittest
import numpy as np
from scipy.ndimage import laplace, gaussian_filter
from fusion import fuse, fuse_variants, estimate_gain
from reliable_focus.crossfit_fusion import fuse_crossfit

class FusionTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(41)
        self.a=rng.uniform(.12,.48,(72,75,3))
        self.b=gaussian_filter(self.a,(1.,1.,0.))

    def test_known_gain(self):
        self.assertAlmostEqual(estimate_gain(self.a,1.6*self.a),1.6,places=13)
        out=fuse(self.a,1.6*self.a)
        np.testing.assert_allclose(out,self.a,atol=1e-12)

    def test_clipped_source_never_wins(self):
        b=self.b.copy()
        b[8:18,8:18]=1.
        out,w,_=fuse(self.a,b,return_details=True)
        np.testing.assert_array_equal(w[8:18,8:18],1.)
        np.testing.assert_array_equal(out[8:18,8:18],self.a[8:18,8:18])

    def test_legacy_exact_when_only_noise_flag(self):
        f=(False,False,True)
        old=fuse_crossfit(self.a,self.b)
        new=fuse_variants(self.a,self.b,[f])[0][f]
        np.testing.assert_allclose(old,new,rtol=0.,atol=1e-10)

    def test_noise_amplification(self):
        rng=np.random.default_rng(9)
        n=rng.normal(0, .012,(1024,1024))
        r=laplace(n)[1:-1,1:-1]
        self.assertLess(abs(np.mean(r*r)/(20*.012**2)-1),.015)

if __name__=='__main__':
    unittest.main()
