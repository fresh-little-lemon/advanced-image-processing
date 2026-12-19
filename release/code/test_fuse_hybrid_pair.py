import unittest
import numpy as np
from scipy.ndimage import gaussian_filter
from fuse_hybrid_pair import fuse_linear_pair
from hybrid_gff_study import repair_b
from baselines_gff import GFFConfig,fuse_gff
from benchmark import relative_gain,estimate_crossfit
from denoise_baseline import denoise_nlm,SEARCH_RADIUS

class PairTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(213)
        x=rng.random((51,59,3))
        blur=gaussian_filter(x,(1.5,1.5,0))
        self.a=x.copy();self.a[:,31:]=blur[:,31:]
        self.b=x.copy();self.b[:,:31]=blur[:,:31]
        self.b=np.clip(self.b+rng.normal(0,.019,self.b.shape),0,1)

    def test_known_equal_exposure_preserves_source_swap(self):
        for r in (3,5):
            ab,g=fuse_linear_pair(self.a,self.b,gain=1,radius=r)
            ba,h=fuse_linear_pair(self.b,self.a,gain=1,radius=r)
            self.assertEqual((g,h),(1.,1.))
            np.testing.assert_allclose(ab,ba,atol=1e-12,rtol=0)

    def test_matches_frozen_hybrid_default_arithmetic(self):
        b=np.clip(self.b*1.35,0,1)
        v,g=fuse_linear_pair(self.a,b)
        n=float(np.linalg.norm([.299,.587,.114]));z=relative_gain(self.a,b)
        (sa,sb),_=estimate_crossfit(self.a,b)
        self.assertEqual(SEARCH_RADIUS,5)
        aa=denoise_nlm(self.a,float(sa/n));bb=denoise_nlm(np.clip(b/z,0,1),float(sb/(n*z)))
        ref=fuse_gff([aa,repair_b(aa,b,bb,z)],GFFConfig(profile='continuous_shared_gray'))
        self.assertEqual(g,z);np.testing.assert_array_equal(v,ref)

    def test_invalid_gain_and_shape_fail_fast(self):
        with self.assertRaises(ValueError):fuse_linear_pair(self.a,self.b,gain=0)
        with self.assertRaises(ValueError):fuse_linear_pair(self.a,self.b[:10])
