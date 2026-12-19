import unittest
import numpy as np
from scipy.ndimage import laplace
from local_noise import noise_contribution, spatial_variance, fuse_local
from refinement import refined
from reliable_focus.crossfit_floor import estimate_crossfit

class LocalNoiseTest(unittest.TestCase):
    def test_constant_variance(self):
        self.assertTrue(np.all(noise_contribution(np.full((20,23),.01))==.2))

    def test_spatial_formula_against_averaged_realization(self):
        rng=np.random.default_rng(19)
        v=np.linspace(.002,.03,30)[None,:]*np.ones((24,1))
        true=noise_contribution(v)
        empirical=np.mean([laplace(rng.standard_normal(v.shape)*np.sqrt(v))**2
                           for _ in range(1024)],axis=0)
        err=np.mean(abs(empirical[1:-1,1:-1]-true[1:-1,1:-1]))/np.mean(true[1:-1,1:-1])
        self.assertLess(err,.055)

    def test_constant_maps_match_frozen(self):
        rng=np.random.default_rng(35)
        a=rng.uniform(.15,.65,(98,101,3));b=np.clip(1.6*a,0,1)
        sigmas,info=estimate_crossfit(a,b)
        out=fuse_local(a,b,1.6,*[np.full(a.shape[:2],s*s) for s in sigmas])
        np.testing.assert_allclose(out,refined(a,b,1.6,sigmas,True,True),atol=1e-11)
        self.assertEqual(spatial_variance(a,b,sigmas)[0].shape,a.shape[:2])

if __name__=='__main__':
    unittest.main()
