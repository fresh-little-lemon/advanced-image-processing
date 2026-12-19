import unittest
import numpy as np
from scipy.ndimage import gaussian_filter
from refinement import relative_gain, refined

class RefinementTest(unittest.TestCase):
    def setUp(self):
        self.a=np.random.default_rng(4).uniform(.15,.48,(63,71,3))
        self.b=self.a.copy()

    def test_deadband_prevents_color_shift(self):
        self.assertEqual(relative_gain(self.a,self.a*1.02),1.)
        self.assertAlmostEqual(relative_gain(self.a,.65*self.a),.65,places=12)
        self.assertAlmostEqual(relative_gain(self.a,1.7*self.a),1.7,places=12)

    def test_nominal_clipped_white_unchanged(self):
        self.b[10:20,10:20]=1.
        off=refined(self.a,self.b,1.,(0.,0.),False,False)
        on=refined(self.a,self.b,1.,(0.,0.),True,False)
        np.testing.assert_array_equal(off,on)

    def test_partial_saturation_repair_keeps_measurement_lower_bound(self):
        self.a[10:20,10:20,0]=.8
        self.b[:]=np.clip(1.7*self.a,0,1)
        out,weight=refined(self.a,self.b,1.7,(0.,0.),True,False,return_details=True)
        np.testing.assert_allclose(out,self.a,atol=1e-12)
        self.assertTrue(np.all((weight>=0)&(weight<=1)))

    def test_support_repair_handles_real_blur(self):
        a=self.a.copy()
        a[10:20,10:20,0]=.95
        b=np.clip(1.7*gaussian_filter(a,(1.1,1.1,0)),0,1)
        out=refined(a,b,relative_gain(a,b),(0.,0.),True,True)
        self.assertEqual(out.shape,a.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.all((out>=0)&(out<=1)))

if __name__=='__main__':
    unittest.main()
