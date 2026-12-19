"""Run with python -m unittest discover -s experiments/course-focus-night."""
import unittest
import numpy as np
from pyramid_baseline import _weight, fuse_pyramid


class TestPyramidBaseline(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(19)

    def test_swap_and_shape(self):
        for h, w in [(2, 3), (4, 4), (7, 11), (31, 30), (64, 63)]:
            a, b = self.rng.random((2, h, w, 3))
            r = fuse_pyramid(a, b)
            self.assertEqual(r.shape, a.shape)
            self.assertTrue(np.isfinite(r).all() and r.min() >= 0 and r.max() <= 1)
            np.testing.assert_allclose(r, fuse_pyramid(b, a), rtol=0, atol=1e-13)

    def test_dc_and_color(self):
        a = np.ones((73, 54, 3))*[.2, .4, .6]
        b = np.ones_like(a)*[.5, .3, .1]
        np.testing.assert_allclose(fuse_pyramid(a, b), (a+b)/2, rtol=0, atol=1e-14)

    def test_selection_and_average(self):
        g = np.ones((5, 7))
        np.testing.assert_allclose(_weight(3*g, g), 1)
        np.testing.assert_allclose(_weight(g, 3*g), 0)
        np.testing.assert_allclose(_weight(g, g), .5)
        np.testing.assert_allclose(_weight(g, -g), .5)
        np.testing.assert_allclose(_weight(g, 0.9*g), 1 - (2*.9/(1+.9**2)-.85)/.3)

    def test_reconstruction_approximation(self):
        a = self.rng.uniform(.2, .8, (63, 65, 3))
        r = fuse_pyramid(a, a)
        self.assertLess(np.sqrt(np.mean((r-a)**2)), .015)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fuse_pyramid(np.zeros((4, 4, 3)), np.zeros((4, 3, 3)))
        with self.assertRaises(ValueError):
            fuse_pyramid(np.full((4, 4, 3), np.nan), np.zeros((4, 4, 3)))
