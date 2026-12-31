"""Unit checks using an invented square tumor only. No files or models needed."""
import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist

from paired_patterns import B, aggregate, conditions, score, synthesize


class TestPatterns(unittest.TestCase):
    def setUp(self):
        tumor = np.zeros((9, 9), bool)
        tumor[2:7, 2:7] = True
        d = distance_transform_edt(tumor)
        self.tumor, self.rim = tumor, tumor & (d <= 1)
        self.base = np.tile([0.12, 0.0009, 0.020], (25, 1))

    def test_band_and_exclusions(self):
        rows = list(conditions(distance_transform_edt(self.tumor)[self.tumor]))
        self.assertEqual([w for _, w, *_ in rows if w], [1, 2])
        self.assertEqual(len(list(conditions(np.ones(12)))), 1)
        self.assertFalse(any(w for _, w, *_ in conditions(np.array([1, 1, 2]))))
        self.assertEqual([j for name,*_,j in rows if name.startswith('combined_')],list(range(5)))

    def test_two_regions(self):
        for strength in (0.25,0.5,0.75,1.0):
            y,z = synthesize(self.base,self.tumor,self.rim,strength,0.,False)
            self.assertTrue(np.all(y[:,0]==1.))
            self.assertTrue(np.all(np.diff(y, axis=1)<0.))
            edge = self.rim[self.tumor]
            np.testing.assert_allclose(z[edge],0.020+0.010*strength)
            np.testing.assert_allclose(z[~edge],0.020-0.010*strength)

    def test_local_weights_and_signal_mix(self):
        coords = np.argwhere(self.tumor)
        for sd in (0.5,1.0):
            kernel = np.exp(-cdist(coords,coords,'sqeuclidean')/(2*sd**2))
            kernel[cdist(coords,coords,'chebyshev')>4*sd] = 0
            w = kernel[:,self.rim[self.tumor]].sum(1)/kernel.sum(1)
            graded, target = synthesize(self.base,self.tumor,self.rim,1.,sd,False)
            np.testing.assert_allclose(target,.010+.020*w)
            mixed, effective = synthesize(self.base,self.tumor,self.rim,1.,sd,True)
            high = .82*np.exp(-B*.000585)+.18*np.exp(-B*.030)
            low = .94*np.exp(-B*.00135)+.06*np.exp(-B*.010)
            np.testing.assert_allclose(mixed,low+np.outer(w,high-low))
            np.testing.assert_allclose(effective,.010+.020*(3*w)/(1+2*w))
            self.assertTrue(np.any(np.abs(mixed-graded)>1e-4))
            self.assertTrue(np.all(effective>=target-1e-14))

    def test_metric_units_and_strict_ties(self):
        edge = self.rim[self.tumor]
        ref = np.where(edge,.030,.010)
        a = np.where(self.rim,.036,.022)
        b = np.where(self.rim,.020,.010)
        def metrics(x,y):
            return score([(None,x),(None,y)],self.tumor,edge,ref)
        v = metrics(a,b)
        np.testing.assert_allclose(v,[np.sqrt(.544),6.,30.,4/15,10.,50.])
        rows = [[20.,16,9,*v,*metrics(b,b)]]
        summary = aggregate(rows)
        self.assertEqual(summary['cnn']['joint_n'],1)
        self.assertEqual(summary['mlp']['joint_n'],0)
        self.assertEqual(summary['large_n'],0)


if __name__ == '__main__':
    unittest.main()
