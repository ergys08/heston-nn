import unittest
import math
import numpy as np
from coordinates import variance_moments, b_for_eta, dependence, rho_for_location

class TestCoordinates(unittest.TestCase):
    def test_eta_formula(self):
        for a in (.1,1,10):
            b=2.
            m=variance_moments(a,b,1.)
            exact=b*(2*a-3+4*math.exp(-a)-math.exp(-2*a))/a**2
            self.assertAlmostEqual(m.VJ,exact,places=10)
            self.assertAlmostEqual(m.EJ,1.)
    def test_eta_inversion(self):
        for a in (.01,1,100):
            for c in (.01,1,100):
                for eta in (.001,1.,10.):
                    m=variance_moments(a,b_for_eta(a,c,eta),c)
                    self.assertAlmostEqual(m.VJ/m.EJ**2,eta,places=9)
    def test_drift_free(self):
        m=variance_moments(1.,3.,1.)
        for r in (-.9,0,.9):
            self.assertAlmostEqual(dependence(m,0.,r)["C_loc"],r*r)
        self.assertTrue(np.allclose(rho_for_location(m,0.,.49),[-.7,.7]))
    def test_finite_d_roots(self):
        for a in (.1,1,10):
            for c in (.1,1,10):
                m=variance_moments(a,3.,c)
                for d in (.001,.04,1.):
                    for r in (-.95,-.3,0,.3,.95):
                        t=dependence(m,d,r)["C_loc"]
                        roots=rho_for_location(m,d,t)
                        self.assertTrue(any(abs(r-z)<1e-7 for z in roots))
    def test_unattainable(self):
        m=variance_moments(1.,5.,1.)
        self.assertTrue(all(math.isnan(z) for z in rho_for_location(m,.04,0.)))

if __name__=="__main__":
    unittest.main()
