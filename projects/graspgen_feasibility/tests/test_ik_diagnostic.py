"""Numerical IK initialization must not replace the actual path start."""
import unittest
from types import SimpleNamespace
import numpy as np
from simulation.planning import PlanningError
from simulation.ve_ik_diagnostic import seed_bank, solve_from_seed


class DiagnosticTests(unittest.TestCase):
    def test_alternate_initialization_does_not_bypass_continuity(self):
        actual=np.zeros(6)
        alternate=np.full(6,3.5)
        scene=SimpleNamespace(ik=lambda *args: alternate.copy())
        with self.assertRaisesRegex(PlanningError,'ik_branch_discontinuity'):
            solve_from_seed(scene,[0,0,0],[0,0,0,1],alternate,actual)

    def test_seed_bank_is_fixed_bounded_and_keeps_original_first(self):
        start=np.array([0,-1.54,1.34,-1.37,-np.pi/2,0])
        saved=start.copy()
        limits=np.array([[-2*np.pi,2*np.pi]]*6)
        first=seed_bank(start,limits,33,20261118)
        second=seed_bank(start,limits,33,20261118)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_array_equal(start,saved)
        np.testing.assert_array_equal(first[0],start)
        self.assertEqual(len(first),33)
        self.assertTrue(np.all(np.abs(first)<=np.pi))


if __name__=='__main__':
    unittest.main()
