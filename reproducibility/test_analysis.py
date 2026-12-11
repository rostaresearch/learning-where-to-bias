import io
import pickle
import unittest
import numpy as np
from common import first_event, minimum_image, NumericUnpickler
from analyze_paths import loss_after_hydration
from route_model import model_current

class ScientificChecks(unittest.TestCase):
    def test_water_loss_not_entry(self):
        self.assertEqual(first_event([3,2.7,2.1],2.8)['status'],'already_satisfied_at_start')
        self.assertEqual(loss_after_hydration([2,2.9,2.95,2.4])['index'],3)
        self.assertEqual(first_event([2,2.3,2.7],2.8)['status'],'not_observed_before_end')
        self.assertEqual(first_event([2,1.4,1.0],1.5,direction=-1)['index'],1)
        self.assertEqual(first_event([2,1.4,1.0],1.5,direction=-1,persistence=2)['index'],1)

    def test_terminal_crossing_not_persistence(self):
        self.assertEqual(first_event([2,2.1,3],2.8,persistence=1)['index'],2)
        self.assertEqual(first_event([2,2.1,3],2.8,persistence=2)['status'],'not_observed_before_end')
        self.assertEqual(first_event([2,3,np.nan,3],2.8,persistence=2)['status'],'not_observed_before_end')

    def test_periodic_neighbor(self):
        np.testing.assert_allclose(minimum_image(np.array([9.5,-9.5,0]),np.array([10,10,10])),[-.5,.5,0])

    def test_reversible_current_shift_invariance(self):
        energy=np.array([[0,1,3],[1,2,1],[3,1,0.]])
        f,d=model_current(energy,3,0,8,1.)
        g,_=model_current(energy+40,3,0,8,1.)
        self.assertAlmostEqual(np.minimum(f,g).sum(),1.)
        self.assertLess(d['detailed_balance_max_absolute'],1e-14)
        self.assertTrue(np.all(f>=0))
        self.assertAlmostEqual(f.sum(),1.)

    def test_no_arbitrary_pickle_global(self):
        with self.assertRaises(pickle.UnpicklingError):
            NumericUnpickler(io.BytesIO(pickle.dumps(eval))).load()

if __name__=='__main__':unittest.main()
