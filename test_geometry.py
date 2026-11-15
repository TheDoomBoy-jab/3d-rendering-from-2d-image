import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from train_local import signed_distance, paired_files, geometry_loss
import tensorflow as tf

class GeometryTests(unittest.TestCase):
    def test_occupancy_conversion_has_correct_sign(self):
        occupancy = np.zeros((32,32,32)); occupancy[10:20,10:20,10:20] = 1
        field = signed_distance(occupancy)
        self.assertTrue(np.all(field[occupancy == 1] < 0))
        self.assertTrue(np.all(field[occupancy == 0] > 0))
    def test_nonbinary_labels_rejected(self):
        with self.assertRaises(ValueError): signed_distance(np.full((32,32,32), .5))
    def test_unmatched_pairs_rejected(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);(root/'images').mkdir();(root/'voxels').mkdir()
            (root/'images/a.jpg').touch()
            with self.assertRaises(ValueError): paired_files(root)
    def test_unit_gradient_plane_has_zero_geometry_penalty(self):
        x=tf.linspace(-1.,1.,32);field=tf.broadcast_to(x[None,:,None,None],(1,32,32,32))
        self.assertLess(float(geometry_loss(field,field)), 1e-6)

if __name__=='__main__': unittest.main()
