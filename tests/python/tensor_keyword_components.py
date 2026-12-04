import unittest

import numpy as np
import plask


class TensorKeywordComponents(unittest.TestCase):

    def setUp(self):
        axes = plask.config.axes
        self.addCleanup(setattr, plask.config, "axes", axes)
        plask.config.axes = "xyz"

    def test_partial_tensors_match_positional_constructor(self):
        cases = [
            (dict(yy=2, zz=3), (2, 3)),
            (dict(zz=3, xx=1, yy=2), (1, 2, 3)),
            (dict(xy=4j, zz=3, yy=2, xx=1), (1, 2, 3, 4j)),
            (dict(yz=6j, xz=5j, xy=4j, zz=3, yy=2, xx=1), (1, 2, 3, 4j, 5j, 6j)),
        ]
        for components, positional in cases:
            with self.subTest(components=components):
                np.testing.assert_array_equal(np.asarray(plask.tensor(**components)),
                                              np.asarray(plask.tensor(*positional)))

    def test_all_components_in_row_major_array(self):
        matrix = np.arange(1., 10.).reshape(3, 3)
        components = {a + b: matrix[i, j]
                      for i, a in enumerate("xyz") for j, b in enumerate("xyz")}
        np.testing.assert_array_equal(np.asarray(plask.tensor(**components)), matrix)

    def test_missing_and_excess_components(self):
        with self.assertRaises(TypeError):
            plask.tensor(xx=1, xy=2, xz=3)
        with self.assertRaises(TypeError):
            plask.tensor(xx=1, xy=2, xz=3, yx=4, yy=5, yz=6, zx=7, zy=8, zz=9, ll=10)
