import unittest

import numpy as np
import plask
import plasktest


class TensorListArray(unittest.TestCase):

    def test_tensor_lists_export(self):
        first = np.arange(1., 10.).reshape(3, 3)
        cases = [
            (plasktest.tensor2_list, [plask.tensor(2., 3.), plask.tensor(5., 7.)],
             [[2., 3.], [5., 7.]], (0, 2)),
            (plasktest.tensor3_list, [plask.tensor(first), plask.tensor(-first)],
             [first, -first], (0, 3, 3)),
        ]
        for make_list, values, expected, empty_shape in cases:
            with self.subTest(empty_shape=empty_shape):
                np.testing.assert_array_equal(np.asarray(make_list(values)), expected)
                self.assertEqual(np.asarray(make_list([])).shape, empty_shape)
