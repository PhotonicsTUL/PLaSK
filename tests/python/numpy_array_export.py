import sys
import unittest

import numpy as np
import plask


class NumPyArrayExport(unittest.TestCase):

    def test_copy_releases_temporary_view(self):
        source = plask.tensor(2., 3.)
        dtype = np.dtype(np.float64)
        references = sys.getrefcount(dtype)
        result = source.__array__(copy=True)
        self.assertIsNone(result.base)
        np.testing.assert_array_equal(result, [2., 3.])
        del result
        self.assertEqual(sys.getrefcount(dtype), references)

    def test_cast_transfers_dtype_reference_once(self):
        source = plask.tensor(2., 3.)
        dtype = np.dtype("f4", metadata={"purpose": "tensor test"})
        references = sys.getrefcount(dtype)
        result = source.__array__(dtype=dtype)
        self.assertEqual(result.dtype, dtype)
        np.testing.assert_array_equal(result, [2., 3.])
        del result
        self.assertEqual(sys.getrefcount(dtype), references)
