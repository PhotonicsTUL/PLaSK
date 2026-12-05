import unittest

import plask


class VectorFloorDivision(unittest.TestCase):

    def test_matches_python_float(self):
        for values in ((-3., 3.), (-3., 3., 1e12)):
            for divisor in (2., -2., 0.1):
                with self.subTest(values=values, divisor=divisor):
                    self.assertEqual(tuple(plask.vec(*values) // divisor),
                                     tuple(value // divisor for value in values))

    def test_zero_divisor(self):
        with self.assertRaises(ZeroDivisionError):
            plask.vec(1., 2.) // 0.
