"""Quick CPU reference checks; does not require Metal or MLX."""
import unittest

import numpy as np

from primitive_direct import autocorrelation_direct, search_primitives
from primitive_fft import autocorrelation_fft
from primitive_gpu import search_primitives as search_with_correlation


class SmallSearchTests(unittest.TestCase):
    def test_fft_matches_direct(self):
        rng = np.random.default_rng(42)
        for size in (7, 15, 31, 63, 127):
            s = rng.choice([-1, 1], size=size)
            np.testing.assert_array_equal(
                autocorrelation_direct(s), autocorrelation_fft(s, np)
            )

    def test_full_small_searches(self):
        for degree, expected in ((3, 2), (4, 2), (5, 6), (6, 6)):
            reference = search_primitives(degree)
            actual = search_with_correlation(
                degree, lambda s: autocorrelation_fft(s, np)
            )
            self.assertEqual(reference, actual)
            self.assertEqual(len(actual), expected)


if __name__ == "__main__":
    unittest.main()
