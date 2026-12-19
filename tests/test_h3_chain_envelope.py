import math
import unittest

from tools.h3_author_compare.chain_envelope import reachable


class EnvelopeTests(unittest.TestCase):
    def test_interior_minimizer_and_unreachable_pareto_point(self):
        self.assertEqual(reachable([0, 1, 3, 5], [5, 2, 1.9, 0]), {0, 1, 3})

    def test_endpoint_ties_and_duplicate_lines(self):
        self.assertEqual(reachable([0, 0, 0, 3, 4], [2, 1, 1, 0, 0]), set(range(5)))
        self.assertEqual(reachable([1, 2], [3, 4]), {0})
        self.assertEqual(reachable([9], [-2]), {0})

    def test_single_intersection_and_one_ulp_above_it(self):
        # The third option can tie only at t=1/3. The fourth never wins.
        first = [0, 2, 1, math.nextafter(1, 2)]
        self.assertEqual(reachable(first, [4, 0, 2, 2]), {0, 1, 2})

    def test_invalid_scores(self):
        for x, y in [([], []), ([0], [1, 2]), ([math.nan], [0]), ([0], [math.inf]),
                     ([-math.inf], [1]), ([1], ["0"])]:
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                reachable(x, y)
