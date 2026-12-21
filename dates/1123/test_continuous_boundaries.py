"""Regression for decimal observations exactly on width-based cutoffs."""

import unittest

import numpy as np
import pandas as pd

from analyze_continuous_values import INDICATORS, geometry, masks_for_indicator


class DecimalBoundaryTests(unittest.TestCase):
    def test_hba1c_exact_cutoffs_keep_closed_interval_groups(self):
        frame = pd.DataFrame({
            f"{prefix}_{name}": values
            for name in INDICATORS
            for prefix, values in (
                ("itemresult", [.04, .06, .061, .062, .064, .039, .059]),
                ("normallowvalue", [.04] * 7),
                ("normalhighvalue", [.06] * 7),
            )
        })
        data = geometry(frame)
        np.testing.assert_array_equal(data["direction"][:, 0], [0, 0, 2, 2, 2, 1, 0])
        masks = masks_for_indicator(data["direction"][:, 0], data["deviation"][:, 0], data["valid"][:, 0])
        np.testing.assert_array_equal(masks["near_0_to_005"], [False, False, True, False, False, True, False])
        np.testing.assert_array_equal(masks["over_01"], [False, False, False, False, True, False, False])
        self.assertFalse(masks["over_02"].any())


if __name__ == "__main__":
    unittest.main()
