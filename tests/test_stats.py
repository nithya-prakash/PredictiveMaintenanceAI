import numpy as np

from evaluation.stats import ci, nasa, rmse, wilson


def test_wilson_interval_matches_known_values():
    lo, hi = wilson(91, 100)
    assert round(lo, 3) == 0.838 and round(hi, 3) == 0.952
    lo, hi = wilson(0, 10)
    assert abs(lo) < 1e-12 and 0.27 < hi < 0.28


def test_error_metrics():
    err = np.array([-13.0, 10.0, 0.0])
    assert rmse(err) == np.sqrt((169 + 100) / 3)
    assert np.isclose(nasa(err), (np.e - 1) + (np.e - 1))


def test_ci_is_the_central_95_percent():
    lo, hi = ci(np.arange(1001))
    assert (lo, hi) == (25.0, 975.0)
