import numpy as np
import pytest

from campus_locator.metrics import circular_absolute_error, circular_mae, mean_squared_error, region_accuracy


def test_circular_error_wraps_at_zero():
    assert circular_absolute_error([359, 1], [1, 359]).tolist() == [2.0, 2.0]
    assert circular_mae([359, 1], [1, 359]) == 2.0


def test_regression_and_classification_metrics():
    assert mean_squared_error([1, 3], [2, 1]) == 2.5
    assert region_accuracy([1, 2, 3], [1, 4, 3]) == pytest.approx(2 / 3)


def test_metrics_reject_shape_mismatch_and_empty_input():
    with pytest.raises(ValueError):
        mean_squared_error([1], [1, 2])
    with pytest.raises(ValueError):
        circular_mae([], [])
