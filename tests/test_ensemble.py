import numpy as np
import pytest

from campus_locator.ensemble import average_predictions, circular_ensemble_angles, majority_vote


def test_weighted_average():
    result = average_predictions([[1, 3], [3, 5]], weights=[3, 1])
    assert np.allclose(result, [1.5, 3.5])


def test_circular_ensemble_handles_zero_boundary():
    result = circular_ensemble_angles([[359], [1]])
    assert min(result[0], 360 - result[0]) < 1e-6


def test_majority_vote():
    assert majority_vote([[1, 2, 3], [1, 4, 3], [2, 2, 3]]).tolist() == [1, 2, 3]


def test_invalid_weights_are_rejected():
    with pytest.raises(ValueError):
        average_predictions([[1], [2]], weights=[0, 0])
