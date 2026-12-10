import numpy as np


def _validate_predictions(predictions):
    values = np.asarray(predictions, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("predictions must have shape (models, samples)")
    if not np.isfinite(values).all():
        raise ValueError("predictions must contain only finite values")
    return values


def average_predictions(predictions, weights=None):
    values = _validate_predictions(predictions)
    if weights is None:
        return np.mean(values, axis=0)

    weights = np.asarray(weights, dtype=float)
    if weights.shape != (values.shape[0],):
        raise ValueError("weights must contain one value per model")
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, and have a positive sum")
    return np.average(values, axis=0, weights=weights)


def circular_ensemble_angles(predictions, weights=None):
    values = _validate_predictions(predictions)
    if weights is None:
        weights = np.ones(values.shape[0], dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (values.shape[0],):
            raise ValueError("weights must contain one value per model")
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("weights must be finite, non-negative, and have a positive sum")

    radians = np.deg2rad(values)
    sin_mean = np.average(np.sin(radians), axis=0, weights=weights)
    cos_mean = np.average(np.cos(radians), axis=0, weights=weights)
    return np.mod(np.rad2deg(np.arctan2(sin_mean, cos_mean)), 360.0)


def majority_vote(predictions):
    values = np.asarray(predictions)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("predictions must have shape (models, samples)")
    result = []
    for column in values.T:
        labels, counts = np.unique(column, return_counts=True)
        result.append(labels[np.argmax(counts)])
    return np.asarray(result)
