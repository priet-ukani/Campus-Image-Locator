import numpy as np


def circular_absolute_error(predicted, target):
    predicted = np.asarray(predicted, dtype=float)
    target = np.asarray(target, dtype=float)
    return np.abs((predicted - target + 180.0) % 360.0 - 180.0)


def circular_mae(predicted, target) -> float:
    errors = circular_absolute_error(predicted, target)
    if errors.size == 0:
        raise ValueError("predicted and target must not be empty")
    return float(np.mean(errors))


def mean_squared_error(predicted, target) -> float:
    predicted = np.asarray(predicted, dtype=float)
    target = np.asarray(target, dtype=float)
    if predicted.shape != target.shape:
        raise ValueError("predicted and target must have identical shapes")
    if predicted.size == 0:
        raise ValueError("predicted and target must not be empty")
    return float(np.mean(np.square(predicted - target)))


def region_accuracy(predicted, target) -> float:
    predicted = np.asarray(predicted)
    target = np.asarray(target)
    if predicted.shape != target.shape:
        raise ValueError("predicted and target must have identical shapes")
    if predicted.size == 0:
        raise ValueError("predicted and target must not be empty")
    return float(np.mean(predicted == target))
