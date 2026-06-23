from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(error ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred) + epsilon
    return float(200.0 * np.mean(np.abs(y_true - y_pred) / denominator))


def pcm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    overage_cost: float,
    underage_cost: float,
) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    over = np.maximum(y_pred - y_true, 0.0)
    under = np.maximum(y_true - y_pred, 0.0)
    return float(np.mean(overage_cost * over + underage_cost * under))


def picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def crossing_rate(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(lower) > np.asarray(upper)))


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    width = upper - lower
    below = (2.0 / alpha) * (lower - y_true) * (y_true < lower)
    above = (2.0 / alpha) * (y_true - upper) * (y_true > upper)
    return float(np.mean(width + below + above))
