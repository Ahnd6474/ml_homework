from __future__ import annotations

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]) -> dict[str, float]:
    errors = y_pred - y_true
    mae = np.abs(errors).mean(axis=0)
    rmse = np.sqrt((errors**2).mean(axis=0))

    metrics: dict[str, float] = {
        "mean_mae": float(mae.mean()),
        "mean_rmse": float(rmse.mean()),
    }
    for index, name in enumerate(target_names):
        metrics[f"{name}_mae"] = float(mae[index])
        metrics[f"{name}_rmse"] = float(rmse[index])
    return metrics
