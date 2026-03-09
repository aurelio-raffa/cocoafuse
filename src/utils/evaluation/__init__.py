import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.models import CombinerModel
from src.utils.evaluation.coverage import coverage
from src.utils.evaluation.mse import emse, mmse


def model_evaluation(
        model: CombinerModel = None,
        targets: np.ndarray = None,
        posterior_predictions: np.ndarray = None,
        confidence_lb: float = 0.05,
        confidence_ub: float = 1.0,
        confidence_step: int = 0.05,
):
    emse_mean, emse_std = emse(targets, posterior_predictions)
    mmse_mean, mmse_std = mmse(targets, posterior_predictions)

    if model is not None:
        quantities = ['lppd', 'waic', 'loo', 'emse', 'mmse', 'r2']
        results = [
            [model.lppd, model.lppd_se],
            [model.waic, model.waic_se],
            [model.loo, model.loo_se],
            [emse_mean, emse_std],
            [mmse_mean, mmse_std],
            [r2_score(targets, posterior_predictions.mean(axis=1)), np.nan]
        ]
    else:
        quantities = ['emse', 'mmse', 'r2']
        results = [
            [emse_mean, emse_std],
            [mmse_mean, mmse_std],
            [r2_score(targets, posterior_predictions.mean(axis=1)), np.nan]
        ]

    # coverage and interval length for different confidence levels
    confidences, coverages = coverage(
        targets,
        posterior_predictions,
        confidence_lb=confidence_lb,
        confidence_ub=confidence_ub,
        confidence_step=confidence_step
    )
    results.extend(coverages)
    for confidence in confidences:
        quantities.extend([f'ci_length@{confidence:.3f}', f'coverage@{confidence:.3f}'])

    results = pd.DataFrame(results, index=quantities, columns=['estimate', 'std'])

    return results