import numpy as np


def coverage(
        targets: np.ndarray,
        posterior_predictions: np.ndarray,
        confidence_lb: float = 0.05,
        confidence_ub: float = 1.0,
        confidence_step: int = 0.05,
):
    confidences = np.arange(start=confidence_lb, stop=confidence_ub, step=confidence_step)
    ci_length_means = np.zeros_like(confidences)
    ci_length_stds = np.zeros_like(confidences)
    coverage_means = np.zeros_like(confidences)
    coverage_stds = np.zeros_like(confidences)

    results = []
    for i, confidence in enumerate(confidences):
        q_lb = 0.5 - confidence / 2
        q_ub = 0.5 + confidence / 2

        quantile_lb = np.quantile(posterior_predictions, q_lb, axis=1)
        quantile_ub = np.quantile(posterior_predictions, q_ub, axis=1)

        ci_length = quantile_ub - quantile_lb
        ci_length_means[i] = ci_length_mean = np.mean(ci_length)
        ci_length_stds[i] = ci_length_std = np.std(ci_length) / np.sqrt(ci_length.shape[0])

        coverage = np.logical_and(
            np.greater_equal(targets.ravel(), quantile_lb),
            np.greater_equal(quantile_ub, targets.ravel()),
        )
        coverage_means[i] = coverage_mean = np.mean(coverage)
        coverage_stds[i] = coverage_std = np.std(coverage) / np.sqrt(coverage.shape[0])
        results.extend(
            [
                [ci_length_mean, ci_length_std],
                [coverage_mean, coverage_std]
            ]
        )

    return confidences, results