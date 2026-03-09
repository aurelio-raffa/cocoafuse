import multiprocessing
import os

import numpy as np
from scipy.ndimage import gaussian_filter


def generate_heatmap(
        generated_quantity: np.ndarray,
        n_trajectories: int = None,
        mode: str = 'marginal',
        target_min: float = 0.0,
        target_max: float = 1.0,
        bins: int = 1000,
        binning_processes: int = os.cpu_count(),
        range_margin: float = 0.1,
        gaussian_smoothing: bool = True,
        blur_sigma: float = 1.0
):
    # extracting data
    display_draws = generated_quantity.shape[1]

    # binning and heatmaps construction
    targets_range = target_max - target_min
    bin_lb = target_min - range_margin * targets_range
    bin_ub = target_max + range_margin * targets_range
    sample_bins = np.linspace(bin_lb, bin_ub, bins)

    if mode == 'marginal':
        pass
    elif mode == 'trajectories':
        # generated_quantity.shape = (query_samples * n_trajectories, display_draws)
        query_samples = int(generated_quantity.shape[0] // n_trajectories)
        generated_quantity = generated_quantity.reshape(n_trajectories, query_samples, display_draws)
        generated_quantity = np.swapaxes(generated_quantity, 0, 1)  # (query_samples, display_draws, n_trajectories)
        generated_quantity = generated_quantity.reshape(query_samples, -1)
    else:
        raise ValueError('Plots are not implemented for grid evaluation, use visualize!')

    with multiprocessing.Pool(binning_processes) as pool:
        densities = pool.starmap(
            np.histogram,
            [
                (row, sample_bins)
                for row in generated_quantity
            ]
        )

    densities = np.array([np.flip(r[0]) for r in densities]).T / display_draws
    if gaussian_smoothing:
        densities = gaussian_filter(densities, sigma=blur_sigma)

    return densities, sample_bins
