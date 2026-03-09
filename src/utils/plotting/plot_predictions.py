import os
import sys
import tempfile
from typing import Union, List, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from matplotlib import pyplot as plt, colors, patches
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from src.utils.io import get_readable_name
from src.utils.plotting.generate_heatmaps import generate_heatmap
from src.utils.plotting.palettes import tol, aqua_cmap, sand_cmap, ibm_design_library, tol_colors, ibm_palettes


def plot_predictions(
        data: pd.DataFrame,
        test_data: pd.DataFrame,
        query_points: np.ndarray,
        x_coordinate_order: np.ndarray,
        posterior_predictions: np.ndarray,
        posterior_alphas: np.ndarray,
        posterior_betas: Union[np.ndarray, None],
        expert_colors: List[str],
        beta_colors: List[str],
        model_type: str,
        multitrajectory: bool = False,
        n_trajectories: int = 1,
        display_coordinate: Union[str, None] = 'x',
        display_coordinate_index: Union[int, None] = 0,
        mode: str = 'marginal',
        target: str = 'y',
        x_name: str = None,
        y_name: str = None,
        range_margin: float = 0.1,
        true_data_lineplot: bool = False,
        id_label: Union[str, None] = None,
        feature_prefix: str = 'x',
        target_prefix: str = 'y',
        figsize_x: float = 12,
        figsize_y: float = 7.5,
        heatmap_bins: int = 1000,
        reinterp_bins: int = 1000,
        reinterp_densities: bool = True,
        binning_processes: int = os.cpu_count(),
        gaussian_smoothing: bool = True,
        blur_sigma: float = 1.0,
        lines_alpha: float = 0.65,
        confidence_level: float = 0.9,
        show_train: bool = True,
        show_test: bool = True,
        markersize: float = 3.5,
        dpi: float = 200,
        targets_bounds: Tuple[float, float] = None,
        seed: int = 42
):
    np.random.seed(seed)

    # unpacking data
    y = data[target].to_numpy()
    if display_coordinate is not None:
        x = data[display_coordinate].to_numpy().reshape(-1, 1)
    else:
        x = np.arange(len(y)).reshape(-1, 1)
    test_targets = test_data[target].to_numpy().ravel()
    if display_coordinate is not None:
        test_x = test_data[display_coordinate].to_numpy().reshape(-1, 1)
    else:
        test_x = np.arange(len(test_targets)).reshape(-1, 1)
    if targets_bounds is None:
        targets_bounds = (test_targets.min(), test_targets.max())

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(figsize_x, figsize_y),
        sharex=True
    )
    # access legend objects automatically created from data
    ax1_additional_entries = []
    ax2_additional_entries = []
    if show_train:
        if multitrajectory:
            sns.lineplot(
                data,
                x=display_coordinate,
                y=target,
                style=id_label,
                ax=ax1,
                legend=False,
                color=tol[tol_colors[-1]],
                alpha=lines_alpha,
                zorder=1
            )
            line = Line2D([0], [0], label='Train', color=tol[tol_colors[-1]])
            ax1_additional_entries.append(line)
        else:
            ax1.plot(
                x, y, ':' if true_data_lineplot else 'x',
                fillstyle='full',
                color='k',
                label='Train',
                markersize=markersize,
                zorder=2
            )
    if show_test:
        if multitrajectory:
            sns.lineplot(
                test_data,
                x=display_coordinate,
                y=target,
                style=id_label,
                ax=ax1,
                legend=False,
                color=tol[tol_colors[-2]],
                alpha=lines_alpha,
                zorder=1
            )
            line = Line2D([0], [0], label='Test', color=tol[tol_colors[-2]])
            ax1_additional_entries.append(line)
        else:
            ax1.plot(
                test_x,
                test_targets,
                '-' if true_data_lineplot else 'o',
                fillstyle='full',
                color='k',
                label='Test',
                markersize=markersize,
                mfc='none',
                zorder=2
            )

    test_targets_range = targets_bounds[1] - targets_bounds[0]
    ax1_bounding_box = np.array(
        (
            (
                query_points[:, display_coordinate_index].min(),
                query_points[:, display_coordinate_index].max()
            ),
            (
                targets_bounds[0] - range_margin * test_targets_range,
                targets_bounds[1] + range_margin * test_targets_range
            )
        )
    )
    ax2_bounding_box = ax1_bounding_box.copy()
    ax2_bounding_box[1, 0] = 0.0
    ax2_bounding_box[1, 1] = 1.0

    with tempfile.TemporaryDirectory() as temp_dir:
        heatmaps = [
            (
                'posterior_predictions',
                'posterior_predictions',
                targets_bounds[0],
                targets_bounds[1],
                range_margin,
                posterior_predictions,
                aqua_cmap
            ),
            *[
                (
                    f'posterior_gating',
                    f'posterior_alphas_{i}',
                    0.0,
                    1.0,
                    0.0,
                    posterior_alphas[:, :, i],
                    ibm_palettes[i])
                for i in range(posterior_alphas.shape[2])
            ],
        ]
        if posterior_betas is not None:
            heatmaps.append(
                (
                    'posterior_gating',
                    f'posterior_betas',
                    0.0,
                    1.0,
                    0.0,
                    posterior_betas,
                    sand_cmap
                )
            )

        temp_fig = None
        for i, (qty_type, qty_name, target_min, target_max, rm, generated_quantity, colormap) in enumerate(heatmaps):
            print(f'binning {qty_name} samples...', file=sys.stderr)

            display_draws = generated_quantity.shape[1]
            densities, _ = generate_heatmap(
                generated_quantity=generated_quantity,
                n_trajectories=n_trajectories,
                mode=mode,
                target_min=target_min,
                target_max=target_max,
                range_margin=rm,
                bins=heatmap_bins,
                binning_processes=binning_processes,
                gaussian_smoothing=gaussian_smoothing,
                blur_sigma=blur_sigma,
            )
            max_density = densities.max()

            # reinterpolating on the variable axis
            if reinterp_densities:
                reinterp_density = np.zeros((densities.shape[0], reinterp_bins))
                for j in range(densities.shape[0]):
                    reinterp_density[j, :] = np.interp(
                        np.linspace(
                            query_points[:, display_coordinate_index].min(),
                            query_points[:, display_coordinate_index].max(),
                            reinterp_bins
                        ),
                        query_points[:, display_coordinate_index],
                        densities[j, :]
                    )
                densities = reinterp_density

            if i == 0 or i == 1:
                temp_fig = plt.figure(figsize=(figsize_x, figsize_y))

            plt.imshow(densities, norm=colors.LogNorm(vmin=1 / display_draws, vmax=max_density), cmap=colormap)
            plt.axis('off')

            if i == 0 or i == len(heatmaps) - 1:
                temp_fig.savefig(
                    os.path.join(temp_dir, f'{qty_type}.png'),
                    bbox_inches='tight',
                    pad_inches=0,
                    transparent=True,
                    dpi=dpi
                )
                plt.close(temp_fig)

        # we insert the density visualizations
        image1 = Image.open(os.path.join(temp_dir, f'posterior_predictions.png'))
        # Display the image - extent: floats = (left, right, bottom, top)
        ax1.imshow(image1, extent=ax1_bounding_box.ravel(), aspect='auto')

        # plotting the posterior alphas (and betas if the model is CoCoAFusE)
        # posterior_alphas.shape = (n_query_points, n_posterior_samples, m)
        image2 = Image.open(os.path.join(temp_dir, f'posterior_gating.png'))
        ax2.imshow(image2, extent=ax2_bounding_box.ravel(), aspect='auto')

    M = posterior_alphas.shape[-1]
    if multitrajectory:
        # generated_quantity.shape = (query_samples * n_trajectories, display_draws)
        query_samples = posterior_predictions.shape[0] // n_trajectories
        display_draws = posterior_predictions.shape[1]
        posterior_predictions = posterior_predictions.reshape(n_trajectories, query_samples, display_draws)
        posterior_predictions = np.swapaxes(posterior_predictions, 0, 1)
        # (query_samples, display_draws, n_trajectories)
        posterior_predictions = posterior_predictions.reshape(query_samples, -1)

        # posterior_alphas.shape = (query_samples * n_trajectories, display_draws, M)
        posterior_alphas = posterior_alphas.reshape(n_trajectories, query_samples, display_draws, -1)
        posterior_alphas = np.swapaxes(posterior_alphas, 0, 1)
        posterior_alphas = posterior_alphas.reshape(query_samples, -1, M)

        if model_type == 'CoCoAFusE':
            posterior_betas = posterior_betas.reshape(n_trajectories, query_samples, display_draws)
            posterior_betas = np.swapaxes(posterior_betas, 0, 1)
            posterior_betas = posterior_betas.reshape(query_samples, -1)

    # plotting confidence bands
    confidence_lb = np.array(
        gaussian_filter(
            np.quantile(posterior_predictions, 1 / 2 - confidence_level / 2, axis=1),
            sigma=blur_sigma
        )
    )
    confidence_ub = np.array(
        gaussian_filter(
            np.quantile(posterior_predictions, 1 / 2 + confidence_level / 2, axis=1),
            sigma=blur_sigma
        )
    )
    ax1.plot(
        query_points[x_coordinate_order, display_coordinate_index].ravel(),
        confidence_lb[x_coordinate_order],
        color=ibm_design_library['aqua'],
        # label=f'{100 * confidence_level:.0f}% credible interval (posterior)',
        linestyle='--',
        zorder=1.5
    )
    ax1.plot(
        query_points[x_coordinate_order, display_coordinate_index].ravel(),
        confidence_ub[x_coordinate_order],
        color=ibm_design_library['aqua'],
        linestyle='--',
        zorder=1.5
    )

    mean_line = Line2D(
        [0], [0],
        label='[Mean]',
        color='k'
    )
    bounds_line = Line2D(
        [0], [0],
        label=f'[{100 * confidence_level:.0f}\% CI]',
        color='k',
        linestyle='--'
    )
    posterior = patches.Patch(color=ibm_design_library['aqua'], label='Post. Pr.')
    ax1_additional_entries.extend([posterior, mean_line, bounds_line])

    # mean and median
    pred_mean = np.mean(posterior_predictions, axis=1)
    ax1.plot(
        query_points[x_coordinate_order, display_coordinate_index].ravel(),
        pred_mean[x_coordinate_order],
        color=ibm_design_library['aqua'],
        # label=f'Mean (posterior)',
        zorder=1.5
    )

    for i, color in enumerate(expert_colors):
        confidence_lb = np.array(
            gaussian_filter(
                np.quantile(posterior_alphas[:, :, i], 1 / 2 - confidence_level / 2, axis=1)[x_coordinate_order],
                sigma=blur_sigma
            )
        )
        confidence_ub = np.array(
            gaussian_filter(
                np.quantile(posterior_alphas[:, :, i], 1 / 2 + confidence_level / 2, axis=1)[x_coordinate_order],
                sigma=blur_sigma
            )
        )

        ax2.plot(
            query_points[x_coordinate_order, display_coordinate_index].ravel(),
            confidence_lb,
            color=color,
            linestyle='--',
            # label=f'{100 * confidence_level:.0f}% credible interval (expert {i + 1})'
        )
        ax2.plot(
            query_points[x_coordinate_order, display_coordinate_index].ravel(),
            confidence_ub,
            color=color,
            linestyle='--'
        )

        # mean and median
        ax2.plot(
            query_points[x_coordinate_order, display_coordinate_index].ravel(),
            np.mean(posterior_alphas[:, :, i], axis=1)[x_coordinate_order],
            color=color,
            alpha=lines_alpha,
            # label=f'Mean (expert {i + 1})'
        )

        posterior = patches.Patch(color=color, label=f'Exp. {i + 1}')
        ax2_additional_entries.extend([posterior])

    if model_type == 'CoCoAFusE':
        confidence_lb = np.array(
            gaussian_filter(
                np.quantile(posterior_betas, 1 / 2 - confidence_level / 2, axis=1)[x_coordinate_order],
                sigma=blur_sigma
            )
        )
        confidence_ub = np.array(
            gaussian_filter(
                np.quantile(posterior_betas, 1 / 2 + confidence_level / 2, axis=1)[x_coordinate_order],
                sigma=blur_sigma
            )
        )

        ax2.plot(
            query_points[x_coordinate_order, display_coordinate_index].ravel(),
            confidence_lb,
            color=beta_colors[0],
            linestyle='--',
            # label=f'{100 * confidence_level:.0f}% credible interval (competition probability)'
        )
        ax2.plot(
            query_points[x_coordinate_order, display_coordinate_index].ravel(),
            confidence_ub,
            color=beta_colors[0],
            linestyle='--',
        )

        # mean and median
        ax2.plot(
            query_points[x_coordinate_order, display_coordinate_index].ravel(),
            np.mean(posterior_betas, axis=1)[x_coordinate_order],
            color=beta_colors[0],
            alpha=lines_alpha,
            # label=f'Mean (competition probability)'
        )

        posterior = patches.Patch(color=beta_colors[0], label=f'Comp. Prob.')
        ax2_additional_entries.extend([posterior])

    x_name = get_readable_name(display_coordinate, feature_prefix) if x_name is None else x_name
    y_name = get_readable_name(target, target_prefix) if y_name is None else y_name

    ax1.set_ylabel(y_name)
    ax1.set_xlabel(x_name)
    ax1.set_xlim(ax1_bounding_box[0, 0], ax1_bounding_box[0, 1])
    ax1.set_ylim(ax1_bounding_box[1, 0], ax1_bounding_box[1, 1])
    ax1.margins(x=0.0)
    handles, labels = ax1.get_legend_handles_labels()
    handles.extend(ax1_additional_entries)
    ax1.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.5, 1.1),
        borderaxespad=0,
        ncol=len(handles)
    )
    ax2.set_ylabel('Gating probabilities')
    handles, labels = ax2.get_legend_handles_labels()
    handles.extend(ax2_additional_entries)
    ax2.legend(
        handles=handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.2),
        borderaxespad=0,
        ncol=len(handles)
    )
    ax2.set_xlim(ax1_bounding_box[0, 0], ax1_bounding_box[0, 1])
    ax2.set_ylim(-0.01, 1.01)

    return fig
