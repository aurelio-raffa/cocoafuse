import os
import re
import warnings
from typing import Union

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from fire import Fire

from __init__ import root_path
from src.utils.io import get_readable_name
from src.utils.plotting.plot_predictions import plot_predictions
from src.utils.plotting.palettes import ibm_design_library, tol, ibm_colors, tol_colors


# TODO: add 3d plot where applicable
# TODO: remove code duplication
# TODO: parameters trajectory plots
# TODO: mlflow
# TODO: marginalize and compute KL divergence (binning) on y distribution
def plot(
        data_path: str,
        inference_path: str,
        output_path: str,
        model_type: str,
        posterior_samples_path: str,
        test_path: str = None,
        display_coordinate: Union[str, None] = 'x',
        display_coordinate_index: Union[int, None] = 0,
        sort_coordinate: bool = True,
        max_display_traces: Union[int, None] = None,
        mode: str = 'marginal',
        individual_trajectories: bool = False,
        max_plots: Union[int, None] = 10,
        target: str = 'y',
        x_name: str = None,
        y_name: str = None,
        range_margin: float = 0.1,
        true_data_lineplot: bool = False,
        id_label: Union[str, None] = None,
        time_coordinate: Union[str, None] = None,
        feature_prefix: str = 'x',
        target_prefix: str = 'y',
        figsize_x: float = 12,
        figsize_y: float = 7.5,
        traceplot_bins: int = 25,
        heatmap_bins: int = 1000,
        reinterp_bins: int = 1000,
        reinterp_densities: bool = True,
        binning_processes: int = os.cpu_count(),
        gaussian_smoothing: bool = True,
        blur_sigma: float = 1.0,
        lines_alpha: float = 0.65,
        confidence_level: float = 0.9,
        show_plots: bool = False,
        show_train: bool = True,
        show_test: bool = True,
        traceplots: bool = True,
        traceplot_legends: bool = True,
        dpi: float = 200,
        seed: int = 42
):
    # setup
    assert model_type in ["MoE", "CoCoAFusE"], f'Unknown model type: {model_type}!'
    assert mode in ['marginal', 'trajectories', 'grid'], f'Unknown mode: {mode}!'
    multitrajectory = (mode == 'trajectories')
    np.random.seed(seed)

    # data
    data = pd.read_csv(os.path.join(root_path, data_path))
    test_data = pd.read_csv(os.path.join(root_path, test_path))

    # query points and targets
    query_points_data = pd.read_parquet(os.path.join(root_path, inference_path, 'query_points.parquet'))
    query_points = query_points_data.filter(regex=rf'^{feature_prefix}').to_numpy()

    n_trajectories = None
    if multitrajectory:
        assert id_label is not None, 'If using multiple trajectories, the id_label must be provided!'
        assert id_label in query_points_data.columns, 'If using multiple trajectories, the id column must be present!'
        n_trajectories = query_points_data[id_label].nunique()

        x_coordinate_order = np.arange(query_points.shape[0] // n_trajectories)
        if display_coordinate is not None:
            query_points = np.linspace(
                data[display_coordinate].min(),
                data[display_coordinate].max(),
                query_points.shape[0] // n_trajectories
            ).reshape(-1, 1)
        else:
            # assumes the time coordinate is to be plotted
            query_points = query_points_data[time_coordinate].unique().reshape(-1, 1)
        display_coordinate_index = 0
    else:
        if display_coordinate_index is not None:
            if sort_coordinate:
                x_coordinate_order = np.argsort(query_points[:, display_coordinate_index].ravel())
            else:
                x_coordinate_order = np.arange(query_points.shape[0])
        else:
            x_coordinate_order = np.arange(query_points.shape[0])
            query_points = np.linspace(0, test_data.shape[0] - 1, query_points.shape[0]).reshape(-1, 1)
            display_coordinate_index = 0

    # samples from the posterior
    posterior_samples = pd.read_csv(os.path.join(root_path, posterior_samples_path))
    thetas_posterior_samples = posterior_samples.filter(regex='thetas')
    sigmas_posterior_samples = posterior_samples.filter(regex='sigmas')
    alpha_coef_posterior_samples = posterior_samples.filter(regex='alphas_coef')

    if model_type == 'CoCoAFusE':
        ab_coef_posterior_samples = posterior_samples.filter(regex='^betas_coef')
        q = ab_coef_posterior_samples.shape[1]
    else:
        ab_coef_posterior_samples = None
        q = None

    # TODO: generalize (when P > 1)
    m = sigmas_posterior_samples.shape[1]
    assert m <= len(ibm_colors), f'Cannot display {m} traceplots with {len(ibm_colors)} colors!'
    expert_colors = [ibm_design_library[color_name] for color_name in ibm_colors[:m]]
    if q is not None:
        if q > len(tol_colors):
            # with feature embedding, the number of beta parameters traceplots easily exceeds the available color
            beta_colors = [tol[tol_colors[i % len(tol_colors)]] for i in range(q)]
        else:
            beta_colors = [tol[color_name] for color_name in tol_colors[:q]]
    else:
        beta_colors = None

    # 1 - traceplots and histograms
    # TODO: linestyles
    parameters_to_plot = [
        ('thetas', thetas_posterior_samples, expert_colors),
        ('sigmas', sigmas_posterior_samples, expert_colors),
        ('alpha coefs', alpha_coef_posterior_samples, expert_colors),
    ]
    if model_type == 'CoCoAFusE':
        parameters_to_plot.append(('beta coefs', ab_coef_posterior_samples, beta_colors))

    def expert_color_mapper(s: str):
        match = re.search(r'[a-z]+\[(\d+)[,|\d+\]]', s)
        return int(match.group(1))

    # TODO: move to appropriate routine
    # TODO: clean up code
    # TODO: fix exchangeability problem in MOE
    if traceplots:
        fig, axs = plt.subplots(
            len(parameters_to_plot), 2,
            figsize=(figsize_x, figsize_x),
            gridspec_kw={'width_ratios': [len(parameters_to_plot) - 1, 1]}
        )

        for (ax1, ax2), (samp_name, samp, palette_colors) in zip(axs, parameters_to_plot):
            if max_display_traces is not None and samp.shape[1] > max_display_traces * m:
                warnings.warn(
                    f'Printing only the first {max_display_traces * m} traces for parameter set "{samp_name}"...'
                )
                samp = samp.iloc[:, :max_display_traces * m]

            palette = {col: palette_colors[expert_color_mapper(col) - 1] for col in samp.columns}
            lineplot = sns.lineplot(
                samp, palette=palette, ax=ax1, legend=traceplot_legends
            )
            if traceplot_legends:
                sns.move_legend(lineplot, 'upper right')
            ax1.margins(x=0.0)
            ax1.set_ylabel(samp_name)
            histplot = sns.histplot(
                samp, palette=palette, bins=traceplot_bins, stat='density', ax=ax2, legend=traceplot_legends
            )
            if traceplot_legends:
                sns.move_legend(
                    histplot,
                    'upper left',
                    bbox_to_anchor=(1.05, 1)
                )
            ax2.set_ylabel('')
        fig.savefig(
            os.path.join(
                root_path,
                output_path,
                f'traceplots.pdf'
            ),
            format="pdf",
            bbox_inches="tight"
        )

        if show_plots:
            plt.show()

        plt.close(fig)

    # posterior predictive samples
    with open(os.path.join(root_path, inference_path, 'posterior_predictions.npy'), 'rb') as handle:
        posterior_predictions = np.load(handle)

    with open(os.path.join(root_path, inference_path, 'posterior_alphas.npy'), 'rb') as handle:
        posterior_alphas = np.load(handle)

    if model_type == 'CoCoAFusE':
        with open(os.path.join(root_path, inference_path, 'posterior_betas.npy'), 'rb') as handle:
            posterior_betas = np.load(handle)
    else:
        posterior_betas = None

    # plotting the model predictions
    # TODO: subsample options
    if mode == 'trajectories' and individual_trajectories:
        # generated_quantity.shape = (query_samples * n_trajectories, display_draws)
        query_samples = posterior_predictions.shape[0] // n_trajectories
        display_draws = posterior_predictions.shape[1]
        posterior_predictions = posterior_predictions.reshape(n_trajectories, query_samples, display_draws)

        # posterior_alphas.shape = (query_samples * n_trajectories, display_draws, M)
        posterior_alphas = posterior_alphas.reshape(n_trajectories, query_samples, display_draws, -1)

        if model_type == 'CoCoAFusE':
            posterior_betas = posterior_betas.reshape(n_trajectories, query_samples, display_draws)

        if max_plots is not None and max_plots < query_points_data[id_label].nunique():
            tids_to_plot = np.random.choice(query_points_data[id_label].unique(), max_plots, replace=False)
        else:
            tids_to_plot = query_points_data[id_label].unique()

        for i, tid in enumerate(tids_to_plot):
            test_data_slice = test_data.loc[test_data[id_label] == tid, :]

            fig = plot_predictions(
                data=data,
                test_data=test_data_slice,
                query_points=query_points,
                x_coordinate_order=x_coordinate_order,
                posterior_predictions=posterior_predictions[i, :],
                posterior_alphas=posterior_alphas[i, :, :],
                posterior_betas=posterior_betas[i, :] if model_type == 'CoCoAFusE' else None,
                expert_colors=expert_colors,
                beta_colors=beta_colors,
                model_type=model_type,
                multitrajectory=multitrajectory,
                n_trajectories=1,
                display_coordinate=display_coordinate,
                display_coordinate_index=display_coordinate_index,
                mode=mode,
                target=target,
                x_name=x_name,
                y_name=y_name,
                range_margin=range_margin,
                true_data_lineplot=true_data_lineplot,
                id_label=id_label,
                feature_prefix=feature_prefix,
                target_prefix=target_prefix,
                figsize_x=figsize_x,
                figsize_y=figsize_y,
                heatmap_bins=heatmap_bins,
                binning_processes=binning_processes,
                gaussian_smoothing=gaussian_smoothing,
                blur_sigma=blur_sigma,
                lines_alpha=lines_alpha,
                confidence_level=confidence_level,
                show_train=False,
                show_test=show_test,
                dpi=dpi,
                targets_bounds=(test_data[target].min(), test_data[target].max())
            )

            target_name = get_readable_name(target, target_prefix)
            feature_name = get_readable_name(display_coordinate, feature_prefix)
            fig.savefig(
                os.path.join(
                    root_path,
                    output_path,
                    f'{target_name}_vs_{feature_name}_{id_label}_{int(tid)}.pdf'
                ),
                format="pdf",
                bbox_inches="tight"
            )

            if show_plots:
                plt.show()

            plt.close(fig)

    else:
        fig = plot_predictions(
            data=data,
            test_data=test_data,
            query_points=query_points,
            x_coordinate_order=x_coordinate_order,
            posterior_predictions=posterior_predictions,
            posterior_alphas=posterior_alphas,
            posterior_betas=posterior_betas,
            expert_colors=expert_colors,
            beta_colors=beta_colors,
            model_type=model_type,
            multitrajectory=multitrajectory,
            n_trajectories=n_trajectories,
            display_coordinate=display_coordinate,
            display_coordinate_index=display_coordinate_index,
            mode=mode,
            target=target,
            x_name=x_name,
            y_name=y_name,
            range_margin=range_margin,
            true_data_lineplot=true_data_lineplot,
            id_label=id_label,
            feature_prefix=feature_prefix,
            target_prefix=target_prefix,
            figsize_x=figsize_x,
            figsize_y=figsize_y,
            heatmap_bins=heatmap_bins,
            reinterp_bins=reinterp_bins,
            reinterp_densities=reinterp_densities,
            binning_processes=binning_processes,
            gaussian_smoothing=gaussian_smoothing,
            blur_sigma=blur_sigma,
            lines_alpha=lines_alpha,
            confidence_level=confidence_level,
            show_train=show_train,
            show_test=show_test,
            dpi=dpi
        )

        target_name = get_readable_name(target, target_prefix)
        feature_name = get_readable_name(display_coordinate, feature_prefix)
        fig.savefig(
            os.path.join(
                root_path,
                output_path,
                f'{target_name}_vs_{feature_name}.pdf'
            ),
            format="pdf",
            bbox_inches="tight"
        )

        if show_plots:
            plt.show()

        plt.close(fig)


if __name__ == "__main__":
    Fire(plot)
