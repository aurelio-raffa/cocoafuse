import os
from typing import Union

import pandas as pd
import plotly.graph_objects as go
import numpy as np

from fire import Fire
from matplotlib import pyplot as plt

from src.utils import root_path
from src.utils.plotting.generate_heatmaps import generate_heatmap
from src.utils.plotting.palettes import tol, ibm_design_library, ibm_colors


def explain(
        data_path: str,
        inference_path: str,
        output_path: str,
        model_type: str,
        target: str,
        feature_prefix: str = 'x',
        grid_display_coordinate_x_index: Union[int, None] = 0,
        grid_display_coordinate_y_index: Union[int, None] = 1,
        bins: int = 100,
        level_curves: int = 30,
        binning_processes: int = os.cpu_count(),
        gaussian_smoothing: bool = False,
        blur_sigma: float = 1.0,
        volume_opacity: float = 0.25,
        surface_count: int = 20,
        image_scale: float = 6,
        show_plots: bool = False
):
    assert model_type in ["MoE", "CoCoAFusE"], f'Unknown model type: {model_type}!'

    # data
    data = pd.read_csv(os.path.join(root_path, data_path))

    # query points and targets
    query_points_data = pd.read_parquet(os.path.join(root_path, inference_path, 'query_points.parquet'))
    pd.set_option('display.max_columns', None)
    query_point_list = query_points_data.filter(regex=rf'^{feature_prefix}').columns.tolist()
    x_coord = query_point_list[grid_display_coordinate_x_index]
    y_coord = query_point_list[grid_display_coordinate_y_index]
    query_points = query_points_data.filter(regex=rf'^{feature_prefix}').to_numpy()
    query_grid_x = np.unique(query_points[:, grid_display_coordinate_x_index])
    query_grid_y = np.unique(query_points[:, grid_display_coordinate_y_index])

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

    heatmaps = [
        (
            'posterior_predictions',
            'posterior_predictions',
            data[target].min(),
            data[target].max(),
            0.0,
            posterior_predictions,
            [[0.0, '#FFFFFF'], [1.0, tol['aqua']]]
        ),
        *[
            (
                f'posterior_gating',
                f'posterior_alphas_{i}',
                0.0,
                1.0,
                0.0,
                posterior_alphas[:, :, i],
                [[0.0, '#FFFFFF'], [1.0, ibm_design_library[ibm_colors[i]]]]
            )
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
                [[0.0, '#FFFFFF'], [1.0, tol['sand']]]
            )
        )

    binned_densities = {}
    for i, (qty_type, qty_name, target_min, target_max, rm, generated_quantity, colormap) in enumerate(heatmaps):
        densities, sample_bins = generate_heatmap(
            generated_quantity=generated_quantity,
            target_min=target_min,
            target_max=target_max,
            range_margin=rm,
            bins=bins,
            binning_processes=binning_processes,
            gaussian_smoothing=gaussian_smoothing,
            blur_sigma=blur_sigma,
        )
        densities = densities.T[:, ::-1].reshape(query_grid_x.shape[0], query_grid_y.shape[0], -1).transpose(2, 0, 1)

        binned_densities[qty_name] = (
            generated_quantity,
            densities.copy(),
            sample_bins,
            colormap
        )

    x_base_coords = query_grid_x
    y_base_coords = query_grid_y
    meshed_x = np.tile(query_points[:, grid_display_coordinate_x_index], bins)
    meshed_y = np.tile(query_points[:, grid_display_coordinate_y_index], bins)
    meshed_coords = np.concatenate([meshed_x.reshape(-1, 1), meshed_y.reshape(-1, 1)], axis=1)
    for quantity_name, (pred_sample, density, sample_bins, colormap) in binned_densities.items():
        flatten = quantity_name != 'posterior_predictions'

        log_density = np.log(density + 1e-3)
        meshed_z = np.repeat(sample_bins, query_grid_x.shape[0] * query_grid_y.shape[0])

        if not flatten:
            scatter_z = data[target]
        else:
            # TODO: average posterior at each coordinate
            # TODO: use true density at coordinate and not best match in available grid
            diffs = np.expand_dims(meshed_coords, 2) - np.expand_dims(data.loc[:, [x_coord, y_coord]].to_numpy().T, 0)
            dists = np.sqrt(np.square(diffs).sum(axis=1))
            best_matches = np.argmin(dists, axis=0)

            scatter_z = pred_sample.mean(
                axis=1
            )[best_matches]

        # TODO: add labels and change font
        fig = go.Figure(
            data=[
                go.Volume(
                    x=meshed_x,
                    y=meshed_y,
                    z=meshed_z,
                    value=log_density.flatten(),
                    isomin=log_density.min(),
                    isomax=log_density.max(),
                    colorscale=colormap,  # choose a colorscale
                    opacity=volume_opacity,  # needs to be small to see through all surfaces
                    opacityscale='max',
                    surface_count=surface_count,  # needs to be a large number for good volume rendering,
                    showscale=False
                ),
                go.Surface(
                    x=x_base_coords,
                    y=y_base_coords,
                    z=pred_sample.mean(axis=1).reshape(x_base_coords.shape[0], y_base_coords.shape[0]),
                    opacity=0.0,
                    showscale=False,
                    contours={
                        "z": {
                            "show": True,
                            "start": sample_bins.min(),
                            "end": sample_bins.max(),
                            "size": (sample_bins.max() - sample_bins.min()) / level_curves
                        }
                    }
                ),
                go.Scatter3d(
                    x=data[x_coord],
                    y=data[y_coord],
                    z=scatter_z,
                    mode='markers',
                    marker=dict(
                        size=1,
                        color='black',
                        opacity=1.0
                    )
                )
            ]
        )

        fig.update(layout_showlegend=False)
        fig.update_layout(font_family=plt.rcParams['font.family'][0])
        if show_plots:
            fig.show()
        fig.write_image(os.path.join(root_path, output_path, f'{quantity_name}_3d.png'), scale=image_scale)


if __name__ == '__main__':
    Fire(explain)
