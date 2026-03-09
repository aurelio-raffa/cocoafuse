import os
import sys
import warnings
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fire import Fire
from scipy.interpolate import griddata, LinearNDInterpolator, NearestNDInterpolator, RBFInterpolator
from sklearn.linear_model import LinearRegression

from __init__ import root_path
from src.models.cocoafuse.cocoafuse import CoCoAFusE
from src.models.moe.moe import MoE


# TODO: add 3d plot where applicable
# TODO: remove code duplication
def infer(
        data_path: str,
        model_path: str,
        output_path: str,
        model_type: str,
        feature_prefix: str = 'x',
        mode: str = 'marginal',
        id_label: Union[str, None] = None,
        time_coordinate: Union[str, None] = None,
        display_coordinate_index: Union[int, None] = 0,
        grid_display_coordinate_x_index: Union[int, None] = 0,
        grid_display_coordinate_y_index: Union[int, None] = 1,
        sort_coordinate: bool = True,
        query_samples: Union[int, None] = 3600,
        display_draws: int = 10000,
        seed: int = 42
):
    # setup
    assert model_type in ["MoE", "CoCoAFusE"], f'Unknown model type: {model_type}!'
    assert mode in ['marginal', 'trajectories', 'grid'], f'Unknown mode: {mode}!'
    np.random.seed(seed)

    # loading data
    data = pd.read_csv(os.path.join(root_path, data_path))
    model = MoE.load(model_path) if model_type == 'MoE' else CoCoAFusE.load(model_path)

    # preparing the data to create a grid
    coordinates = data.filter(regex=rf'^{feature_prefix}').to_numpy()

    query_times = None
    query_trajectories = None
    if mode == 'marginal':
        # either creates the query points interpolating along one of the features or along the index
        x_coordinate_order = np.arange(coordinates.shape[0])
        if sort_coordinate:
            x_coordinate_order = np.argsort(coordinates[:, display_coordinate_index].ravel())
        coordinates = coordinates[x_coordinate_order, :].copy()

        # assembling the query points
        if query_samples is not None:
            query_points = np.zeros((query_samples, coordinates.shape[1]))

            # creating the sampling coordinates
            for j in range(query_points.shape[1]):
                eval_points = np.linspace(
                    coordinates[:, display_coordinate_index].min(),
                    coordinates[:, display_coordinate_index].max(),
                    query_samples
                ) if display_coordinate_index is not None else np.linspace(
                    0.0,
                    coordinates.shape[0],
                    query_samples
                )

                recorded_coordinates = \
                    coordinates[:, display_coordinate_index] \
                    if display_coordinate_index is not None else \
                    x_coordinate_order

                query_points[:, j] = np.interp(
                    eval_points,
                    recorded_coordinates,
                    coordinates[:, j]
                )
        else:
            query_points = coordinates.copy()
    elif mode == 'trajectories':
        # interpolates along time axis of each trajectory
        assert id_label is not None and time_coordinate is not None, \
            'id_label and time_coordinate must be provided to infer along multiple trajectories'

        n_trajectories = data[id_label].nunique()

        # assembling the query points
        query_points = np.zeros((n_trajectories, query_samples, coordinates.shape[1]))
        query_times = np.zeros((n_trajectories, query_samples))
        query_trajectories = np.zeros((n_trajectories, query_samples))

        # creating the sampling coordinates - ensures every trajectory has query_samples samples
        for i in data[id_label].unique():
            trajectory_time = data.loc[data[id_label] == i, time_coordinate].values

            # TODO: check that all trajectories are the same length
            # interpolating uniformly in time
            eval_points = np.linspace(
                data.loc[data[id_label] == i, time_coordinate].min(),
                data.loc[data[id_label] == i, time_coordinate].max(),
                query_samples
            )
            query_times[i, :] = eval_points
            query_trajectories[i, :] = i

            for j in range(query_points.shape[2]):
                query_points[i, :, j] = np.interp(
                    eval_points,
                    trajectory_time,
                    coordinates[data[id_label] == i, j]
                )

        query_points = query_points.reshape(n_trajectories * query_samples, coordinates.shape[1])
    else:
        # TODO: add strategy to fill-in other features
        # creates query points according to a 2d grid of 2 features
        query_samples_x = int(np.sqrt(query_samples))
        query_samples_y = query_samples // query_samples_x

        eval_points_x = np.linspace(
            coordinates[:, grid_display_coordinate_x_index].min(),
            coordinates[:, grid_display_coordinate_x_index].max(),
            query_samples_x
        )
        eval_points_y = np.linspace(
            coordinates[:, grid_display_coordinate_y_index].min(),
            coordinates[:, grid_display_coordinate_y_index].max(),
            query_samples_y
        )

        query_grid_x, query_grid_y = np.meshgrid(eval_points_x, eval_points_y)
        non_grid_coords = [
            c for c in range(coordinates.shape[1])
            if c not in [grid_display_coordinate_x_index, grid_display_coordinate_y_index]
        ]

        if non_grid_coords:
            warnings.warn(f'Using grid mode with {coordinates.shape[1]} > 2 features, results might be inaccurate!')
            print('Using RBFInterpolator to reconstruct non-grid coordinates...', file=sys.stderr)

            coord_list = [None] * coordinates.shape[1]
            coord_list[grid_display_coordinate_x_index] = query_grid_x.reshape(-1, 1)
            coord_list[grid_display_coordinate_y_index] = query_grid_y.reshape(-1, 1)

            for coord in non_grid_coords:
                interpolator = RBFInterpolator(
                    coordinates[:, [grid_display_coordinate_x_index, grid_display_coordinate_y_index]],
                    coordinates[:, coord]
                )
                coord_list[coord] = interpolator(
                    np.concatenate([query_grid_x.reshape(-1, 1), query_grid_y.reshape(-1, 1)], axis=1)
                ).reshape(-1, 1)
        else:
            coord_list = [query_grid_x.reshape(-1, 1), query_grid_y.reshape(-1, 1)]

        query_points = np.concatenate(coord_list, axis=1)

    # saving the query points
    query_points_data = pd.DataFrame(query_points, columns=data.filter(regex=rf'^{feature_prefix}').columns)
    if mode == 'trajectories':
        query_points_data[time_coordinate] = query_times.ravel()
        query_points_data[id_label] = query_trajectories.ravel()
    query_points_data.to_parquet(os.path.join(root_path, output_path, f'query_points.parquet'))

    # generating the samples
    if model_type == 'MoE':
        posterior_predictions, posterior_alphas, posterior_zetas = model.predict(
            query_points, predictive_samples=display_draws, retall=True
        )
        posterior_betas = None
        posterior_gammas = None
    else:
        posterior_predictions, posterior_alphas, posterior_zetas, posterior_betas, posterior_gammas = model.predict(
            query_points, predictive_samples=display_draws, retall=True
        )

    with open(os.path.join(root_path, output_path, 'posterior_predictions.npy'), 'wb') as handle:
        np.save(handle, posterior_predictions)

    with open(os.path.join(root_path, output_path, 'posterior_alphas.npy'), 'wb') as handle:
        np.save(handle, posterior_alphas)

    with open(os.path.join(root_path, output_path, 'posterior_zetas.npy'), 'wb') as handle:
        np.save(handle, posterior_zetas)

    if model_type == 'CoCoAFusE':
        with open(os.path.join(root_path, output_path, 'posterior_betas.npy'), 'wb') as handle:
            np.save(handle, posterior_betas)

        with open(os.path.join(root_path, output_path, 'posterior_gammas.npy'), 'wb') as handle:
            np.save(handle, posterior_gammas)


if __name__ == "__main__":
    Fire(infer)
