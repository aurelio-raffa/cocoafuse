import json
import os
from typing import Union

import pandas as pd
import numpy as np

from fire import Fire

from src.utils import root_path
from src.utils.evaluation import model_evaluation


def transform(
        data_path: str,
        inference_path: str,
        output_path: str,
        feature_prefix: str = 'x',
        display_coordinate_index: Union[int, None] = 0,
        sort_coordinate: bool = True,
        evaluate: bool = True,
        coefs: Union[float, np.ndarray, list, str] = 0.0,
        scale: float = 1.0,
        bias: float = 0.0,
        norm: float = 1.0,
        shift: int = 0,
        target: str = 'y',
        confidence_lb: float = 0.05,
        confidence_ub: float = 1.0,
        confidence_step: int = 0.05
):
    assert not ((shift != 0) and sort_coordinate), 'Cannot specify both shift and sort_coordinate!'
    data = pd.read_csv(os.path.join(root_path, data_path))
    query_points_data = pd.read_parquet(os.path.join(root_path, inference_path, 'query_points.parquet'))
    query_points = query_points_data.filter(regex=rf'^{feature_prefix}').to_numpy()
    with open(os.path.join(root_path, inference_path, 'posterior_predictions.npy'), 'rb') as handle:
        posterior_predictions = np.load(handle)

    # TODO: automate scaling - var_scales_path: str = None,
    if isinstance(coefs, str) or isinstance(coefs, list):
        coefs = np.array(json.loads(coefs) if isinstance(coefs, str) else coefs)

    # transformation of the prediction
    posterior_predictions *= scale
    posterior_predictions += np.dot(query_points, coefs).reshape(-1, 1) + bias
    posterior_predictions /= norm

    # sorting coordinate (useful for plotting)
    x_coordinate_order = np.arange(query_points.shape[0])
    if sort_coordinate:
        x_coordinate_order = np.argsort(query_points[:, display_coordinate_index].ravel())
        data = data.sort_values(by=query_points_data.columns[display_coordinate_index])
        query_points_data = query_points_data.iloc[x_coordinate_order, :].copy()
        posterior_predictions = posterior_predictions[x_coordinate_order, :]

    if shift != 0:
        assert shift > 0, 'shift cannot be negative!'
        # posterior_predictions = np.roll(posterior_predictions, shift, axis=0)
        # posterior_predictions[shift:, :] = np.nan
        posterior_predictions = posterior_predictions[:-shift, :].copy()
        data = data.iloc[shift:, :].copy()
        query_points_data = query_points_data.iloc[:-shift, :].copy()

    # TODO: evaluations
    query_points_data.to_parquet(os.path.join(root_path, output_path, 'query_points.parquet'))
    data.to_csv(os.path.join(root_path, output_path, 'data.csv'))
    with open(os.path.join(root_path, output_path, 'posterior_predictions.npy'), 'wb') as handle:
        np.save(handle, posterior_predictions)

    if evaluate:
        results = model_evaluation(
            targets=data[target].to_numpy(),
            posterior_predictions=posterior_predictions,
            confidence_lb=confidence_lb,
            confidence_ub=confidence_ub,
            confidence_step=confidence_step
        )
        print(results.iloc[[0, 1, 2] + [-2, -1], :])
        results.to_csv(os.path.join(root_path, output_path, f'transformed_evaluation.csv'), index_label='quantity')

    for inference_file in (
            'posterior_alphas.npy',
            'posterior_zetas.npy',
            'posterior_betas.npy',
            'posterior_gammas.npy'
    ):
        if os.path.exists(os.path.join(root_path, inference_path, inference_file)):
            with open(os.path.join(root_path, inference_path, inference_file), 'rb') as handle:
                inference_data = np.load(handle)

            if sort_coordinate:
                inference_data = inference_data[x_coordinate_order, :]

            if shift != 0:
                inference_data = inference_data[:-shift, :].copy()

            with open(os.path.join(root_path, output_path, inference_file), 'wb') as handle:
                np.save(handle, inference_data)


if __name__ == "__main__":
    Fire(transform)
