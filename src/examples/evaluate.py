import os

import numpy as np
import pandas as pd

from fire import Fire

from __init__ import root_path
from src.models.cocoafuse.cocoafuse import CoCoAFusE
from src.models.moe.moe import MoE
from src.utils.evaluation import model_evaluation


# TODO: add 3d plot where applicable
# TODO: remove code duplication
def evaluate(
        data_path: str,
        model_path: str,
        output_path: str,
        model_type: str,
        feature_prefix: str = 'x',
        target_prefix: str = 'y',
        predictive_samples: int = 5000,
        confidence_lb: float = 0.05,
        confidence_ub: float = 1.0,
        confidence_step: int = 0.05,
        seed: int = 42
):
    # setup
    np.random.seed(seed)
    assert model_type in ['MoE', 'CoCoAFusE']

    # loading data
    data = pd.read_csv(os.path.join(root_path, data_path))
    model = MoE.load(model_path) if model_type == 'MoE' else CoCoAFusE.load(model_path)

    print('Model scores:')
    print(f'LPPD: {model.lppd:.3f} ± {model.lppd_se:.3f}')
    print(f'WAIC: {model.waic:.3f} ± {model.waic_se:.3f} (p_WAIC: {model.p_waic:.3f})')
    print(f'LOO:  {model.loo:.3f} ± {model.loo_se:.3f} (p_LOO: {model.p_loo:.3f})')

    # preparing the data to create a grid
    coordinates = data.filter(regex=rf'^{feature_prefix}').to_numpy()
    targets = data.filter(regex=rf'^{target_prefix}').to_numpy()

    # computing posterior predictions
    posterior_predictions = model.predict(coordinates, predictive_samples=predictive_samples)

    # performing evaluation
    results = model_evaluation(
        model=model,
        targets=targets,
        posterior_predictions=posterior_predictions,
        confidence_lb=confidence_lb,
        confidence_ub=confidence_ub,
        confidence_step=confidence_step
    )
    print(results.iloc[list(range(7)) + [-2, -1], :])
    results.to_csv(os.path.join(root_path, output_path, f'evaluation.csv'), index_label='quantity')


if __name__ == "__main__":
    Fire(evaluate)

