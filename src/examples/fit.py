import json
import os

import numpy as np
import pandas as pd
import yaml
from fire import Fire

from __init__ import root_path
from src.models.moe.moe import MoE
from src.models.cocoafuse.cocoafuse import CoCoAFusE
from src.utils.io import cast_value


# FIXME: issue with multiple chains (experts are exchangeable!)
# TODO: parameters trajectory plots
# TODO: mlflow
# TODO: marginalize and compute KL divergence (binning) on y distribution
def fit(
        input_path: str,
        output_path: str,
        model_type: str,
        model_config: str = None,
        training_filename: str = 'train_data.csv',
        test_filename: str = 'test_data.csv',
        test_log_likelihood: bool = True,
        feature_prefix='x',
        target_prefix='y',
        posterior_samples: int = 5000,
        num_chains: int = 1,
        thinning: int = 5,
        seed: int = 42,
        **model_kwargs
):
    # setup
    assert model_type in ["MoE", "CoCoAFusE"], f'Unknown model type: {model_type}!'
    np.random.seed(seed)

    if model_config is not None:
        with open(os.path.join(root_path, model_config), 'r') as handle:
            config = yaml.safe_load(handle)
    else:
        config = {}

    # training data
    training_data = pd.read_csv(os.path.join(root_path, input_path, training_filename))
    x_train = training_data.filter(regex=rf'^{feature_prefix}').to_numpy()
    y_train = training_data.filter(regex=rf'^{target_prefix}').to_numpy().ravel()

    # test data
    test_data = pd.read_csv(os.path.join(root_path, input_path, test_filename))
    x_test = test_data.filter(regex=rf'^{feature_prefix}').to_numpy()
    y_test = test_data.filter(regex=rf'^{target_prefix}').to_numpy().ravel()

    # model construction
    if model_type == 'MoE':
        model = MoE(
            **model_kwargs,
            **{k: cast_value(k, v) for k, v in config.items()}
        )
    else:
        model = CoCoAFusE(
            **model_kwargs,
            **{k: cast_value(k, v) for k, v in config.items()}
        )

    # fitting and sampling from the posterior
    model.fit(
        x_train, y_train,
        X_test=x_test if test_log_likelihood else None,
        y_test=y_test if test_log_likelihood else None,
        posterior_samples=posterior_samples,
        num_chains=num_chains,
        thinning=thinning,
        seed=seed
    )
    scores = model.stats
    print('Diagnostics:')
    print(f'\tBFMI: {model.bfmi:.3f}')
    print(f'\tRHAT: {model.rhat:.3f}')
    print(f'\tESS: {model.ess:.3f}')
    print(f'\tDivergences: {model.divergences}')
    print(f'\tMax Treedepths: {model.max_treedepths}')
    print('Train scores:')
    print(f'\tLOO: {model.loo:.3f} (p_LOO: {model.p_loo:.3f}, se: {model.loo_se:.3f})')
    print(f'\tWAIC: {model.waic:.3f} (p_WAIC: {model.p_waic:.3f}, se: {model.waic_se:.3f})')
    if test_log_likelihood:
        print('Test scores:')
    print(f'\tLPPD: {model.lppd:.3f} (se: {model.lppd_se:.3f})')

    # saving the inference data
    model.posterior_samples.to_csv(os.path.join(root_path, output_path, 'posterior_samples.csv'), index=False)

    # saving the model
    model.save(os.path.join(output_path, 'model'))

    # saving the scores
    with open(os.path.join(root_path, output_path, 'scores.json'), 'w') as handle:
        json.dump(scores, handle)


if __name__ == '__main__':
    Fire(fit)
