import contextlib
import os
import warnings

import yaml

import numpy as np
import pandas as pd
import ray

from time import time
from typing import Union
from fire import Fire
from ray import air
from ray import tune as rt
from ray.tune.search import BasicVariantGenerator
from ray.tune.search.hyperopt import HyperOptSearch
from sklearn.model_selection import train_test_split

from __init__ import root_path
from src.models.cocoafuse.cocoafuse import CoCoAFusE
from src.models.moe.moe import MoE
from src.utils.io import cast_value


def tune(
        input_path: str,
        output_path: str,
        model_type: str,
        training_filename: str = 'train_data.csv',
        feature_prefix='x',
        target_prefix='y',
        metric: str = 'waic',
        mode: str = 'max',
        hold_out: bool = True,
        test_fraction: float = 0.5,
        shuffle: bool = True,
        seed: int = 42,
        # raytune options
        trials: int = 20,
        n_workers: int = 3,
        cpus_per_worker: int = 4,
        # sampling options
        posterior_samples: int = 1000,
        num_chains: int = 1,
        thinning: int = 1,
        # hyperparameter options (set a value for these variables to exclude them from tuning)
        n_experts_grid_search: bool = False,
        embedding_grid_search: bool = False,
        degree_grid_search: bool = False,
        **model_kwargs
):
    # 00 - setup
    assert model_type in ["MoE", "CoCoAFusE"], f'Unknown model type: {model_type}!'
    assert metric in ['lppd', 'waic', 'loo'], f'Unknown metric: {metric}!'
    np.random.seed(seed)
    grid_search = any((n_experts_grid_search, embedding_grid_search, degree_grid_search))
    if grid_search:
        warnings.warn('Grid search is enabled, using "BasicVariantGenerator" search algorithm...', category=UserWarning)

    # training data
    dataset = pd.read_csv(os.path.join(root_path, input_path, training_filename))

    if hold_out:
        train_data, test_data = train_test_split(dataset, test_size=test_fraction, shuffle=shuffle, random_state=seed)
        x_train = train_data.filter(regex=rf'^{feature_prefix}').to_numpy()
        y_train = train_data.filter(regex=rf'^{target_prefix}').to_numpy().ravel()
        x_test = test_data.filter(regex=rf'^{feature_prefix}').to_numpy()
        y_test = test_data.filter(regex=rf'^{target_prefix}').to_numpy().ravel()
    else:
        x_train = dataset.filter(regex=rf'^{feature_prefix}').to_numpy()
        y_train = dataset.filter(regex=rf'^{target_prefix}').to_numpy().ravel()
        x_test = y_test = None

    # 01 - definition of the hyperparameter space
    if model_type == 'MoE':
        hyperparameter_space = MoE.get_hyperparameter_space(
            n_experts_grid_search=n_experts_grid_search,
            degree_grid_search=degree_grid_search,
            embedding_grid_search=embedding_grid_search,
            **model_kwargs
        )
    else:
        hyperparameter_space = CoCoAFusE.get_hyperparameter_space(
            n_experts_grid_search=n_experts_grid_search,
            degree_grid_search=degree_grid_search,
            embedding_grid_search=embedding_grid_search,
            **model_kwargs
        )

    # 02 - setup of the parallel processes for the hyperparameter tuning
    # TODO: add options to change algorithm
    ray.init()
    run_config = air.RunConfig()
    algo = HyperOptSearch(random_state_seed=seed) if not grid_search else BasicVariantGenerator(random_state=seed)

    # 03 - definition of the objective function
    # TODO: remove code redundancy
    def objective(params):
        with open(os.devnull, 'w') as devnull:
            with contextlib.redirect_stderr(devnull):
                # model construction
                if model_type == 'MoE':
                    model = MoE(
                        quiet=True,
                        **{k: cast_value(k, v) for k, v in params.items()}
                    )
                else:
                    model = CoCoAFusE(
                        quiet=True,
                        **{k: cast_value(k, v) for k, v in params.items()}
                    )

                # fitting and sampling from the posterior
                model.fit(
                    x_train, y_train,
                    X_test=x_test,
                    y_test=y_test,
                    posterior_samples=posterior_samples,
                    num_chains=num_chains,
                    thinning=thinning,
                    seed=seed
                )

        return model.stats

    # 04 - allocation of resources (https://docs.ray.io/en/latest/tune/tutorials/tune-resources.html)
    resource_config = {"cpu": cpus_per_worker}
    trainable_with_resources = rt.with_resources(objective, resource_config)
    tuner = rt.Tuner(
        trainable_with_resources,
        tune_config=rt.TuneConfig(
            metric=metric,
            mode=mode,
            search_alg=algo,
            num_samples=trials if not grid_search else 1,
            max_concurrent_trials=n_workers
        ),
        run_config=run_config,
        param_space=hyperparameter_space,
    )
    # 02a - timed evaluation
    t_start = time()
    results = tuner.fit()
    t_end = time()

    print(f'Hyperparameter tuning took {t_end - t_start:.2f} seconds')
    results.get_dataframe().to_csv(os.path.join(root_path, output_path, 'trial_history.csv'))


if __name__ == '__main__':
    Fire(tune)
