import contextlib
import json
import multiprocessing
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd

from abc import ABC, abstractmethod

import xarray
from cmdstanpy import CmdStanModel as StanModel
from itertools import product, repeat
from typing import List, Dict, Any, Tuple, Union, Callable
from ray import tune as rt
from arviz import convert_to_inference_data, ELPDData, waic, loo, bfmi, ess, rhat, mcse
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.preprocessing import PolynomialFeatures
from tqdm import tqdm

from src import root_path


def seeded_optimizer(optimizer: Callable, arguments: Any, kw_arguments: Dict[str, Any]) -> Any:
    return optimizer(arguments, **kw_arguments)


# TODO: test feature transformation
# TODO: add verbosity control
class CombinerModel(ABC, BaseEstimator, RegressorMixin):
    """Base class for Bayesian MoE and CoCoAFusE"""
    _prior_vector_hps: Dict[str, str] = dict()
    _prior_matrix_hps: Dict[str, tuple] = dict()
    # TODO: make dependent on formulation
    _init_vars: Dict[str, tuple] = dict()
    _diagnostics_vars: Dict[str, tuple] = dict()

    @staticmethod
    def _str_list_to_array(v_raw: Union[str, list], v_name: str, shape_0: Union[int, None]):
        v_array = np.array(json.loads(v_raw) if isinstance(v_raw, str) else v_raw)
        if shape_0 is not None:
            assert v_array.shape[0] == shape_0, \
                f'Incorrect "{v_name}" specification: {v_array.shape[0]} != {shape_0} (= M)!'
        return v_array

    def __init__(
            self,
            n_experts: int = 3,
            stan_path: str = None,
            fit_expert_intercept: bool = True,
            feature_degree: int = 1,
            # prior hyperparameters
            theta_means: Union[float, np.ndarray, list, str] = 0.0,
            theta_sigmas: Union[float, np.ndarray, list, str] = 1.0,
            theta_bias_means: Union[float, np.ndarray, list, str] = None,
            theta_bias_means_low: Union[float, np.ndarray] = None,
            theta_bias_means_high: Union[float, np.ndarray] = None,
            theta_bias_sigmas: Union[float, np.ndarray, list, str] = None,
            sigmas_log_means: Union[float, np.ndarray, list, str] = None,
            sigmas_log_means_low: Union[float, np.ndarray] = -1.0,
            sigmas_log_means_high: Union[float, np.ndarray] = 0.0,
            sigmas_log_sigmas: Union[float, np.ndarray, list, str] = 1.0,
            alphas_coef_means: Union[float, np.ndarray, list, str] = 0.0,
            alphas_coef_sigmas: Union[float, np.ndarray, list, str] = 1.0,
            alphas_coef_bias_means: Union[float, np.ndarray] = None,
            alphas_coef_bias_sigmas: Union[float, np.ndarray] = None,
            # embedding options
            embedding: str = 'PolynomialFeatures',
            fit_gating_intercept: bool = True,
            feature_symmetries: Union[np.number, str, list, np.ndarray, None] = None,
            degree: int = 1,
            n_components: int = 10,
            gamma: float = 1.0,
            # sampling options
            sampling_processes: int = multiprocessing.cpu_count(),
            variational: bool = False,
            variational_algorithm: str = 'meanfield',
            variational_grad_samples: int = 10,
            variational_elbo_samples: int = 100,
            init_method: Union[str, None] = None,
            iter_warmup: int = 100,     # default is iter/2, if none is provided
            max_treedepth: int = 10,
            step_size: Union[float, List[float], None] = None,
            adapt_delta: float = 0.8,
            random_state: int = 42,
            # other options
            quiet: bool = True,
            **kernel_options
    ):
        assert init_method in ['variational', 'pmle', None], f'Unrecognized init_method: {init_method}!'
        assert sigmas_log_means_low < sigmas_log_means_high, 'Incorrect low and high for log sigma means!'
        self._n_experts: int = n_experts
        self._n_features = None
        self._dim_embedding = None
        self._n_datapoints = None
        self._prior_hps: dict = {}
        self._posterior_samples = None
        self._samples = None
        self._inference_data = None
        self._waic = None
        self._loo = None
        self._sampling_processes = sampling_processes
        self._fit_expert_intercept = fit_expert_intercept

        if np.isscalar(feature_symmetries):
            self._feature_symmetries = [int(feature_symmetries)]
        elif hasattr(feature_symmetries, '__iter__'):
            self._feature_symmetries = [int(x) for x in feature_symmetries]
        elif isinstance(feature_symmetries, str):
            self._feature_symmetries = [int(x) for x in feature_symmetries.split('\n')]
        elif feature_symmetries is None:
            self._feature_symmetries = None
        else:
            raise ValueError('Ill specified feature symmetry options!')

        # temporary directory to store the stan files
        self._formulation = None
        self._temp_dir = tempfile.mkdtemp()
        os.chmod(self._temp_dir, 0o777)     # providing full access
        if stan_path is not None and os.path.isfile(stan_path):
            self._stan_path = os.path.join(self._temp_dir, stan_path.split(os.sep)[-1])
            shutil.copy(stan_path, self._stan_path)

        self._feature_symmetries = feature_symmetries
        self._feature_degree = feature_degree
        self._fit_gating_intercept = fit_gating_intercept
        self._data: Any = None
        self._quiet = quiet
        self._variational = variational
        self._variational_algorithm = variational_algorithm
        self._variational_grad_samples = variational_grad_samples
        self._variational_elbo_samples = variational_elbo_samples
        self._init_method = init_method
        self.iter_warmup = iter_warmup
        self.max_treedepth = max_treedepth
        self.step_size = step_size
        self.adapt_delta = adapt_delta
        self.model: StanModel = None

        # diagnostics
        self._divergences = None
        self._max_treedepths = None
        self._bfmi = None
        self._ess = None
        self._rhat = None
        self._mcse = None

        # other info
        self._fit_time = None
        self._init_time = 0.0

        # casting the parameters to array if they have been provided as a json-encoded string or list
        if isinstance(theta_means, str) or isinstance(theta_means, list):
            theta_means = self._str_list_to_array(theta_means, 'theta_means', n_experts)
        if isinstance(theta_sigmas, str) or isinstance(theta_sigmas, list):
            theta_sigmas = self._str_list_to_array(theta_sigmas, 'theta_sigmas', n_experts)
        if isinstance(theta_bias_means, str) or isinstance(theta_bias_means, list):
            theta_bias_means = self._str_list_to_array(theta_bias_means, 'theta_bias_means', n_experts)
        if isinstance(theta_bias_sigmas, str) or isinstance(theta_bias_sigmas, list):
            theta_bias_sigmas = self._str_list_to_array(theta_bias_sigmas, 'theta_bias_means', n_experts)
        if isinstance(sigmas_log_means, str) or isinstance(sigmas_log_means, list):
            sigmas_log_means = self._str_list_to_array(sigmas_log_means, 'theta_bias_means', n_experts)
        if isinstance(sigmas_log_sigmas, str) or isinstance(sigmas_log_sigmas, list):
            sigmas_log_sigmas = self._str_list_to_array(sigmas_log_sigmas, 'theta_bias_means', n_experts)
        if isinstance(alphas_coef_means, str) or isinstance(alphas_coef_means, list):
            alphas_coef_means = self._str_list_to_array(alphas_coef_means, 'alphas_coef_means', n_experts)
        if isinstance(alphas_coef_sigmas, str) or isinstance(alphas_coef_sigmas, list):
            alphas_coef_sigmas = self._str_list_to_array(alphas_coef_sigmas, 'alphas_coef_sigmas', n_experts)

        self._prior_hps = {
            'theta_means': (
                theta_means,
                # the biases are evenly spaced between the provided low and high
                np.linspace(theta_bias_means_low, theta_bias_means_high, num=n_experts)
                if theta_bias_means is None and theta_bias_means_low is not None and theta_bias_means_high is not None
                else theta_bias_means
            ),
            'theta_sigmas': (theta_sigmas, theta_bias_sigmas),
            'sigmas_log_means': (
                # the log-sigmas are evenly spaced between the provided low and high
                np.linspace(sigmas_log_means_low, sigmas_log_means_high, num=n_experts)
                if sigmas_log_means is None
                else sigmas_log_means,
                None
            ),
            'sigmas_log_sigmas': (sigmas_log_sigmas, None),
            'alphas_coef_means': (alphas_coef_means, alphas_coef_bias_means),
            'alphas_coef_sigmas': (alphas_coef_sigmas, alphas_coef_bias_sigmas)
        }

        self.feature_transformer = PolynomialFeatures(degree=feature_degree, include_bias=fit_expert_intercept)
        if embedding == 'PolynomialFeatures':
            self.phi = PolynomialFeatures(degree=degree, include_bias=False, **kernel_options)
            self._n_components = None
        elif embedding == 'RBFSampler':
            self.phi = RBFSampler(n_components=n_components, gamma=gamma, random_state=random_state)
            self._n_components = n_components
        elif embedding == 'Nystroem':
            self.phi = Nystroem(n_components=n_components, gamma=gamma, random_state=random_state, **kernel_options)
            self._n_components = n_components
        else:
            raise NotImplementedError(f"Unknown embedding {embedding}!")

    def __del__(self):
        self.invalidate_cache()

    def invalidate_cache(self):
        try:
            shutil.rmtree(self._temp_dir)
        except:
            pass
        self._temp_dir = None

    def regenerate_cache(self, asset_path: str = None):
        self.invalidate_cache()
        self._temp_dir = tempfile.mkdtemp()
        if asset_path is not None:
            shutil.copytree(os.path.join(root_path, asset_path), self._temp_dir, dirs_exist_ok=True)

    # TODO cleanup assets directory before saving with warning
    def save(self, save_path: str) -> None:
        shutil.rmtree(os.path.join(root_path, save_path, 'assets'), ignore_errors=True)
        os.makedirs(os.path.join(root_path, save_path, 'assets'), exist_ok=True)
        shutil.copytree(self._temp_dir, os.path.join(root_path, save_path, 'assets'), dirs_exist_ok=True)
        self.invalidate_cache()

        with open(os.path.join(root_path, save_path, 'model.pkl'), 'wb') as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, load_path: str):
        with open(os.path.join(root_path, load_path, 'model.pkl'), 'rb') as handle:
            model = pickle.load(handle)

        model.regenerate_cache(asset_path=os.path.join(load_path, 'assets'))
        return model

    # TODO: add support to specify prior hyperparameter distribution
    @classmethod
    def _get_hyperparameter_space(
            cls,
            n_experts_grid_search: bool = False,
            degree_grid_search: bool = False,
            embedding_grid_search: bool = False,
            n_experts: int = None,
            n_experts_lb: int = 2,
            n_experts_ub: int = 6,
            feature_degree: int = None,
            feature_degree_lb: int = 1,
            feature_degree_ub: int = 4,
            degree: int = None,
            degree_lb: int = 1,
            degree_ub: int = 4,
            n_components: int = None,
            n_components_lb: int = 3,
            n_components_ub: int = 100,
            embedding: str = None,
            gamma: float = None,
            gamma_lb: float = 0.1,
            gamma_ub: float = 100.0,
            # prior hyperparameters - use with caution!
            # the default behaviour is not to tune these
            theta_means: float = None,
            theta_means_lb: float = None,
            theta_means_ub: float = None,
            theta_sigmas: float = None,
            theta_sigmas_lb: float = None,
            theta_sigmas_ub: float = None,
            theta_bias_means: float = None,
            theta_bias_means_lb: float = None,
            theta_bias_means_ub: float = None,
            theta_bias_means_low: float = None,
            theta_bias_means_low_lb: float = None,
            theta_bias_means_low_ub: float = None,
            theta_bias_means_high: float = None,
            theta_bias_means_high_lb: float = None,
            theta_bias_means_high_ub: float = None,
            theta_bias_sigmas: float = None,
            theta_bias_sigmas_lb: float = None,
            theta_bias_sigmas_ub: float = None,
            sigmas_log_means: float = None,
            sigmas_log_means_lb: float = None,
            sigmas_log_means_ub: float = None,
            sigmas_log_means_low: float = None,
            sigmas_log_means_low_lb: float = None,
            sigmas_log_means_low_ub: float = None,
            sigmas_log_means_high: float = None,
            sigmas_log_means_high_lb: float = None,
            sigmas_log_means_high_ub: float = None,
            sigmas_log_sigmas: float = None,
            sigmas_log_sigmas_lb: float = None,
            sigmas_log_sigmas_ub: float = None,
            sigmas_log_bias_means: float = None,
            sigmas_log_bias_means_lb: float = None,
            sigmas_log_bias_means_ub: float = None,
            sigmas_log_bias_sigmas: float = None,
            sigmas_log_bias_sigmas_lb: float = None,
            sigmas_log_bias_sigmas_ub: float = None,
            alphas_coef_means: float = None,
            alphas_coef_means_lb: float = None,
            alphas_coef_means_ub: float = None,
            alphas_coef_sigmas: float = None,
            alphas_coef_sigmas_lb: float = None,
            alphas_coef_sigmas_ub: float = None,
            alphas_coef_bias_means: float = None,
            alphas_coef_bias_means_lb: float = None,
            alphas_coef_bias_means_ub: float = None,
            alphas_coef_bias_sigmas: float = None,
            alphas_coef_bias_sigmas_lb: float = None,
            alphas_coef_bias_sigmas_ub: float = None,
            # other parameters (just captured and returned)
            **static_kwargs
    ):
        if sigmas_log_means_low_ub is not None and sigmas_log_means_high_lb is not None:
            assert sigmas_log_means_low_ub < sigmas_log_means_high_lb, \
                'Incorrectly specified lower and upper bounds for sigmas_log_means_low and sigmas_log_means_high!'

        if theta_bias_means_low_ub is not None and theta_bias_means_high_lb is not None:
            assert theta_bias_means_low_ub < theta_bias_means_high_lb, \
                'Incorrectly specified lower and upper bounds for theta_bias_means_low and theta_bias_means_high!'

        if n_experts is not None:
            n_experts_domain = n_experts
        elif n_experts_grid_search:
            n_experts_domain = rt.grid_search(range(n_experts_lb, n_experts_ub + 1))
        else:
            n_experts_domain = rt.quniform(n_experts_lb, n_experts_ub, 1)

        if embedding is not None:
            embedding_domain = embedding
        elif embedding_grid_search:
            embedding_domain = rt.grid_search(['PolynomialFeatures', 'RBFSampler', 'Nystroem'])
        else:
            embedding_domain = rt.choice(['PolynomialFeatures', 'RBFSampler', 'Nystroem'])

        if feature_degree is not None:
            feature_degree_domain = feature_degree
        else:
            feature_degree_domain = rt.quniform(feature_degree_lb, feature_degree_ub, 1)

        hyperparameter_space = {
            'n_experts': n_experts_domain,
            'embedding': embedding_domain,
            'feature_degree': feature_degree_domain
        }
        if embedding is None:
            hyperparameter_space.update(
                {
                    'degree':
                        rt.quniform(degree_lb, degree_ub, 1) if degree is None else degree,
                    'n_components':
                        rt.qloguniform(n_components_lb, n_components_ub, 1) if n_components is None else n_components,
                    'gamma':
                        rt.loguniform(gamma_lb, gamma_ub) if gamma is None else gamma
                }
            )
        elif embedding == 'PolynomialFeatures':
            if degree is not None:
                degree_domain = n_experts
            elif degree_grid_search:
                degree_domain = rt.grid_search(range(degree_lb, degree_ub + 1))
            else:
                degree_domain = rt.quniform(degree_lb, degree_ub, 1)
            hyperparameter_space.update({'degree': degree_domain})
        elif embedding in ('RBFSampler', 'Nystroem'):
            hyperparameter_space.update(
                {
                    'n_components':
                        rt.qloguniform(n_components_lb, n_components_ub, 1) if n_components is None else n_components,
                    'gamma':
                        rt.loguniform(gamma_lb, gamma_ub) if gamma is None else gamma
                }
            )
        else:
            raise ValueError(f'Unknown embedding "{embedding}"!')

        prior_hps = [
            (
                'theta_means',
                theta_means,
                theta_means_lb,
                theta_means_ub
            ),
            (
                'theta_sigmas',
                theta_sigmas,
                theta_sigmas_lb,
                theta_sigmas_ub
            ),
            (
                'theta_bias_means',
                theta_bias_means,
                theta_bias_means_lb,
                theta_bias_means_ub
            ),
            (
                'theta_bias_means_low',
                theta_bias_means_low,
                theta_bias_means_low_lb,
                theta_bias_means_low_ub
            ),
            (
                'theta_bias_means_high',
                theta_bias_means_high,
                theta_bias_means_high_lb,
                theta_bias_means_high_ub
            ),
            (
                'theta_bias_sigmas',
                theta_bias_sigmas,
                theta_bias_sigmas_lb,
                theta_bias_sigmas_ub
            ),
            (
                'sigmas_log_means',
                sigmas_log_means,
                sigmas_log_means_lb,
                sigmas_log_means_ub
            ),
            (
                'sigmas_log_means_low',
                sigmas_log_means_low,
                sigmas_log_means_low_lb,
                sigmas_log_means_low_ub,
            ),
            (
                'sigmas_log_means_high',
                sigmas_log_means_high,
                sigmas_log_means_high_lb,
                sigmas_log_means_high_ub,
            ),
            (
                'sigmas_log_sigmas',
                sigmas_log_sigmas,
                sigmas_log_sigmas_lb,
                sigmas_log_sigmas_ub
            ),
            (
                'sigmas_log_bias_means',
                sigmas_log_bias_means,
                sigmas_log_bias_means_lb,
                sigmas_log_bias_means_ub
            ),
            (
                'sigmas_log_bias_sigmas',
                sigmas_log_bias_sigmas,
                sigmas_log_bias_sigmas_lb,
                sigmas_log_bias_sigmas_ub
            ),
            (
                'alphas_coef_means',
                alphas_coef_means,
                alphas_coef_means_lb,
                alphas_coef_means_ub
            ),
            (
                'alphas_coef_sigmas',
                alphas_coef_sigmas,
                alphas_coef_sigmas_lb,
                alphas_coef_sigmas_ub
            ),
            (
                'alphas_coef_bias_means',
                alphas_coef_bias_means,
                alphas_coef_bias_means_lb,
                alphas_coef_bias_means_ub
            ),
            (
                'alphas_coef_bias_sigmas',
                alphas_coef_bias_sigmas,
                alphas_coef_bias_sigmas_lb,
                alphas_coef_bias_sigmas_ub
            )
        ]

        for var_name, var, var_lb, var_ub in prior_hps:
            if var is not None:
                # if explicitly assigned, considers it as a constant
                hyperparameter_space[var_name] = var
            elif var_lb is not None and var_ub is not None:
                # if the variable is not assigned, but upper and lower variables are provided, use uniform dist
                hyperparameter_space[var_name] = rt.uniform(var_lb, var_ub)
            else:
                # if none is provided fallbacks on the class default value (do nothing here)
                pass

        return hyperparameter_space, static_kwargs

    @classmethod
    def get_hyperparameter_space(cls, **kwargs) -> dict:
        hyperparameter_space, static_kwargs = cls._get_hyperparameter_space(**kwargs)
        hyperparameter_space.update(static_kwargs)

        return hyperparameter_space

    @property
    def M(self):
        return self._n_experts

    @property
    def P(self):
        return self._n_features

    @property
    def Q(self):
        return self._dim_embedding

    @property
    def theta_vars(self):
        return [f'thetas[{i},{j}]' for i, j in product(range(1, self.M + 1), range(1, self.P + 1))]

    @property
    def sigma_vars(self):
        return [f'sigmas[{i}]' for i in range(1, self.M + 1)]

    @property
    def alphas_coef_vars(self):
        return [f'alphas_coef[{i},{j}]' for i, j in product(range(1, self.M + 1), range(1, self.Q + 1))]

    @property
    def samples(self) -> pd.DataFrame:
        return self._samples.draws_pd() if not self._variational else self._samples.variational_sample_pd.copy()

    @property
    def log_likelihood(self) -> np.ndarray:
        return self.samples.filter(regex='^log_lik').to_numpy()

    @property
    def _test_log_likelihood(self) -> np.ndarray:
        # BEWARE: do not use this when test data has not been provide (optimistic estimates)
        return self.samples.filter(regex='^log_lik_test').to_numpy()

    @property
    def posterior_samples(self) -> pd.DataFrame:
        return self._posterior_samples.copy()

    @property
    def inference_data(self) -> pd.DataFrame:
        return self._inference_data.to_dataframe()

    @property
    def waic(self) -> float:
        return self._waic.elpd_waic

    @property
    def loo(self) -> float:
        return self._loo.elpd_loo

    @property
    def waic_se(self) -> float:
        return self._waic.se

    @property
    def loo_se(self) -> float:
        return self._loo.se

    @property
    def p_waic(self) -> float:
        return self._waic.p_waic

    @property
    def p_loo(self) -> float:
        return self._loo.p_loo

    # TODO: cache at fitting time
    @property
    def _lppd_i(self):
        return logsumexp(self._test_log_likelihood - np.log(self._test_log_likelihood.shape[0]), axis=0)

    @property
    def lppd(self) -> float:
        return np.sum(self._lppd_i)

    @property
    def lppd_se(self) -> float:
        return np.sqrt(self._test_log_likelihood.shape[1]) * np.std(self._lppd_i)

    @property
    def complexity(self) -> int:
        return 0

    @property
    def divergences(self) -> int:
        return int(self._divergences.sum()) if self._divergences is not None else None

    @property
    def max_treedepths(self) -> int:
        return int(self._max_treedepths.sum()) if self._max_treedepths is not None else None

    @property
    def bfmi(self) -> float:
        return self._bfmi

    @property
    def ess(self) -> float:
        return float(min(list(self._ess.values())))

    @property
    def rhat(self) -> float:
        return float(max(list(self._rhat.values())))

    @property
    def mcse(self) -> float:
        return float(max(list(self._mcse.values())))

    @property
    def fit_time(self) -> float:
        return self._fit_time

    @property
    def init_time(self) -> float:
        return self._init_time

    @property
    def stats(self) -> dict:
        return {
            # primary performance metric
            'loo': self.loo,
            # MCMC diagnostics
            'divergences': self.divergences,
            'bfmi': self.bfmi,
            'rhat': self.rhat,
            'ess': self.ess,
            'mcse': self.mcse,
            'max_treedepths': self.max_treedepths,
            # (other) performance metrics
            'loo_se': self.loo_se,
            'p_loo': self.p_loo,
            'lppd': self.lppd,
            'lppd_se': self.lppd_se,
            'waic': self.waic,
            'waic_se': self.waic_se,
            'p_waic': self.p_waic,
            # structural information
            'M': self.M,
            'P': self.P,
            'Q': self.Q,
            'complexity': self.complexity,
            # fitting times
            'fit_time': self.fit_time,
            'init_time': self.init_time,
            # additional (var-specific) diagnostics
            **{f'ess.{var}': float(value) for var, value in self._ess.items()},
            **{f'rhat.{var}': float(value) for var, value in self._rhat.items()},
            **{f'mcse.{var}': float(value) for var, value in self._mcse.items()},
        }

    def _prepare_prior_hps(self):
        hps = {}
        for hp_name, (hp_value, hp_bias_value) in self._prior_hps.items():
            # for each parameter check provided format/shape and copy it to parameters to be provided to the _fit()
            if hp_name in self._prior_vector_hps:
                assert hasattr(self, self._prior_vector_hps[hp_name]), \
                    f'Unknown dimension for vector hyperparameter "{hp_name}": "{self._prior_vector_hps[hp_name]}"!'
                hp_dim = getattr(self, self._prior_vector_hps[hp_name])

                if np.isscalar(hp_value):
                    res = [hp_value] * hp_dim
                elif hp_value.ndim == 1 or (hp_value.ndim == 2 and hp_value.shape[1] == 1):
                    assert hp_value.shape[0] == hp_dim, \
                        f'Incorrect prior specification ({hp_name}.shape[0] != {hp_dim})'
                    res = hp_value.ravel().tolist()
                else:
                    raise RuntimeError(f'Inconsistent prior specification format ({hp_name}.ndim > 2)')
            elif hp_name in self._prior_matrix_hps:
                assert all(hasattr(self, dim_name) for dim_name in self._prior_matrix_hps[hp_name]), \
                    f'Unknown dimensions for matrix hyperparameter "{hp_name}"!'
                hp_dim0 = getattr(self, self._prior_matrix_hps[hp_name][0])
                hp_dim1 = getattr(self, self._prior_matrix_hps[hp_name][1])
                if np.isscalar(hp_value):
                    res = [[hp_value] * hp_dim1] * hp_dim0
                elif hp_value.ndim == 1 or (hp_value.ndim == 2 and hp_value.shape[1] == 1):
                    # copy across features (i.e., columns)
                    res = np.repeat(hp_value.reshape((hp_dim0, 1)), hp_dim1, axis=1).tolist()
                elif hp_value.ndim == 2:
                    # keep as-is (just copy)
                    res = hp_value.reshape((hp_dim0, hp_dim1)).tolist()
                else:
                    raise RuntimeError(f'Inconsistent prior specification format ({hp_name}.ndim > 2)')
            else:
                raise RuntimeError('An unexpected error occurred!')

            # filling in the additional specification (i.e., bias coefs, if provided)
            if hp_bias_value is not None:
                if hp_name in self._prior_vector_hps:
                    assert np.isscalar(hp_bias_value), \
                        'For a vector-valued prior hyperparameter, you must provide a scalar value for the bias!'
                    res = np.array(res)
                    res[0] = hp_bias_value
                    res = res.tolist()
                elif hp_name in self._prior_matrix_hps:
                    assert np.isscalar(hp_bias_value) or hp_bias_value.ndim == 1 or (
                        hp_bias_value.ndim == 2 and hp_bias_value.shape[1] == 1
                    ), 'For a matrix-valued prior hyperparameter, you must provide either a scalar or a vector!'
                    res = np.array(res)
                    if np.isscalar(hp_bias_value) or hp_bias_value.ndim == 1:
                        res[:, 0] = hp_bias_value
                    else:
                        res[:, 0] = hp_bias_value.ravel()
                    res = res.tolist()

            hps[hp_name] = res

        return hps

    def _prepare_features(self, X: np.ndarray, fit: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if self._feature_symmetries is not None:
            x_sym = X.copy()
            x_sym[:, self._feature_symmetries] = np.abs(x_sym[:, self._feature_symmetries])
        else:
            x_sym = X

        # data preprocessing
        x = self.feature_transformer.fit_transform(x_sym) if fit else self.feature_transformer.transform(x_sym)

        # embedding the feature expansion
        phi_x = self.phi.fit_transform(x_sym) if fit else self.phi.transform(x_sym)
        if self._fit_gating_intercept:
            phi_x = np.concatenate([np.ones((phi_x.shape[0], 1)), phi_x], axis=1)

        return x, phi_x

    def _prepare_data(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_test: np.ndarray = None,
            y_test: np.ndarray = None,
    ):
        assert ((X_test is not None) and (y_test is not None)) ^ ((X_test is None) and (y_test is None)), \
            'Either both X_test and y_test must be provided or none!'
        x, phi_x = self._prepare_features(X_train, fit=True)
        N, P = x.shape
        Q = phi_x.shape[1]

        if X_test is not None:
            # computing the log likelihood on a test dataset
            assert X_train.shape[1] == X_test.shape[1], 'Inconsistent data!'
            v, phi_v = self._prepare_features(X_test)
            w = y_test.copy()
            T = v.shape[0]
        else:
            # computing the log likelihood on the training dataset (use performance measures at your own risk!)
            v = x.copy()
            w = y_train.copy()
            phi_v = phi_x.copy()
            T = N

        # prepare dimensions
        self._n_datapoints = N
        self._n_features = P
        self._dim_embedding = Q

        # constructing data object
        data = self._prepare_prior_hps()
        data.update(
            {
                'N': self._n_datapoints,
                'M': self._n_experts,
                'P': self._n_features,
                'Q': self._dim_embedding,
                'T': T,
                'x': x.tolist(),
                'phi_x': phi_x.tolist(),
                'y': y_train.tolist(),
                'v': v.tolist(),
                'phi_v': phi_v.tolist(),
                'w': w.tolist()
            }
        )
        return data

    def fit(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_test: np.ndarray = None,
            y_test: np.ndarray = None,
            num_chains: int = 1,
            posterior_samples: int = 1000,
            thinning: int = 1,
            seed: int = 42,
            **kwargs
    ):
        # input checks
        assert X_train.ndim == 2, f'Incorrect feature matrix format (ndim == {X_train.ndim} < 2)!'
        assert y_train.ndim == 1 or y_train.shape[1] == 1, 'Current implementation only supports scalar targets!'
        assert X_train.shape[0] == y_train.shape[0], 'Inconsistent number of samples!'

        # prepare prior hyperparameters
        # TODO: separate evaluation of LOO on train and generate stuff on test
        self._data = self._prepare_data(X_train, y_train, X_test=X_test, y_test=y_test)
        self.sample_posterior(
            num_chains=num_chains,
            posterior_samples=posterior_samples,
            thinning=thinning,
            seed=seed,
            **kwargs
        )

    def summary(self):
        if not self._variational:
            print(self._samples.diagnose())
        print(self._waic)
        print(self._loo)

    def diagnose(self):
        if not self._quiet:
            self.summary()
        self._divergences = self._samples.divergences if hasattr(self._samples, 'divergences') else None
        self._max_treedepths = self._samples.max_treedepths if hasattr(self._samples, 'max_treedepths') else None
        self._bfmi = np.array(bfmi(self._inference_data)).min()

        # TODO: the models should always be run parallely https://groups.google.com/g/stan-users/c/l68MtxCr7OA
        # extracting summaries for relevant parameters
        self._ess: xarray.Dataset = ess(self._inference_data)
        self._ess = {var: np.min(np.array(self._ess[var])) for var in self._diagnostics_vars[self._formulation]}
        self._rhat: xarray.Dataset = rhat(self._inference_data)
        self._rhat = {var: np.max(np.array(self._rhat[var])) for var in self._diagnostics_vars[self._formulation]}
        self._mcse: xarray.Dataset = mcse(self._inference_data)
        self._mcse = {var: np.max(np.array(self._mcse[var])) for var in self._diagnostics_vars[self._formulation]}

    def _dump_multichain_inits(self, sample: pd.DataFrame, num_chains: int) -> List[str]:
        inits = []
        for i in range(num_chains):
            chain_i_inits = {}
            for var in self._init_vars[self._formulation]:
                var_samples = sample.iloc[i, :].filter(regex=rf'^{var}\[')
                assert len(var_samples) > 0, f'No variables found with name "{var}"!'
                vec_pttrn = rf'^{var}\[\d+]'
                mat_pttrn = rf'^{var}\[(\d+),\d+]'
                if all([re.match(vec_pttrn, ind) is not None for ind in var_samples.index]):
                    # list variables, indexed by a single parenthesised index
                    chain_i_inits[var] = var_samples.values.copy().tolist()
                elif all([re.match(mat_pttrn, ind) is not None for ind in var_samples.index]):
                    # matrix variables, indexed by two indices separated by a comma (must be reshaped)
                    shape_0 = max([int(re.match(mat_pttrn, ind).group(1)) for ind in var_samples.index])
                    chain_i_inits[var] = var_samples.values.copy().reshape((shape_0, -1)).tolist()
                else:
                    raise ValueError(f'Unexpected shape for variable {var}!')
            os.makedirs(os.path.join(self._temp_dir, 'inits'), exist_ok=True)
            with open(os.path.join(self._temp_dir, 'inits', f'chain_{i}_init.json'), 'w') as handle:
                json.dump(chain_i_inits, handle)
            inits.append(os.path.join(self._temp_dir, 'inits', f'chain_{i}_init.json'))

        return inits

    def sample_posterior(
            self,
            num_chains: int = 1,
            posterior_samples: int = 1000,
            drop_internal: bool = True,
            thinning: int = 1,
            seed: int = 42,
            **kwargs
    ) -> pd.DataFrame:
        assert self._data is not None, 'The model has not been trained!'
        assert thinning > 0, f'Thinning value must be greater than 0!'
        np.random.seed(seed)

        # we have to save the data as json
        # dumping the data to file so that it can be used by Stan
        with open(os.path.join(self._temp_dir, 'data.json'), 'w') as handle:
            json.dump(self._data, handle)

        # invalidates previous posterior and posterior samples (if any)
        self._posterior_samples = None

        t_start = time.time()
        # TODO: divert to a log file instead of devnull
        with open(os.path.join(self._temp_dir, 'inference.log'), 'w') as logfile:
            if self._variational:
                print('Approximating posterior via Variational Inference... ', file=sys.stderr)
                with contextlib.redirect_stderr(logfile) if self._quiet else contextlib.nullcontext():
                    self._samples = self.model.variational(
                        os.path.join(self._temp_dir, 'data.json'),
                        output_samples=posterior_samples,
                        grad_samples=self._variational_grad_samples,
                        elbo_samples=self._variational_elbo_samples,
                        algorithm=self._variational_algorithm,
                        seed=seed,
                        **kwargs
                    )
            else:
                # https://mc-stan.org/cmdstanpy/users-guide/examples/VI%20as%20Sampler%20Inits.html
                # different methods of initialization can be used to speed up convergence
                inits = None
                if self._init_method == 'variational':
                    # variational inference
                    t_start_init = time.time()
                    print('Initializing with variational algorithm... ', file=sys.stderr)
                    with contextlib.redirect_stderr(logfile) if self._quiet else contextlib.nullcontext():
                        variational_fit = self.model.variational(
                            os.path.join(self._temp_dir, 'data.json'),
                            output_samples=None if num_chains == 1 else num_chains,
                            grad_samples=self._variational_grad_samples,
                            elbo_samples=self._variational_elbo_samples,
                            algorithm=self._variational_algorithm,
                            require_converged=False,
                            seed=seed
                        )
                    if num_chains == 1:
                        # starts the chain at the variational estimates of the posterior distribution
                        inits = {
                            var: samples
                            for var, samples in variational_fit.stan_variables().items()
                            if var in self._init_vars[self._formulation]
                        }
                    else:
                        # start each chain from a sample from the approximate variational posterior
                        # -> notice that this requires dumping json files to disk
                        inits = self._dump_multichain_inits(variational_fit.variational_sample_pd, num_chains)
                    t_end_init = time.time()
                    self._init_time = t_end_init - t_start_init
                    print(f'initialization terminated ({t_end_init - t_start_init:.3f}s)', file=sys.stderr)
                elif self._init_method == 'pmle':
                    t_start_init = time.time()
                    print('Initializing with bootstrapped P-MLEs... ', file=sys.stderr)
                    bootstrap_jsons = []
                    os.makedirs(os.path.join(self._temp_dir, 'inits'), exist_ok=True)
                    for i in range(num_chains):
                        bootstrap_data_i = deepcopy(self._data)
                        boostrap_idx = np.random.randint(bootstrap_data_i['N'], size=bootstrap_data_i['N'])
                        bootstrap_data_i['x'] = np.array(bootstrap_data_i['x'])[boostrap_idx, :].tolist()
                        bootstrap_data_i['phi_x'] = np.array(bootstrap_data_i['phi_x'])[boostrap_idx, :].tolist()
                        bootstrap_data_i['y'] = np.array(bootstrap_data_i['y'])[boostrap_idx].tolist()

                        with open(os.path.join(self._temp_dir, 'inits', f'bootstrap_data_{i}.json'), 'w') as handle:
                            json.dump(bootstrap_data_i, handle)

                        bootstrap_jsons.append(os.path.join(self._temp_dir, 'inits', f'bootstrap_data_{i}.json'))

                    with multiprocessing.Pool(num_chains) as pool:
                        init_data = pool.starmap(
                            seeded_optimizer,
                            zip(
                                repeat(self.model.optimize),
                                bootstrap_jsons,
                                repeat({'seed': seed})
                            )
                        )

                    # TODO: figure out how to use jacobian=True https://mc-stan.org/cmdstanr/reference/model-method-optimize.html
                    init_data = pd.concat([d.optimized_params_pd for d in init_data], axis=0)
                    inits = self._dump_multichain_inits(init_data, num_chains)
                    init_data.to_csv(os.path.join(self._temp_dir, 'inits', f'bootstrap_inits.csv'))
                    t_end_init = time.time()
                    print(f'initialization terminated ({t_end_init - t_start_init:.3f}s)', file=sys.stderr)

                print('Sampling from posterior distribution... ', file=sys.stderr)
                with contextlib.redirect_stderr(logfile) if self._quiet else contextlib.nullcontext():
                    self._samples = self.model.sample(
                        os.path.join(self._temp_dir, 'data.json'),
                        chains=num_chains,
                        iter_sampling=int(np.ceil(posterior_samples / num_chains)),
                        seed=seed,
                        inits=inits,
                        adapt_init_phase=self.iter_warmup,
                        iter_warmup=self.iter_warmup,
                        max_treedepth=self.max_treedepth,
                        step_size=self.step_size,
                        adapt_delta=self.adapt_delta,
                        **kwargs
                    )

        os.makedirs(os.path.join(self._temp_dir, 'stan_files'), exist_ok=True)
        self._samples.save_csvfiles(os.path.join(self._temp_dir, 'stan_files'))
        self._inference_data = convert_to_inference_data(self._samples.runset.csv_files)

        t_end = time.time()
        self._fit_time = t_end - t_start
        print(f'done ({t_end - t_start:.3f}s)')

        # metrics computed on the training dataset log-likelihoods
        self._waic: ELPDData = waic(self._inference_data, var_name='log_lik')
        self._loo: ELPDData = loo(self._inference_data, var_name='log_lik')

        # diagnostics
        self.diagnose()

        # preparing the outputs
        samples = self._samples.draws_pd() if not self._variational else self._samples.variational_sample_pd.copy()

        if thinning > 1:
            # thinning can help reduce autocorrelation in MCMC samples
            samples = samples.iloc[::thinning, :].copy()

        if drop_internal:
            # filtering out lines that contain __ (stan internal variables)
            samples = samples.filter(regex='^((?!__).)*$', axis=1).copy()

        # caching evaluation of the posterior samples
        self._posterior_samples = samples.copy()

        return samples

    def set_posterior_samples(self, samples: pd.DataFrame):
        warnings.warn('Setting user-provided posterior samples...')
        self._posterior_samples = samples.copy()

    # TODO: add support for quantity generation via STAN
    def _generate_samples(
            self,
            x: np.ndarray,
            phi_x: np.ndarray,
            predictive_samples: int = None,
            evaluate_sequentially: bool = False,
            worker_initializer: callable = None,
            sampler_worker: callable = None,
            covariate_sampler: callable = None,
            retall: bool = False,
            seed: int = 42,
            **shared_variables: np.ndarray
    ):
        # sanity checks
        assert x.shape[0] == phi_x.shape[0], 'Inconsistent data!'
        n_samples = x.shape[0]

        # actual sampling
        np.random.seed(seed)
        t_start = time.time()
        if not evaluate_sequentially and self._sampling_processes > 1:
            # parallel evaluation
            # -> use this method if the X contains thousands of samples, as the overhead of copying the posterior
            #    can be high
            if not self._quiet:
                print(
                    f'Sampling from predictive distribution using {self._sampling_processes} processes... ',
                    file=sys.stderr, end=''
                )

            # copying the samples to shared memory
            # [https://research.wmz.ninja/articles/2018/03/on-sharing-large-arrays-when-using-pythons-multiprocessing.html]
            shared_arrays = []
            for array_name, array in shared_variables.items():
                # preparing the shared array
                raw_array = multiprocessing.RawArray('d', array.size)

                # wrapping raw_array as an numpy array so we can easily manipulate its data.
                raw_array_np = np.frombuffer(raw_array).reshape(array.shape)

                # copying data to our shared array.
                np.copyto(raw_array_np, array)

                # storing in the shared_arrays list (for worker initialization)
                shared_arrays.extend([raw_array, array.shape])

            # dispatching a pool of workers to execute sampling on each covariates x independently
            with multiprocessing.Pool(
                    self._sampling_processes,
                    initializer=worker_initializer,
                    initargs=shared_arrays
            ) as pool:
                results = pool.starmap(
                    sampler_worker,
                    [(*local_args, predictive_samples, seed) for local_args in zip(x, phi_x)]
                )
        else:
            # sequential evaluation
            if not self._quiet:
                progress_bar = tqdm(
                    enumerate(zip(x, phi_x)),
                    total=n_samples,
                    file=sys.stderr,
                    desc='Sampling from predictive distribution sequentially'
                )
            else:
                progress_bar = enumerate(zip(x, phi_x))
            results = []
            for row in progress_bar:
                # iterating through the rows of X
                ret_vals = covariate_sampler(
                    *row, predictive_samples, **shared_variables, seed=seed
                )
                results.append(ret_vals)
        t_end = time.time()
        if not self._quiet:
            print(f'done ({t_end - t_start:.3f}s)', file=sys.stderr)

        return results

    @abstractmethod
    def _unpack_posterior_samples(self, n_samp: int) -> Dict[str, np.ndarray]:
        thetas_samples = self._posterior_samples[
            self.theta_vars
        ].to_numpy().reshape((n_samp, self.M, self.P))
        sigmas_samples = self._posterior_samples[
            self.sigma_vars
        ].to_numpy().reshape((n_samp, self.M))
        alphas_coef_samples = self._posterior_samples[
            self.alphas_coef_vars
        ].to_numpy().reshape((n_samp, self.M, self.Q))

        return {
            'thetas_samples': thetas_samples,
            'sigmas_samples': sigmas_samples,
            'alphas_coef_samples': alphas_coef_samples
        }

    # TODO: add option to bypass sampling by providing a previous sampling
    # TODO: use generated_quantities to craft a sample from the posterior
    def predict(
            self,
            X: np.ndarray,
            num_chains: int = 1,
            predictive_samples: int = None,
            posterior_samples: int = None,
            drop_internal: bool = True,
            use_cached: bool = True,
            retall: bool = False,
            evaluate_sequentially: bool = False,
            variational_grad_samples: int = 10,
            variational_elbo_samples: int = 100,
            thinning: int = 1,
            seed: int = 42,
            **kwargs
    ):
        """Samples from the posterior predictive distribution."""
        np.random.seed(seed)

        # feature construction
        x, phi_x = self._prepare_features(X)

        # 1. collecting posterior samples to be used
        if self._posterior_samples is not None and use_cached:
            # using posterior samples to speed up computations
            pass
        else:
            # forces re-evaluation of posterior samples
            assert posterior_samples is not None, 'The number of posterior samples to compute must be specified!'
            self._posterior_samples = self.sample_posterior(
                num_chains=num_chains,
                posterior_samples=posterior_samples,
                variational_grad_samples=variational_grad_samples,
                variational_elbo_samples=variational_elbo_samples,
                drop_internal=drop_internal,
                thinning=thinning,
                seed=seed,
                **kwargs
            )

        n_samp = self._posterior_samples.shape[0]
        if posterior_samples is not None and num_chains * posterior_samples != n_samp:
            warnings.warn(
                f'Cached posterior samples {n_samp} '
                f'differ from requested {num_chains * posterior_samples}; '
                'consider passing use_cached=False to force recomputation...'
            )
        if predictive_samples is not None and n_samp != predictive_samples:
            warnings.warn(
                f'Requested predictive samples {predictive_samples} '
                f'differ from available posterior samples {n_samp}; '
                'consider passing use_cached=False to force recomputation...'
            )

        # 2. launch subroutine
        return self._generate_samples(
            x, phi_x,
            predictive_samples=n_samp if predictive_samples is None else predictive_samples,
            retall=retall,
            evaluate_sequentially=evaluate_sequentially,
            seed=seed,
            **self._unpack_posterior_samples(n_samp)
        )
