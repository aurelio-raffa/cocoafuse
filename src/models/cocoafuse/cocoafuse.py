import multiprocessing
import warnings
from itertools import product

import numpy as np

from typing import Union, Dict, Tuple
from cmdstanpy import CmdStanModel as StanModel
from ray import tune as rt

from src.models import CombinerModel
from src.models.cocoafuse import (
    sharing_homoschedastic_formulation, 
    sharing_heteroschedastic_formulation,
    no_sharing_homoschedastic_formulation, 
    no_sharing_heteroschedastic_formulation
)
from src.models.cocoafuse.sampling.sequential import sample_at_covariates
from src.models.cocoafuse.sampling.parallel import initialize_workers, sampling_worker


class CoCoAFusE(CombinerModel):
    _prior_vector_hps: Dict[str, str] = {
        'sigmas_log_means': 'M',
        'sigmas_log_sigmas': 'M',
        'betas_coef_means': 'Q',
        'betas_coef_sigmas': 'Q',
    }
    _prior_matrix_hps: Dict[str, tuple] = {
        'theta_means': ('M', 'P'),
        'theta_sigmas': ('M', 'P'),
        'alphas_coef_means': ('M', 'Q'),
        'alphas_coef_sigmas': ('M', 'Q'),
        'gammas_coef_means': ('M', 'Q'),
        'gammas_coef_sigmas': ('M', 'Q')
    }
    _init_vars: Dict[str, tuple] = {
        'sharing.heteroschedastic': (
            'thetas',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef'
        ),
        'sharing.homoschedastic': (
            'thetas_coef',
            'thetas_bias',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef'
        ),
        'no_sharing.heteroschedastic': (
            'thetas',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef',
            'gammas_raw_coef'
        ),
        'no_sharing.homoschedastic': (
            'thetas_coef',
            'thetas_bias',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef',
            'gammas_raw_coef'
        )
    }
    _diagnostics_vars: Dict[str, tuple] = {
        'sharing.heteroschedastic': (
            'thetas',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef'
        ),
        'sharing.homoschedastic': (
            'thetas_coef',
            'thetas_bias',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef'
        ),
        'no_sharing.heteroschedastic': (
            'thetas',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef',
            'gammas_raw_coef'
        ),
        'no_sharing.homoschedastic': (
            'thetas_coef',
            'thetas_bias',
            'sigmas',
            'betas_coef',
            'alphas_raw_coef',
            'gammas_raw_coef'
        )
    }

    def __init__(
            self,
            # model options
            n_experts: int = 3,
            formulation: str = 'heteroschedastic',
            sharing: bool = True,
            # prior hyperparameters
            betas_coef_means: Union[float, np.ndarray] = 0.0,
            betas_coef_sigmas: Union[float, np.ndarray] = 1.0,
            betas_coef_bias_means: Union[float, np.ndarray, list, str] = None,
            betas_coef_bias_sigmas: Union[float, np.ndarray, list, str] = None,
            gammas_coef_means: Union[float, np.ndarray] = 0.0,
            gammas_coef_sigmas: Union[float, np.ndarray] = 1.0,
            gammas_coef_bias_means: Union[float, np.ndarray] = None,
            gammas_coef_bias_sigmas: Union[float, np.ndarray] = None,
            # stan options
            sampling_processes: int = multiprocessing.cpu_count(),
            stan_threads: bool = True,
            stan_opencl: bool = False,
            **kwargs
    ):
        assert formulation in ['heteroschedastic', 'homoschedastic']
        
        if sharing and formulation == 'heteroschedastic':
            stan_path = sharing_heteroschedastic_formulation
        elif sharing and formulation == 'homoschedastic':
            stan_path = sharing_homoschedastic_formulation
        elif not sharing and formulation == 'heteroschedastic':
            stan_path = no_sharing_heteroschedastic_formulation
        elif not sharing and formulation == 'homoschedastic':
            stan_path = no_sharing_homoschedastic_formulation
        else:
            raise ValueError('Unexpected error in formulation assignment!')
        
        super().__init__(
            n_experts,
            stan_path=stan_path,
            sampling_processes=sampling_processes,
            **kwargs
        )

        if not sharing:
            warnings.warn(
                'Non-sharing is an experimental feature, use at your own risk!',
                category=RuntimeWarning
            )
        if formulation == 'homoschedastic' and not self._fit_expert_intercept:
            warnings.warn(
                'Using the "homoschedastic" formulation without fitting the expert intercept '
                'may lead to unpredictable results!',
                category=RuntimeWarning
            )
        self._sharing = sharing
        self._formulation = f'{"sharing" if sharing else "no_sharing"}.{formulation}'

        if isinstance(betas_coef_means, str) or isinstance(betas_coef_means, list):
            betas_coef_means = self._str_list_to_array(betas_coef_means, 'betas_coef_means', None)
        if isinstance(betas_coef_sigmas, str) or isinstance(betas_coef_sigmas, list):
            betas_coef_sigmas = self._str_list_to_array(betas_coef_sigmas, 'betas_coef_sigmas', None)

        self._prior_hps.update(
            {
                'betas_coef_means': (betas_coef_means, betas_coef_bias_means),
                'betas_coef_sigmas': (betas_coef_sigmas, betas_coef_bias_sigmas),
                'gammas_coef_means': (gammas_coef_means, gammas_coef_bias_means),
                'gammas_coef_sigmas': (gammas_coef_sigmas, gammas_coef_bias_sigmas)
            }
        )

        self.model = StanModel(
            stan_file=self._stan_path,
            cpp_options={
                "STAN_THREADS": stan_threads,
                "STAN_OPENCL": stan_opencl
            }
        )

    @classmethod
    def _get_hyperparameter_space(
            cls,
            betas_coef_means: float = None,
            betas_coef_means_lb: float = None,
            betas_coef_means_ub: float = None,
            betas_coef_sigmas: float = None,
            betas_coef_sigmas_lb: float = None,
            betas_coef_sigmas_ub: float = None,
            betas_coef_bias_means: float = None,
            betas_coef_bias_means_lb: float = None,
            betas_coef_bias_means_ub: float = None,
            betas_coef_bias_sigmas: float = None,
            betas_coef_bias_sigmas_lb: float = None,
            betas_coef_bias_sigmas_ub: float = None,
            gammas_coef_means: float = None,
            gammas_coef_means_lb: float = None,
            gammas_coef_means_ub: float = None,
            gammas_coef_sigmas: float = None,
            gammas_coef_sigmas_lb: float = None,
            gammas_coef_sigmas_ub: float = None,
            gammas_coef_bias_means: float = None,
            gammas_coef_bias_means_lb: float = None,
            gammas_coef_bias_means_ub: float = None,
            gammas_coef_bias_sigmas: float = None,
            gammas_coef_bias_sigmas_lb: float = None,
            gammas_coef_bias_sigmas_ub: float = None,
            **kwargs
    ):
        hyperparameter_space, static_kwargs = super()._get_hyperparameter_space(**kwargs)
        
        prior_hps = [
            (
                'betas_coef_means',
                betas_coef_means,
                betas_coef_means_lb,
                betas_coef_means_ub
            ),
            (
                'betas_coef_sigmas',
                betas_coef_sigmas,
                betas_coef_sigmas_lb,
                betas_coef_sigmas_ub
            ),
            (
                'betas_coef_bias_means',
                betas_coef_bias_means,
                betas_coef_bias_means_lb,
                betas_coef_bias_means_ub
            ),
            (
                'betas_coef_bias_sigmas',
                betas_coef_bias_sigmas,
                betas_coef_bias_sigmas_lb,
                betas_coef_bias_sigmas_ub
            ),
            (
                'gammas_coef_means',
                gammas_coef_means,
                gammas_coef_means_lb,
                gammas_coef_means_ub
            ),
            (
                'gammas_coef_sigmas',
                gammas_coef_sigmas,
                gammas_coef_sigmas_lb,
                gammas_coef_sigmas_ub
            ),
            (
                'gammas_coef_bias_means',
                gammas_coef_bias_means,
                gammas_coef_bias_means_lb,
                gammas_coef_bias_means_ub
            ),
            (
                'gammas_coef_bias_sigmas',
                gammas_coef_bias_sigmas,
                gammas_coef_bias_sigmas_lb,
                gammas_coef_bias_sigmas_ub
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

    @property
    def complexity(self) -> int:
        if self._sharing:
            return self.M * (self.P + 2 * self.Q)
        else:
            return self.M * (self.P + 3 * self.Q)

    @property
    def betas_coef_vars(self):
        return [f'betas_coef[{i}]' for i in range(1, self.Q + 1)]

    @property
    def gammas_coef_vars(self):
        return [f'gammas_coef[{i},{j}]' for i, j in product(range(1, self.M + 1), range(1, self.Q + 1))]
    
    def _generate_samples(
            self,
            x: np.ndarray,
            phi_x: np.ndarray,
            predictive_samples: int = None,
            evaluate_sequentially: bool = False,
            worker_initializer: callable = initialize_workers,
            sampler_worker: callable = sampling_worker,
            covariate_sampler: callable = sample_at_covariates,
            retall: bool = False,
            seed: int = 42,
            **shared_variables: np.ndarray

    ):
        results = super()._generate_samples(
            x, phi_x,
            predictive_samples=predictive_samples,
            evaluate_sequentially=evaluate_sequentially,
            worker_initializer=worker_initializer,
            sampler_worker=sampler_worker,
            covariate_sampler=covariate_sampler,
            retall=retall,
            seed=seed,
            **shared_variables
        )

        prediction_samples = np.concatenate([r[0].reshape(1, -1) for r in results], axis=0)
        alpha_samples = np.concatenate([np.expand_dims(r[1], 0) for r in results], axis=0)
        zeta_samples = np.concatenate([r[2].reshape(1, -1) for r in results], axis=0)
        beta_samples = np.concatenate([r[3].reshape(1, -1) for r in results], axis=0)
        gamma_samples = np.concatenate([np.expand_dims(r[4], 0) for r in results], axis=0)

        if retall:
            return prediction_samples, alpha_samples, zeta_samples, beta_samples, gamma_samples
        else:
            return prediction_samples

    def _unpack_posterior_samples(self, n_samp: int) -> Dict[str, np.ndarray]:
        posterior_data = super()._unpack_posterior_samples(n_samp)

        betas_coef_vars = self._posterior_samples[self.betas_coef_vars].to_numpy().reshape((n_samp, self.Q))
        posterior_data['betas_coef_samples'] = betas_coef_vars
        if not self._sharing:
            # the gammas are actually used by the model
            gammas_coef_samples = self._posterior_samples[
                self.gammas_coef_vars
            ].to_numpy().reshape((n_samp, self.M, self.Q))
            posterior_data['gammas_coef_samples'] = gammas_coef_samples
        else:
            # the gammas are not really in the likelihood so their values are of no interest
            posterior_data['gammas_coef_samples'] = posterior_data['alphas_coef_samples'].copy()

        return posterior_data
