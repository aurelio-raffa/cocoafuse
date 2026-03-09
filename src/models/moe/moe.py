import multiprocessing
import warnings

import numpy as np

from typing import Union, Dict, Tuple
from cmdstanpy import CmdStanModel as StanModel

from src.models import CombinerModel
from src.models.moe import homoschedastic_formulation, heteroschedastic_formulation
from src.models.moe.sampling.sequential import sample_at_covariates
from src.models.moe.sampling.parallel import initialize_workers, sampling_worker


class MoE(CombinerModel):
    """Bayesian Competitive implementation of Mixture of Experts (MoE)"""
    # we specify the shapes that these parameters must have (the actual dimensions are going to be inferred at runtime)
    _prior_vector_hps: Dict[str, str] = {
        'sigmas_log_means': 'M',
        'sigmas_log_sigmas': 'M',
        'alpha_b_coef_means': 'Q',
        'alpha_b_coef_sigmas': 'Q',
    }
    _prior_matrix_hps: Dict[str, tuple] = {
        'theta_means': ('M', 'P'),
        'theta_sigmas': ('M', 'P'),
        'alphas_coef_means': ('M', 'Q'),
        'alphas_coef_sigmas': ('M', 'Q')
    }
    _init_vars: Dict[str, tuple] = {
        'heteroschedastic': (
            'thetas',
            'sigmas',
            'alphas_raw_coef',
        ),
        'homoschedastic': (
            'thetas_coef',
            'thetas_bias',
            'sigmas',
            'alphas_raw_coef',
        )
    }
    _diagnostics_vars: Dict[str, tuple] = {
        'heteroschedastic': (
            'thetas',
            'sigmas',
            'alphas_raw_coef',
        ),
        'homoschedastic': (
            'thetas_coef',
            'thetas_bias',
            'sigmas',
            'alphas_raw_coef',
        )
    }

    def __init__(
            self,
            # model options
            n_experts: int = 3,
            formulation: str = 'heteroschedastic',
            # stan options
            sampling_processes: int = multiprocessing.cpu_count(),
            stan_threads: bool = True,
            stan_opencl: bool = False,
            **kwargs
    ):
        assert formulation in ['heteroschedastic', 'homoschedastic']
        super().__init__(
            n_experts,
            stan_path=heteroschedastic_formulation if formulation == 'heteroschedastic' else homoschedastic_formulation,
            sampling_processes=sampling_processes,
            **kwargs
        )
        if formulation == 'homoschedastic' and not self._fit_expert_intercept:
            warnings.warn(
                'Using the "homoschedastic" formulation without fitting the expert intercept '
                'may lead to unpredictable results!',
                category=RuntimeWarning
            )
        self._formulation = formulation

        self.model = StanModel(
            stan_file=self._stan_path,
            cpp_options={
                "STAN_THREADS": stan_threads,
                "STAN_OPENCL": stan_opencl
            }
        )

    @property
    def complexity(self) -> int:
        return self.M * (self.P + self.Q)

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

        if retall:
            return prediction_samples, alpha_samples, zeta_samples
        else:
            return prediction_samples

    def _unpack_posterior_samples(self, n_samp: int) -> Dict[str, np.ndarray]:
        return super()._unpack_posterior_samples(n_samp)
