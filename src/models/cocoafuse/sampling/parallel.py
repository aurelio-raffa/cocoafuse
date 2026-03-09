import numpy as np

from src.models.cocoafuse.sampling.sequential import sample_at_covariates

# A global dictionary storing the variables passed from the initializer.
_shared_dict = {}


def initialize_workers(
    thetas_samples,
    thetas_samples_shape,
    sigmas_samples,
    sigmas_samples_shape,
    alphas_coef_samples,
    alphas_coef_samples_shape,
    betas_coef_samples,
    betas_coef_samples_shape,
    gammas_coef_samples,
    gammas_coef_samples_shape
):
    # Using a dictionary is not strictly necessary. You can also
    # use global variables.
    for name, array, shape in [
        ('thetas_samples', thetas_samples, thetas_samples_shape),
        ('sigmas_samples', sigmas_samples, sigmas_samples_shape),
        ('alphas_coef_samples', alphas_coef_samples, alphas_coef_samples_shape),
        ('betas_coef_samples', betas_coef_samples, betas_coef_samples_shape),
        ('gammas_coef_samples', gammas_coef_samples, gammas_coef_samples_shape)
    ]:
        _shared_dict[name] = array
        _shared_dict[f'{name}_shape'] = shape


def sampling_worker(x: np.ndarray, phi_x: np.ndarray, predictive_samples: int, seed: int = 42):
    thetas_samples = np.frombuffer(
        _shared_dict['thetas_samples']
    ).reshape(
        _shared_dict['thetas_samples_shape']
    )
    sigmas_samples = np.frombuffer(
        _shared_dict['sigmas_samples']
    ).reshape(
        _shared_dict['sigmas_samples_shape']
    )
    alphas_coef_samples = np.frombuffer(
        _shared_dict['alphas_coef_samples']
    ).reshape(
        _shared_dict['alphas_coef_samples_shape']
    )
    betas_coef_samples = np.frombuffer(
        _shared_dict['betas_coef_samples']
    ).reshape(
        _shared_dict['betas_coef_samples_shape']
    )
    gammas_coef_samples = np.frombuffer(
        _shared_dict['gammas_coef_samples']
    ).reshape(
        _shared_dict['gammas_coef_samples_shape']
    )

    return sample_at_covariates(
        x,
        phi_x,
        predictive_samples,
        sigmas_samples=sigmas_samples,
        thetas_samples=thetas_samples,
        alphas_coef_samples=alphas_coef_samples,
        betas_coef_samples=betas_coef_samples,
        gammas_coef_samples=gammas_coef_samples,
        seed=seed
    )
