import numpy as np

from src.models.cocoafuse.sampling import generate_sample


# TODO: also return hidden variables
def sample_at_covariates(
        x: np.ndarray,
        phi_x: np.ndarray,
        predictive_samples: int,
        sigmas_samples: np.ndarray,
        thetas_samples: np.ndarray,
        alphas_coef_samples: np.ndarray,
        betas_coef_samples: np.ndarray,
        gammas_coef_samples: np.ndarray,
        seed: int = 42,
):
    # seeding
    np.random.seed(seed)
    seeds = np.random.randint(0, 100000, size=predictive_samples)

    # unpacking the number of samples to draw
    posterior_samples = len(sigmas_samples)
    predictive_samples = posterior_samples if predictive_samples is None else predictive_samples

    # return quantities
    samples = np.zeros((predictive_samples, ))
    alphas = np.zeros((predictive_samples, sigmas_samples.shape[1]))
    zetas = np.zeros((predictive_samples, ))
    betas = np.zeros((predictive_samples, ))
    gammas = np.zeros((predictive_samples, sigmas_samples.shape[1]))

    # sequential draws (reusing the posterior samples if needed)
    for i in range(predictive_samples):
        s, alpha, z, beta, gamma = generate_sample(
            x,
            phi_x,
            sigmas_samples[i % posterior_samples, :],
            thetas_samples[i % posterior_samples, :, :],
            alphas_coef_samples[i % posterior_samples, :, :],
            betas_coef_samples[i % posterior_samples, :],
            gammas_coef_samples[i % posterior_samples, :, :],
            seed=seeds[i]
        )
        samples[i] = s
        alphas[i, :] = alpha
        zetas[i] = z
        betas[i] = beta
        gammas[i, :] = gamma

    return samples, alphas, zetas, betas, gammas
