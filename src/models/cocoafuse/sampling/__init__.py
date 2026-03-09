import warnings

import numpy as np
from scipy.special import softmax, expit


def generate_sample(
        x: np.ndarray,
        phi_x: np.ndarray,
        sigmas: np.ndarray,
        thetas: np.ndarray,
        alphas_coef: np.ndarray,
        betas_coef: np.ndarray,
        gammas_coef: np.ndarray,
        seed: int = 42,
):
    # load the setup
    np.random.seed(seed)
    M = sigmas.shape[0]

    # run through the generation process
    alphas = softmax(np.dot(alphas_coef, phi_x))
    gammas = softmax(np.dot(gammas_coef, phi_x))

    # top-level gating (competitive vs. collaborative behaviour)
    beta = expit(np.dot(betas_coef, phi_x))
    competition = np.random.binomial(1, p=beta)

    # sampling
    if competition:
        # competitive behaviour
        z = np.random.choice(range(M), 1, p=alphas)
        y_pred = np.random.normal(np.dot(thetas[z, :], x), sigmas[z])
    else:
        # collaborative behaviour - we add a fictitious new class to the z variable
        z = M + 1
        y_pred = np.random.normal(
            np.dot(gammas, np.dot(thetas, x)),        # combination of means and coefs
            np.sqrt(np.dot(gammas, np.square(sigmas)))      # combination of variances
        )
    return y_pred, alphas, z, beta, gammas
