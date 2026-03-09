import warnings

import numpy as np

from scipy.special import softmax


def generate_sample(
        x: np.ndarray,
        phi_x: np.ndarray,
        sigmas: np.ndarray,
        thetas: np.ndarray,
        alphas_coef: np.ndarray,
        seed: int = 42,
):
    # load the setup
    np.random.seed(seed)
    M = sigmas.shape[0]

    # run through the generation process
    alphas = softmax(np.dot(alphas_coef, phi_x))

    # sampling
    z = np.random.choice(range(M), 1, p=alphas)
    y_pred = np.random.normal(np.dot(thetas[z, :], x), sigmas[z])
    return y_pred, alphas, z
