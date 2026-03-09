import numpy as np


tau: float = 3.0
sigma: float = 0.25
mu1: float = 3.0
mu2: float = -3.0


def prob_z_given_x(
        x
):
    return 1.0 / (1.0 + np.exp(- tau * x))
