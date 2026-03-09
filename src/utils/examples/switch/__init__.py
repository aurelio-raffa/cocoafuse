import numpy as np

from scipy.stats import norm

from src.utils.examples import sigma, mu1, mu2, prob_z_given_x


def cdf_y_given_x(
        y, x
):
    return (
            prob_z_given_x(x) * norm.cdf((y - mu1)/sigma)
            + (1.0 - prob_z_given_x(x)) * norm.cdf((y - mu2)/sigma)
    )
