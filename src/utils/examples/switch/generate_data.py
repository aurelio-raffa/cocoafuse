import numpy as np

from src.utils.examples.switch import prob_z_given_x, sigma, mu1, mu2


def generate_data(
        n: int,
        x_min: float = -3.0,
        x_max: float = 3.0,
        seed: int = 42
):
    np.random.seed(seed)

    # x distribution
    x = np.random.uniform(x_min, x_max, (n,))

    # individual process generation
    y1 = np.random.normal(mu1, sigma, (n,))
    y2 = np.random.normal(mu2, sigma, (n,))

    # combination of the processes (switching)
    z = np.random.binomial(1, prob_z_given_x(x))
    mix = np.concatenate([z.reshape(-1, 1), 1.0 - z.reshape(-1, 1)], axis=1)
    return x, y1 * z + y2 * (1 - z), mix
