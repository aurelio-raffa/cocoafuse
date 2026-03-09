import numpy as np

from src.utils.examples.transition import prob_z_given_x, sigma, mu1, mu2, k


def generate_data(
        n: int,
        x_min: float = -3.0,
        x_max: float = 3.0,
        seed: int = 42
):
    np.random.seed(seed)

    # x distribution
    x = np.random.uniform(x_min, x_max, (n,))

    # mixture generation
    mix = np.concatenate(
        [
            np.random.dirichlet((k * prob_z_given_x(x_), k * (1.0 - prob_z_given_x(x_)))).reshape(1, -1)
            for x_ in x.T
        ],
        axis=0
    )
    return x, np.dot(mix, np.array([[mu1, mu2]]).T).ravel() + np.random.normal(0.0, sigma, (n,)), mix
