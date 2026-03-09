import os

import numpy as np
import pandas as pd

from fire import Fire
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

from __init__ import root_path
from src.utils.examples.switch.generate_data import generate_data as generate_switch
from src.utils.examples.transition.generate_data import generate_data as generate_transition
from src.utils.examples import mu1, mu2
from src.utils.plotting.interpolate_colors import interpolate_colors
from src.utils.plotting.palettes import ibm_design_library


def generate(
        output_path: str,
        example: str,
        n: int = 500,
        test_fraction: float = 0.5,
        show_plots: bool = False,
        figsize_x: float = 12,
        figsize_y: float = 5,
        seed: int = 42
):
    # setup
    np.random.seed(seed)
    assert example == 'switch' or example == 'transition', f'Unknown example: {example}!'

    # data generation
    x, y, mix = generate_switch(n, seed=seed) if example == 'switch' else generate_transition(n, seed=seed)
    p1, p2 = mix[:, 0], mix[:, 1]

    # saving data
    df = pd.DataFrame({"x": x.ravel(), "y": y.ravel(), 'p1': p1, 'p2': p2})
    df.to_csv(os.path.join(root_path, output_path, f'data.csv'), index=False)

    train_data, test_data = train_test_split(df, test_size=test_fraction, random_state=seed)
    train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index=False)
    test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index=False)

    # plots
    fig = plt.figure(figsize=(figsize_x, figsize_y))
    plt.scatter(
        x.ravel(), y.ravel(),
        color=interpolate_colors(mix, [ibm_design_library['purple'], ibm_design_library['orange']]),
        label='Data'
    )
    plt.hlines(
        y=mu1, xmin=x.min(), xmax=x.max(), color=ibm_design_library['purple'], label='Process 1', linestyles='--'
    )
    plt.hlines(
        y=mu2, xmin=x.min(), xmax=x.max(), color=ibm_design_library['orange'], label='Process 2', linestyles='--'
    )

    plt.legend()
    ax = plt.gca()
    ax.margins(x=0.0)
    fig.savefig(
        os.path.join(
            root_path,
            output_path,
            f'scatterplot.pdf'
        ),
        format="pdf",
        bbox_inches="tight"
    )

    if show_plots:
        plt.show()

    plt.close(fig)


if __name__ == '__main__':
    Fire(generate)
