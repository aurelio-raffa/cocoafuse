import json
import os

import numpy as np

from fire import Fire
from matplotlib import pyplot as plt

from __init__ import root_path
from src.utils.examples.mpg.load_data import load_data as load_mpg
from src.utils.examples.pick_and_place.load_data import load_data as load_pick_and_place
from src.utils.examples.abalone.load_data import load_data as load_abalone
from src.utils.examples.ccpp.load_data import load_data as load_ccpp
from src.utils.examples.wind_turbine.load_data import load_data as load_wind_turbine
from src.utils.examples.motorcycle.load_data import load_data as load_motorcycle
from src.utils.io.ucra import ucra_examples, load_ucra


def load(
        output_path: str,
        example: str,
        seed: int = 42,
        **kwargs
):
    # setup
    np.random.seed(seed)
    assert example in [
        'mpg', 'pick_and_place', 'abalone', 'ccpp', 'wind_turbine', 'motorcycle'
    ] or example in ucra_examples, \
        f'Unknown example: {example}!'

    if example == 'mpg':
        # data loading
        train_data, test_data = load_mpg(seed=seed, **kwargs)

        # saving data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='model')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='model')
    elif example == 'pick_and_place':
        train_data, test_data, var_scales = load_pick_and_place(**kwargs)

        # saving data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='t')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='t')
        with open(os.path.join(root_path, output_path, f'var_scales.json'), 'w') as handle:
            json.dump(var_scales, handle)
    elif example == 'abalone':
        train_data, test_data = load_abalone(**kwargs)

        # saving data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='record')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='record')
    elif example == 'ccpp':
        train_data, test_data = load_ccpp(**kwargs)

        # saving data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='record')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='record')
    elif example == 'wind_turbine':
        train_data, test_data = load_wind_turbine(**kwargs)

        # saving data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='record')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='record')
    elif example == 'motorcycle':
        train_data, test_data, fig = load_motorcycle(**kwargs)

        # saving data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='record')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='record')

        fig.savefig(
            os.path.join(
                root_path,
                output_path,
                f'{example}_plot.pdf'
            ),
            format="pdf",
            bbox_inches="tight"
        )
        plt.close(fig)
    elif example in ucra_examples:
        train_data, test_data, fig = load_ucra(example=example, seed=seed, **kwargs)

        # saving plot and data
        train_data.to_csv(os.path.join(root_path, output_path, f'train_data.csv'), index_label='record')
        test_data.to_csv(os.path.join(root_path, output_path, f'test_data.csv'), index_label='record')

        fig.savefig(
            os.path.join(
                root_path,
                output_path,
                f'{example}_plot.pdf'
            ),
            format="pdf",
            bbox_inches="tight"
        )
        plt.close(fig)


if __name__ == '__main__':
    Fire(load)
