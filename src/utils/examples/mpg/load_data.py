import os

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src import root_path


def load_data(
        input_path: str = 'data/mpg',
        index: str = 'car_name',
        target: str = 'mpg',
        features: str = 'cylinders\ndisplacement\nhorsepower\nacceleration\nweight',
        test_size: float = 0.5,  # test size
        log_target_transform: bool = False,
        seed: int = 42
):
    np.random.seed(seed)

    # load data
    # 0. mpg:           continuous (target)
    # 1. cylinders:     multi-valued discrete
    # 2. displacement:  continuous
    # 3. horsepower:    continuous
    # 4. weight:        continuous
    # 5. acceleration:  continuous
    # 6. model year:    multi-valued discrete
    # 7. origin:        multi-valued discrete
    # 8. car name:      string (unique for each instance)
    dataset = pd.read_csv(os.path.join(root_path, input_path, 'data.csv'))
    dataset.set_index(index, inplace=True)
    dataset = dataset.loc[:, [target] + features.split('\n')]
    feature_names = [c for c in dataset.columns if c != target]

    # preprocessing (scaling, renaming)
    dataset.loc[:, feature_names] = MinMaxScaler().fit_transform(dataset.loc[:, feature_names].to_numpy())
    if log_target_transform:
        dataset.loc[:, target] = np.log(dataset[target])
    dataset.rename(columns={target: f'y.{target}'}, inplace=True)
    dataset.rename(columns={feat: f'x.{feat}' for feat in feature_names}, inplace=True)

    # splitting data
    training_data, test_data = train_test_split(dataset, test_size=test_size, shuffle=True)

    return training_data, test_data
