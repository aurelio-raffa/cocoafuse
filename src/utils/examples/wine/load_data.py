import os

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src import root_path





def load_data(
        input_path: str = 'data/wine',
        target: str = 'quality',
        features: str = 'fixed acidity\nvolatile acidity\ncitric acid\nresidual sugar\nchlorides\nfree sulfur dioxide\ntotal sulfur dioxide\ndensity\npH\nsulphates\nalcohol',
        test_size: float = 0.5,  # test size
        seed: int = 42
):
    np.random.seed(seed)

    # load data
    dataset = pd.read_csv(os.path.join(root_path, input_path, 'winequality-red.csv'), sep=';')
    feature_names = features.split('\n')

    print(dataset)
    #
    # dataset[target] = np.log(dataset[target])
    # dataset.loc[:, 'length'] = np.power(dataset.loc[:, 'length'].to_numpy(), 1 / 2)
    # dataset.loc[:, 'whole_weight'] = np.power(dataset.loc[:, 'whole_weight'].to_numpy(), 1 / 3)
    # dataset.loc[:, 'shell_weight'] = np.power(dataset.loc[:, 'shell_weight'].to_numpy(), 1 / 3)

    import seaborn as sns
    import matplotlib.pyplot as plt
    # sns.pairplot(data=dataset.loc[:, [target] + feature_names], hue=target)
    sns.pairplot(data=dataset.loc[:, [target] + feature_names])
    plt.show()

    dataset = dataset.loc[:, [target] + features.split('\n')]


    # preprocessing (scaling, renaming)
    dataset.loc[:, feature_names] = MinMaxScaler().fit_transform(dataset.loc[:, feature_names].to_numpy())
    dataset.rename(columns={target: f'y.{target}'}, inplace=True)
    dataset.rename(columns={feat: f'x.{feat}' for feat in feature_names}, inplace=True)

    # splitting data
    training_data, test_data = train_test_split(dataset, test_size=test_size, shuffle=True)

    return training_data, test_data

if __name__ == '__main__':
    load_data()