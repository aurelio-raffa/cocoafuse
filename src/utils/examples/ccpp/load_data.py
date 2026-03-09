import os

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src import root_path


def load_data(
        input_path: str = 'data/ccpp',
        target: str = 'PE',
        features: str = 'AT\nV',
        samples: int = 2000,
        test_size: float = 0.5,  # test size
        log_target_transform: bool = True,
        whiten_target: bool = True,
        seed: int = 42
):
    np.random.seed(seed)
    dataset = pd.read_excel(os.path.join(root_path, input_path, 'Folds5x2_pp.xlsx')).iloc[:samples, :]
    feature_names = features.split('\n')

    # preprocessing (scaling, renaming)
    dataset = dataset.loc[:, [target] + feature_names]
    if log_target_transform:
        dataset.loc[:, target] = np.log(dataset[target])
    dataset.loc[:, feature_names] = MinMaxScaler().fit_transform(dataset.loc[:, feature_names].to_numpy())
    if whiten_target:
        dataset.loc[:, target] = StandardScaler().fit_transform(
            dataset.loc[:, target].to_numpy().reshape(-1, 1)
        ).ravel()

    # print(dataset.shape)
    #
    # import seaborn as sns
    # import matplotlib.pyplot as plt
    # sns.pairplot(data=dataset.loc[:, [target] + feature_names])
    # plt.show()
    #
    # sns.scatterplot(data=dataset, x='V', y='RH', hue=target)
    # plt.show()
    #
    # fig = plt.figure()
    # ax = fig.add_subplot(projection='3d')
    # ax.scatter(dataset['V'], dataset['RH'], dataset[target])
    # plt.show()

    dataset.rename(columns={target: f'y.{target}'}, inplace=True)
    dataset.rename(columns={feat: f'x.{feat}' for feat in feature_names}, inplace=True)

    # splitting data
    training_data, test_data = train_test_split(dataset, test_size=test_size, shuffle=True)

    return training_data, test_data

# if __name__ == '__main__':
#     load_data()