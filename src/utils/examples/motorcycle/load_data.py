import os

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MaxAbsScaler

from src import root_path
from src.utils.plotting.palettes import ibm_colors, ibm_design_library


def load_data(
        input_path: str = 'data/motorcycle',
        target: str = 'accel',
        features: str = 'times',
        merge_on: str = 'times\naccel',
        test_size: float = 0.2,  # test size
        figsize_x: float = 12,
        figsize_y: float = 4,
        seed: int = 42
):
    np.random.seed(seed)
    feature_names = features.split('\n')

    # load data
    # times:    The time in milliseconds since impact.
    # accel:    The recorded head acceleration (in g).
    # strata:   A numeric column  indicating  to  which  of  the  three
    #        strata (numbered 1, 2 and 3) the observations belong.
    # v:     An estimate of the residual variance for the  observation.
    #        v  is  constant within the strata but a different estimate
    #        is used for each of the three strata.
    dataset = pd.read_csv(os.path.join(root_path, input_path, 'data.csv'), comment='#')
    attributes = pd.read_csv(os.path.join(root_path, input_path, 'attributes.tsv'), sep=r'\s+', comment='#')
    dataset = pd.merge(dataset, attributes, how='left', on=merge_on.split('\n'))

    # renaming and variable casting
    dataset.rename(columns={target: f'y.{target}'}, inplace=True)
    dataset.rename(columns={feat: f'x.{feat}' for feat in feature_names}, inplace=True)

    # the attributes are provided only for non-duplicate values of the "times" feature,
    # so we naturally split the data into a training set with the annotated data and a test set of the remaining obs
    training_data = dataset.dropna().copy()
    test_data = dataset.loc[dataset.isna().any(axis=1), :].copy()

    # preprocessing (scaling)
    scaler = MaxAbsScaler()
    transform_features = [f'x.{feat}' for feat in feature_names]
    training_data.loc[:, [f'y.{target}'] + transform_features] = scaler.fit_transform(
        training_data.loc[:, [f'y.{target}'] + transform_features].to_numpy()
    )
    # the metadata contains also an estimate of the residual variance, which has to be adjusted to the new scale
    training_data.loc[:, 'v'] /= scaler.scale_[0]
    test_data.loc[:, [f'y.{target}'] + transform_features] = scaler.transform(
        test_data.loc[:, [f'y.{target}'] + transform_features].to_numpy()
    )
    test_data.loc[:, 'v'] /= scaler.scale_[0]

    # splitting and sorting data
    if test_size > 0.0:
        # since we have a test set with very few and likely duplicate abscissae, we reintroduce some of the
        # training points, stratifying in each cohort
        training_data, annot_test_data = train_test_split(
            training_data, test_size=test_size, shuffle=True, stratify=training_data['strata'], random_state=seed
        )
        test_data = pd.concat([test_data, annot_test_data])
    training_data = training_data.sort_values(by=transform_features)
    test_data = test_data.sort_values(by=transform_features)

    # generating a visual summary of the transformed data
    fig = plt.figure(figsize=(figsize_x, figsize_y))
    ax = fig.add_subplot(111)
    point = Line2D([0], [0], label='Training data', marker='o', linestyle='',  color='k')
    sns.scatterplot(
        training_data,
        x='x.times', y='y.accel', hue='strata',
        palette={v: ibm_design_library[ibm_colors[int(v) % len(ibm_colors)]] for v in training_data['strata'].unique()},
        legend=False, ax=ax
    )
    ax.scatter(test_data['x.times'], test_data['y.accel'], marker='x', c='k', label='Test data')
    handles, labels = ax.get_legend_handles_labels()
    handles = [point] + handles
    ax.margins(x=0.01)
    ax.legend(handles=handles)

    return training_data, test_data, fig


if __name__ == '__main__':
    load_data()