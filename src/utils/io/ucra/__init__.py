# I/O utils for UCRA datasets
import os.path
from typing import Union

import pandas as pd
import numpy as np

from sklearn.preprocessing import MaxAbsScaler

from src.utils import root_path
from src.utils.plotting.plot_trajectories import plot_trajectories
from src.utils.signals import compute_derivatives, oversample_signal, undersample_signal

ucra_path = 'data/ucra'
ucra_examples = ['StarLightCurves', 'ArrowHead', 'UMD']


def prepare_ucra(
        raw_data: pd.DataFrame, 
        feature_prefix='x',
        variable_name: str = 'y',
        time_coordinate: str = 't',
        id_label: str = 'id',
        class_label: str = 'class',
):
    time_series = raw_data.iloc[:, 1:].to_numpy().reshape(-1, 1)
    data = pd.DataFrame(time_series, columns=[f'{feature_prefix}.{variable_name}'])
    data[id_label] = np.repeat(np.arange(len(raw_data)), len(data) // len(raw_data))
    data[time_coordinate] = np.tile(np.linspace(0.0, 1.0, raw_data.shape[1] - 1), reps=len(raw_data))
    data[class_label] = np.repeat(raw_data.loc[:, 0].values, len(data) // len(raw_data))
    data[class_label] = data[class_label].astype('category').cat.rename_categories(range(raw_data.loc[:, 0].nunique()))

    return data


def load_ucra(
        example: str = 'StarLightCurves',
        method: str = 'jerk',
        gamma: float = 1.0,
        max_train: Union[int, None] = None,
        max_test: Union[int, None] = None,
        thin: Union[int, None] = None,
        smooth_signal: bool = True,
        variable_name: str = 'y',
        feature_prefix='x',
        target_prefix='y',
        time_coordinate: str = 't',
        id_label: str = 'id',
        class_label: str = 'class',
        data_augmentation: bool = False,
        n_oversample: int = 2000,
        resample_factor: float = 200,
        scaled_y_safety: float = 0.1,
        line_alpha: float = 0.33,
        figsize_x: float = 16,
        figsize_y: float = 8,
        plot_n: int = 25,
        error_bars: bool = False,
        seed: int = 42
):
    np.random.seed(seed)

    # loading raw data
    raw_train = pd.read_csv(
        os.path.join(root_path, ucra_path, f'{example}', f'{example}_TRAIN.tsv'), 
        sep=r'\s+', 
        header=None
    )
    print(f'Raw train data with {raw_train.shape[0]} trajectories of length {raw_train.shape[1] - 1}')
    if max_train is not None and max_train < raw_train.shape[0]:
        raw_train = raw_train.sample(n=max_train, random_state=seed)
        print(f'-> Subsampled to {max_train} trajectories')
    if thin is not None:
        raw_train = raw_train.iloc[:, ::thin]
        print(f'-> Thinned trajectories every {thin} samples resulting in length {raw_train.shape[1] - 1}')
        
    raw_test = pd.read_csv(
        os.path.join(root_path, ucra_path, f'{example}', f'{example}_TEST.tsv'), 
        sep=r'\s+', 
        header=None
    )
    print(f'Raw test data with {raw_test.shape[0]} trajectories of length {raw_test.shape[1] - 1}')
    if max_test is not None and max_test < raw_test.shape[0]:
        raw_test = raw_test.sample(n=max_test, random_state=seed)
        print(f'-> Subsampled to {max_test} trajectories')
    if thin is not None:
        raw_test = raw_test.iloc[:, ::thin]
        print(f'-> Thinned trajectories every {thin} samples resulting in length {raw_test.shape[1] - 1}')

    # TODO: import test data

    # preparing time series
    train_data = prepare_ucra(
        raw_train,
        feature_prefix=feature_prefix,
        variable_name=variable_name,
        time_coordinate=time_coordinate,
        id_label=id_label,
        class_label=class_label
    )
    test_data = prepare_ucra(
        raw_test,
        feature_prefix=feature_prefix,
        variable_name=variable_name,
        time_coordinate=time_coordinate,
        id_label=id_label,
        class_label=class_label
    )

    # derivative estimation]
    if data_augmentation:
        train_data = oversample_signal(
            train_data,
            n_oversample,
            variable_name=variable_name,
            feature_prefix=feature_prefix,
            time_coordinate=time_coordinate,
            id_label=id_label,
            class_label=class_label,
        )

    train_data = compute_derivatives(
        train_data,
        1 / (n_oversample - 1) if data_augmentation else 1 / (raw_train.shape[1] - 1),
        method=method,
        gamma=gamma,
        smooth_signal=smooth_signal,
        variable_name=variable_name,
        feature_prefix=feature_prefix,
        target_prefix=target_prefix,
        id_label=id_label
    )
    test_data = compute_derivatives(
        test_data,
        1 / (raw_test.shape[1] - 1),
        method=method,
        gamma=gamma,
        smooth_signal=smooth_signal,
        variable_name=variable_name,
        feature_prefix=feature_prefix,
        target_prefix=target_prefix,
        id_label=id_label
    )

    transform_columns = [
        f'{feature_prefix}.{variable_name}',
        f'{feature_prefix}.{variable_name}d',
        f'{target_prefix}.{variable_name}dd'
    ]
    # TODO: use a utility-based approach
    #  (Torgo, Luís, Rita P. Ribeiro, Bernhard Pfahringer, and Paula Branco. “SMOTE for Regression.”
    #  In Progress in Artificial Intelligence,
    #  edited by Luís Correia, Luís Paulo Reis, and José Cascalho,
    #  378–89. Berlin, Heidelberg: Springer, 2013. https://doi.org/10.1007/978-3-642-40669-0_33.
    augmented_train = None
    if data_augmentation:
        augmented_train = undersample_signal(
            train_data,
            target_variable=f'{target_prefix}.{variable_name}dd',
            scaled_y_safety=scaled_y_safety,
            resample_factor=resample_factor,
            time_coordinate=time_coordinate,
            id_label=id_label,
            class_label=class_label,
        )

    # plotting
    fig = plot_trajectories(
        train_data if not data_augmentation else augmented_train,
        original_data=train_data if data_augmentation else None,
        variable_name=variable_name,
        feature_prefix=feature_prefix,
        target_prefix=target_prefix,
        time_coordinate=time_coordinate,
        id_label=id_label,
        class_label=class_label,
        line_alpha=line_alpha,
        figsize_x=figsize_x,
        figsize_y=figsize_y,
        plot_n=plot_n,
        error_bars=error_bars
    )

    # scaling
    if data_augmentation:
        train_data = augmented_train.copy()
    scaler = MaxAbsScaler()
    train_data.loc[:, transform_columns] = scaler.fit_transform(
        train_data.loc[:, transform_columns]
    )
    test_data.loc[:, transform_columns] = scaler.transform(
        test_data.loc[:, transform_columns]
    )
    print(f'New train dataset size: {len(train_data)}')
    print(f'New test dataset size: {len(test_data)}')

    return train_data, test_data, fig
