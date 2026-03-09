import os

import numpy as np
import pandas as pd

from mat73 import loadmat
from sklearn.preprocessing import MaxAbsScaler

from src.utils import root_path


def load_mat_data(p: str, key: str):
    return np.array(loadmat(os.path.join(root_path, p))[key])


def time_delay_embed(
        data: pd.DataFrame,
) -> pd.DataFrame:
    # building regressors (first order backward differences)
    data[f'in.yd'] = data['in.y'] - data['in.y'].shift(1)
    data[f'in.ud'] = data['in.u'] - data['in.u'].shift(1)

    # building target (second ordered centered difference)
    data['out.ydd'] = data['in.yd'].shift(-1) - data['in.yd']
    return data.dropna()


def load_data(
        input_path: str = 'data/pick_and_place/matlab_files',
        train_dir: str = 'train',
        y_filename: str = 'y.mat',
        u_filename: str = 'u.mat',
        y_key_train: str = 'y_train',
        u_key_train: str = 'u_train',
        dt: float = 1 / 400,
        thin: int = 1,
        scaling: bool = True,
        training_fraction: float = 0.5
):
    # 01 - loading data
    y = load_mat_data(
        os.path.join(input_path, train_dir, y_filename),
        y_key_train
    )
    u = load_mat_data(
        os.path.join(input_path, train_dir, u_filename),
        u_key_train
    )

    # 02 - stashing validation
    training_samples = int(y.shape[0] * training_fraction)
    y_train = y[:training_samples].copy()
    u_train = u[:training_samples].copy()
    y_test = y[training_samples:].copy()
    u_test = u[training_samples:].copy()

    # 04 - scaling and preparing the data in pandas format
    train_data = pd.DataFrame(
        data={
            't': dt * np.arange(len(y_train)),
            'in.y': y_train.ravel(),
            'in.u': u_train.ravel()
        }
    ).set_index('t')
    train_data = train_data.iloc[::thin, :].copy()
    train_data = time_delay_embed(train_data)
    test_data = pd.DataFrame(
        data={
            't': dt * np.arange(len(y_test)),
            'in.y': y_test.ravel(),
            'in.u': u_test.ravel()
        }
    ).set_index('t')
    test_data = test_data.iloc[::thin, :].copy()
    test_data = time_delay_embed(test_data)

    transform_columns = [
        f'out.ydd',
        f'in.y',
        f'in.u',
        f'in.yd',
        f'in.ud',
    ]
    if scaling:
        scaler = MaxAbsScaler()
        train_data.loc[:, transform_columns] = scaler.fit_transform(
            train_data.loc[:, transform_columns].to_numpy()
        )
        train_data = train_data.loc[:, transform_columns]
        test_data.loc[:, transform_columns] = scaler.transform(
            test_data.loc[:, transform_columns].to_numpy()
        )
        test_data = test_data.loc[:, transform_columns]
        var_scales = dict(zip(transform_columns, scaler.scale_))
    else:
        var_scales = {v: 1.0 for v in transform_columns}

    print(f'Train dataset size: {len(train_data)}')
    print(f'Test dataset size: {len(test_data)}')

    return train_data, test_data, var_scales


if __name__ == '__main__':
    data = load_data()