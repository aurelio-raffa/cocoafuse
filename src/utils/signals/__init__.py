import numpy as np
import pandas as pd
from pynumdiff import jerk, second_order
from scipy.interpolate import CubicSpline
from scipy.stats import norm


def compute_derivatives(
        data: pd.DataFrame,
        dt: float,
        method: str = 'jerk',
        gamma: float = 1.0,
        smooth_signal: bool = True,
        variable_name: str = 'y',
        feature_prefix='x',
        target_prefix='y',
        id_label: str = 'id',
):
    assert method in ['jerk', 'second_order'], f'Unrecognized method: "{method}"!'
    estimator = (lambda x: jerk(x.values, dt, [gamma])) if method == 'jerk' else (lambda x: second_order(x.values, dt))

    if smooth_signal:
        data.loc[:, [f'{feature_prefix}.{variable_name}', f'{feature_prefix}.{variable_name}d']] = data.groupby(
            id_label
        )[[f'{feature_prefix}.{variable_name}']].transform(
            lambda x: np.concatenate(
                [x_.reshape(-1, 1) for x_ in estimator(x)],
                axis=1
            ).tolist()
        )[f'{feature_prefix}.{variable_name}'].to_list()
    else:
        data[f'{feature_prefix}.{variable_name}d'] = data.groupby(
            id_label
        )[[f'{feature_prefix}.{variable_name}']].transform(
            lambda x: estimator(x)[1]
        )

    data[f'{target_prefix}.{variable_name}dd'] = data.groupby(
        id_label
    )[[f'{feature_prefix}.{variable_name}d']].transform(
        lambda x: estimator(x)[1]
    )

    return data


def oversample_signal(
        data: pd.DataFrame,
        n_oversample: int,
        variable_name: str = 'y',
        feature_prefix='x',
        time_coordinate: str = 't',
        id_label: str = 'id',
        class_label: str = None,
        t0: float = 0.0,
        t1: float = 1.0,
):
    oversampled_data = None
    for i in data[id_label].unique():
        # extracting original variables
        origin_times = data.loc[data[id_label] == i, time_coordinate].to_numpy().ravel()
        signal_values = data.loc[
            data[id_label] == i,
            f'{feature_prefix}.{variable_name}'
        ].to_numpy().ravel()

        # preparing the interpolating splines used in integration
        signal_spline = CubicSpline(
            origin_times,
            signal_values
        )
        query_times = np.linspace(t0, t1, num=n_oversample)
        interpolated_signal = signal_spline(query_times)

        trajectory_df = pd.DataFrame(
            {
                time_coordinate: query_times,
                f'{feature_prefix}.{variable_name}': interpolated_signal
            }
        )
        if class_label is not None:
            trajectory_df[class_label] = data.loc[data[id_label] == i, class_label].values[0]
        trajectory_df[id_label] = i

        if oversampled_data is None:
            oversampled_data = trajectory_df.copy()
        else:
            oversampled_data = pd.concat([oversampled_data, trajectory_df])

    return oversampled_data


def undersample_signal(
        data: pd.DataFrame,
        target_variable: str,
        scaled_y_safety: float,
        resample_factor: float,
        time_coordinate: str = 't',
        id_label: str = 'id',
        class_label: str = None
):
    augmented_train = None
    y_sigma = data[target_variable].std()
    y_mean = data[target_variable].mean()

    # building the new training dataset
    for i in data[id_label].unique():
        trajectory_df = data.loc[data[id_label] == i, :].copy()
        trajectory_len = trajectory_df.shape[0]

        # downsampling phase: we attempt to re-align the sampled target distribution with a gaussian reference one
        y_values = trajectory_df[target_variable].to_numpy().ravel()
        y_scaled = (y_values - y_mean) / y_sigma

        # probability of values less extreme than each y (scaled), assuming a gaussian (y_mean, y_sigma)
        phi_vals = norm.cdf(np.abs(y_scaled))
        phi_vals = 2 * phi_vals - 1

        # empirical probability of values less extreme than each y
        empirical_phi = np.array(
            [
                np.mean(np.less_equal(np.abs(data[target_variable]), np.abs(y)))
                for y in y_values
            ]
        )

        # we want to undersample points if the ratio phi_vals / empirical_phi is low
        # (i.e., if a normal distribution of equal mean and variance has fewer less extreme obs. than witnessed)
        sample_probs = phi_vals / empirical_phi

        # around the origin we are dividing by zero, so we clip the values
        critical_indices = np.logical_and(np.abs(y_scaled) < scaled_y_safety, sample_probs > 1.0)
        sample_probs[critical_indices] = 1.0

        # show_idx = np.argsort(y_values)
        # plt.plot(y_values[show_idx], sample_probs[show_idx], label='sample_probs')
        # plt.plot(y_values[show_idx], phi_vals[show_idx], label='normal phi')
        # plt.plot(y_values[show_idx], empirical_phi[show_idx], label='empirical phi')
        # plt.legend()
        # plt.show()

        # to obtain approximately resample_factor point, we rescale the sample_probs by the desired amount
        # and clip the results (since we are not performing oversampling of rare values)
        sample_probs *= resample_factor / (np.mean(sample_probs) * trajectory_len)
        sample_probs = np.clip(sample_probs, a_min=0.0, a_max=1.0)
        select_indices = np.array(
            [
                np.random.choice([True, False], p=[samp_prob, 1.0 - samp_prob])
                for samp_prob in sample_probs
            ]
        )
        trajectory_df = trajectory_df.iloc[select_indices, :].copy()
        trajectory_df = trajectory_df.sort_values(by=time_coordinate)
        if class_label is not None:
            trajectory_df[class_label] = data.loc[data[id_label] == i, class_label].values[0]
        trajectory_df[id_label] = i

        if augmented_train is None:
            augmented_train = trajectory_df.copy()
        else:
            augmented_train = pd.concat([augmented_train, trajectory_df])

    return augmented_train
