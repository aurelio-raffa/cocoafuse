import numpy as np

def emse(y_true: np.ndarray, y_pred: np.ndarray):
    mse_draws = np.mean(np.square(y_pred - y_true.reshape(-1, 1)), axis=1)
    mse_mean = np.mean(mse_draws)
    mse_std = np.std(mse_draws) / np.sqrt(mse_draws.shape[0])

    return mse_mean, mse_std


def mmse(y_true: np.ndarray, y_pred: np.ndarray):
    mse_vals = np.square(y_pred.mean(axis=1) - y_true)
    mse_mean = np.mean(mse_vals)
    mse_std = np.std(mse_vals) / np.sqrt(mse_vals.shape[0])

    return mse_mean, mse_std