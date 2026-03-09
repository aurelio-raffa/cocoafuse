from PIL import ImageColor
from typing import List

import numpy as np


def get_color(
        mixture: np.ndarray,
        colors: List[str]
):
    assert mixture.shape[0] == len(colors), 'Number of colors must be equal to mixture dimension!'
    mixture_colors = np.array([ImageColor.getcolor(color, "RGB") for color in colors]) / 255
    color = (mixture_colors * mixture.reshape((-1, 1))).mean(axis=0)
    color /= color.max()
    return color


def interpolate_colors(
        mixture: np.ndarray,
        colors: List[str]
):
    assert mixture.ndim == 2, 'Mixture must be a 2D array!'
    assert mixture.shape[1] == len(colors), 'Number of colors must be equal to mixture dimension!'
    return np.array([get_color(m, colors) for m in mixture])
