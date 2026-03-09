import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from src.utils.plotting.palettes import ibm_design_library, ibm_design_library_colors


def plot_trajectories(
        data: pd.DataFrame,
        original_data: pd.DataFrame = None,
        variable_name: str = 'y',
        feature_prefix='x',
        target_prefix='y',
        time_coordinate: str = 't',
        id_label: str = 'id',
        class_label: str = 'class',
        line_alpha: float = 0.33,
        figsize_x: float = 16,
        figsize_y: float = 8,
        plot_n: int = 25,
        error_bars: bool = False
):
    if data[id_label].nunique() > plot_n:
        plot_data_ids = np.random.choice(data[id_label].unique(), plot_n, replace=False)
    else:
        plot_data_ids = data[id_label].unique()
    plot_data = data.loc[data[id_label].isin(plot_data_ids), :]
    palette = {
        c: ibm_design_library[ibm_design_library_colors[c % len(ibm_design_library)]]
        for c in data[class_label].unique()
    }
    palette_alpha = {c: v + str(int(np.round(line_alpha * 100))).rjust(2, '0') for c, v in palette.items()}
    fig = plt.figure(figsize=(figsize_x, figsize_y), constrained_layout=True)
    gs = fig.add_gridspec(ncols=2, nrows=3, width_ratios=[1, 1])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax3d = fig.add_subplot(gs[:, 1], projection='3d')

    sns.lineplot(
        plot_data,
        y=f'{feature_prefix}.{variable_name}',
        x=time_coordinate,
        hue=class_label,
        palette=palette_alpha if error_bars else palette,
        style=id_label,
        ax=ax1,
        markers='.',
        legend=False
    )
    if error_bars:
        sns.lineplot(
            plot_data,
            y=f'{feature_prefix}.{variable_name}',
            x=time_coordinate,
            hue=class_label,
            palette=palette,
            ax=ax1
        )
    sns.lineplot(
        plot_data,
        y=f'{feature_prefix}.{variable_name}d',
        x=time_coordinate,
        hue=class_label,
        palette=palette_alpha if error_bars else palette,
        style=id_label,
        ax=ax2,
        markers='.',
        legend=False
    )
    if error_bars:
        sns.lineplot(
            plot_data,
            y=f'{feature_prefix}.{variable_name}d',
            x=time_coordinate,
            hue=class_label,
            palette=palette,
            ax=ax2,
            legend=False
        )
    sns.lineplot(
        plot_data,
        y=f'{target_prefix}.{variable_name}dd',
        x=time_coordinate,
        hue=class_label,
        palette=palette_alpha if error_bars else palette,
        style=id_label,
        ax=ax3,
        markers='.',
        legend=False
    )
    if error_bars:
        sns.lineplot(
            plot_data,
            y=f'{target_prefix}.{variable_name}dd',
            x=time_coordinate,
            hue=class_label,
            palette=palette,
            ax=ax3,
            legend=False
        )

    ax1.legend(ncol=len(palette))
    ax1.margins(x=0, y=0)
    ax1.set_ylabel(r'$y(t)$')
    ax1.set_xlabel(None)
    ax2.margins(x=0, y=0)
    ax2.set_ylabel(r'$\dot{y}(t)$ (scaled)')
    ax2.set_xlabel(None)
    ax3.margins(x=0, y=0)
    ax3.set_ylabel(r'$\ddot{y}(t)$ (scaled)')

    for i in plot_data[id_label].unique():
        class_instance = plot_data.loc[plot_data[id_label] == i, class_label].values[0]
        if original_data is not None:
            ax3d.plot(
                original_data.loc[original_data[id_label] == i, f'{feature_prefix}.{variable_name}'],
                original_data.loc[original_data[id_label] == i, f'{feature_prefix}.{variable_name}d'],
                original_data.loc[original_data[id_label] == i, f'{target_prefix}.{variable_name}dd'],
                '-X',
                color='k',
                alpha=line_alpha,
            )
        ax3d.plot(
            plot_data.loc[plot_data[id_label] == i, f'{feature_prefix}.{variable_name}'],
            plot_data.loc[plot_data[id_label] == i, f'{feature_prefix}.{variable_name}d'],
            plot_data.loc[plot_data[id_label] == i, f'{target_prefix}.{variable_name}dd'],
            '-o',
            color=ibm_design_library[ibm_design_library_colors[class_instance % len(ibm_design_library)]],
            alpha=line_alpha,
        )
    ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax3d.xaxis.set_ticklabels([])
    ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax3d.yaxis.set_ticklabels([])
    ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax3d.zaxis.set_ticklabels([])
    ax3d.set_xlabel(r'$y(t)$')
    ax3d.set_ylabel(r'$\dot{y}(t)$ (scaled)')
    ax3d.set_zlabel(r'$\ddot{y}(t)$ (scaled)')

    return fig
