import json
import os
import yaml

import numpy as np
import pandas as pd

from typing import Any, Union
from fire import Fire
from matplotlib import pyplot as plt
from paretoset import paretoset

from __init__ import root_path
from src.utils.plotting.palettes import ibm_design_library, linestyles


def plot_pareto(
        results: pd.DataFrame,
        pareto_front: Any,
        metric: str,
        metric_se: str,
        complexity: str,
        metadata: str,
        size: str,
        selected: Any,
        best: Any,
        mode: str = 'max',
        clip_to_pareto: bool = True,
        metadata_show_all: bool = False,
        metadata_show_front: bool = False,
        metadata_show_best: bool = True,
        metadata_show_selected: bool = True,
        metric_label: str = 'Performance criterion',
        complexity_label: str = 'Complexity',
        whiskers_width_fraction: float = 0.014,
        figsize_x: float = 12,
        figsize_y: float = 4
):
    complexity_range = results.loc[:, complexity].max() - results.loc[:, complexity].min()
    if clip_to_pareto:
        metric_range = \
            (
                results.loc[pareto_front, metric] + results.loc[pareto_front, metric_se]
            ).max() \
            - (
                results.loc[pareto_front, metric] - results.loc[pareto_front, metric_se]
            ).min()
    else:
        metric_range = (results[metric] + results[metric_se]).max() - (results[metric] - results[metric_se]).min()
    whisker_width = whiskers_width_fraction * complexity_range

    fig = plt.figure(figsize=(figsize_x, figsize_y))
    for point_set, set_color, label, set_marker, show_metadata in zip(
            (
                    ~pareto_front,                                                      # trials not on the pareto front
                    np.logical_and(pareto_front, ~np.logical_or(selected, best)),       # trials on the pareto front
                    selected,                                                           # selected trial
                    best                                                                # best by default metric
            ),
            (
                    ibm_design_library['light_blue'],
                    ibm_design_library['purple'],
                    ibm_design_library['orange'],
                    ibm_design_library['hot_pink']
            ),
            (
                    'Dominated trials',
                    'Candidates',
                    'Conservative selection',
                    'Best performance'
            ),
            ('.', 'o', 'D', 's'),
            (
                    metadata_show_all,
                    metadata_show_front or metadata_show_all,
                    metadata_show_best or metadata_show_all or metadata_show_front,
                    metadata_show_selected or metadata_show_all or metadata_show_front
            )
    ):
        plt.scatter(
            results.loc[point_set, complexity],
            results.loc[point_set, metric],
            color=set_color,
            marker=set_marker,
            zorder=2,
            label=label
        )
        ax = plt.gca()
        if show_metadata:
            for p in results.index[point_set]:
                ax.annotate(
                    f'{metadata} = {results.loc[p, metadata]}',
                    (
                        results.loc[p, complexity] - 0.045 * complexity_range * figsize_y / figsize_x,
                        results.loc[p, metric] - 0.01 * metric_range * figsize_x / figsize_y
                    ),
                    fontsize=8,
                    rotation=90,
                    va='bottom',
                    ha='center'
                )

        # whiskers
        plt.vlines(
            results.loc[point_set, complexity],
            results.loc[point_set, metric] - results.loc[point_set, metric_se],
            results.loc[point_set, metric] + results.loc[point_set, metric_se],
            color=set_color,
            zorder=1
        )
        plt.hlines(
            results.loc[point_set, metric] + results.loc[point_set, metric_se],
            results.loc[point_set, complexity] - whisker_width / 2,
            results.loc[point_set, complexity] + whisker_width / 2,
            color=set_color,
            zorder=1
        )
        plt.hlines(
            results.loc[point_set, metric] - results.loc[point_set, metric_se],
            results.loc[point_set, complexity] - whisker_width / 2,
            results.loc[point_set, complexity] + whisker_width / 2,
            color=set_color,
            zorder=1
        )

    plt.xlabel(complexity_label)
    plt.ylabel(f'{metric_label} ({metric.upper()})')
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    if clip_to_pareto:
        ax.set_ylim(
            [
                (results.loc[pareto_front, metric] - results.loc[pareto_front, metric_se]).min() - 0.1 * metric_range,
                (results.loc[pareto_front, metric] + results.loc[pareto_front, metric_se]).max() + 0.1 * metric_range
            ]
        )
    else:
        ax.set_ylim(
            [
                (results[metric] - results[metric_se]).min() - 0.1 * metric_range,
                (results[metric] + results[metric_se]).max() + 0.1 * metric_range
            ]
        )
    ax2 = ax.twinx()

    for i, size_val in enumerate(results[size].unique()):
        sub_pareto = paretoset(results.loc[results[size] == size_val, [metric, complexity]], sense=[mode, 'min'])
        sub_df = results.loc[results[size] == size_val, [metric, complexity]].loc[sub_pareto, :]
        sub_df = sub_df.sort_values(by=complexity, ascending=True)

        ax2.step(
            sub_df[complexity],
            sub_df[metric],
            where='post',
            alpha=0.5,
            linestyle=linestyles[i % len(linestyles)],
            color=ibm_design_library['purple'],
            zorder=1,
            label=f'{size} = {size_val}'
        )

    handles_ax2, labels_ax2 = ax2.get_legend_handles_labels()
    handles_ax2.extend(handles)
    ax2.legend(handles=handles_ax2, loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0, ncol=1)
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([])

    return fig


def choose(
        input_path: str,
        output_path: str,
        metric: str = 'loo',
        metric_se: str = 'loo_se',
        mode: str = 'max',
        size: str = 'M',
        complexity: str = 'complexity',
        metadata: str = 'M',
        select_probability: float = 0.5,
        # other options
        clip_to_pareto: bool = True,
        metric_label: str = 'Performance criterion',
        complexity_label: str = 'Complexity',
        figsize_x: float = 12,
        figsize_y: float = 4,
        show_plots: bool = False,
        filters: Union[dict, str] = None,
        **kwargs
):
    # 01 - loading HPO results
    results = pd.read_csv(
        os.path.join(root_path, input_path)
    ).set_index(
        'trial_id'
    ).sort_values(
        by=complexity,
        ascending=True
    )

    if filters is not None:
        if isinstance(filters, str):
            filters = json.loads(filters)

        if 'max' in filters:
            for key, val in filters['max'].items():
                results = results.loc[results[key] <= val, :]
        elif 'min' in filters:
            for key, val in filters['min'].items():
                results = results.loc[results[key] >= val, :]

    # 02a - model selection by metric objective
    candidates = results.sort_values(by=metric, ascending=False if mode == 'max' else True).copy()
    best_candidate = candidates.index[np.argmax(candidates[metric])]
    best_results = candidates.iloc[0, :].to_dict()  # best result object
    best_parameters = {
        k[7:]: v for k, v in best_results.items() if k[:7] == 'config/'
    }  # best trial's hps
    best_metrics = best_results[metric]  # best trial's loss

    # 02b - model selection by pareto front analysis
    pareto_front = paretoset(results.loc[:, [metric, size, complexity]], sense=[mode, "min", "min"])
    pareto_candidates = results.loc[pareto_front, :].sort_values(by=[size, complexity], ascending=True).copy()

    # iterative procedure, in order of complexity, on the pareto front
    pareto_best_candidate = None
    for candidate_id in pareto_candidates.index:
        if pareto_best_candidate is None:
            pareto_best_candidate = candidate_id
        elif (
            mode == 'max' and
            pareto_candidates.loc[pareto_best_candidate, metric] < pareto_candidates.loc[candidate_id, metric]
        ) or (
            mode == 'min' and
            pareto_candidates.loc[pareto_best_candidate, metric] > pareto_candidates.loc[candidate_id, metric]
        ):
            # we compute the conservative bound
            # 1. based on Chebysev inequality, assuming independence of the metric scores
            # 2. treating the sampled value as an approximation of the mean, and of the standard error
            #    as an approximation of the standard deviation
            # i.e., assume
            # - X = "previous best candidate performance" a RV with mean <metric1> and variance <metric_se1>^2
            # - Y = "new candidate performance" a RV with mean <metric2> and variance <metric_se2>^2
            # - X indep. Y
            # then a LB on the probability that Y > X is given by
            # - 0 if <metric2> < <metric1> (trivial, we will simply reject the new candidate at every level)
            # - (<metric2> - <metric1>)^2 / ((<metric2> - <metric1>)^2 + <metric_se1>^2 + <metric_se2>^2) otherw.
            # so if <metric2> >= <metric1>, we select the new candidate if the LB on the prob. of improvement
            # exceeds a given level
            diff_sq = (
                pareto_candidates.loc[pareto_best_candidate, metric]
                - pareto_candidates.loc[candidate_id, metric]
            ) ** 2
            var_sum = (
                pareto_candidates.loc[pareto_best_candidate, metric_se] ** 2
                + pareto_candidates.loc[candidate_id, metric_se] ** 2
            )
            stat = diff_sq / (diff_sq + var_sum)

            # the condition for accepting a more complex configuration is the Chebysev lower bound on the
            #   improvement probability to be greater than a selected threshold
            if stat > select_probability:
                pareto_best_candidate = candidate_id
        else:
            # our conservative bound is zero, we discard the trial
            continue
    pareto_best_result = pareto_candidates.loc[pareto_best_candidate, :].to_dict()  # best result object
    pareto_best_parameters = {
        k[7:]: v for k, v in pareto_best_result.items() if k[:7] == 'config/'
    }  # best trial's hps
    pareto_best_metric = pareto_best_result[metric]  # best trial's loss

    fig = plot_pareto(
        results=results,
        pareto_front=pareto_front,
        metric=metric,
        metric_se=metric_se,
        size=size,
        complexity=complexity,
        mode=mode,
        metadata=metadata,
        selected=results.index == pareto_best_candidate,
        best=results.index == best_candidate,
        metric_label=metric_label,
        complexity_label=complexity_label,
        figsize_x=figsize_x,
        figsize_y=figsize_y,
        clip_to_pareto=clip_to_pareto,
        **kwargs
    )
    fig.savefig(
        os.path.join(
            root_path,
            output_path,
            f'pareto.pdf'
        ),
        format="pdf",
        bbox_inches="tight"
    )
    if show_plots:
        plt.show()
    plt.close(fig)

    # 03 - summaries
    print(f'Best loss: {best_metrics:.2f} / Pareto selection: {pareto_best_metric:.2f}')

    # 04 - saving results
    if output_path is not None:
        with open(os.path.join(root_path, output_path, 'best_parameters.yaml'), 'w') as handle:
            yaml.dump(best_parameters, handle)

        with open(os.path.join(root_path, output_path, 'pareto_best_parameters.yaml'), 'w') as handle:
            yaml.dump(pareto_best_parameters, handle)


if __name__ == '__main__':
    Fire(choose)
