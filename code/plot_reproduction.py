"""Plot the matched-budget SAC-256 and CrossQ-1024 reproduction on both tasks."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np

from analyze import collect
from plot_results import add_legend, panel_layout, seed_curves
from plot_style import apply_style, condition_style, save_figure, DOUBLE_COLUMN_INCHES


TASKS = ('Hopper-v4', 'Walker2d-v4')
METHODS = ('sac_w256', 'crossq_w1024')


def plot_reproduction(configs, results, output, allow_mixed_concurrency=False):
    """Export the prespecified contrast only after its twelve runs pass collection."""
    runs, _ = collect(configs, results, allow_mixed_concurrency=allow_mixed_concurrency)
    series = {}
    for env in TASKS:
        for method in METHODS:
            matching = sorted((run for run in runs if run['config']['group'] == 'main_A'
                               and run['config']['env'] == env and run['config']['name'] == method),
                              key=lambda run: run['config']['seed'])
            if [run['config']['seed'] for run in matching] != [0, 1, 2]:
                raise ValueError(f'Missing reproduction seeds for {env}/{method}')
            series[env, method] = matching

    output.mkdir(parents=True, exist_ok=False)
    apply_style()
    figure, axes = panel_layout()
    figure.set_size_inches(DOUBLE_COLUMN_INCHES, 2.7)
    figure.subplots_adjust(top=.76, bottom=.21)
    for axis, env in zip(axes, TASKS):
        axis.set_title(env, loc='left', fontsize=9)
        for method in METHODS:
            runs = series[env, method]
            checkpoints = np.array([row['step'] for row in runs[0]['rows']]) / 1000
            returns = np.array([[row['return_mean'] for row in run['rows']] for run in runs])
            seed_curves(axis, checkpoints, returns, condition_style(method))
        axis.set_xlabel('Environment transitions (thousands)')
        axis.set_ylabel('Evaluation return')
    add_legend(figure, axes, len(METHODS))
    save_figure(figure, output / 'reproduction_hopper_walker')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allow-mixed-concurrency', action='store_true')
    args = parser.parse_args()
    plot_reproduction(args.configs, args.results, args.output, args.allow_mixed_concurrency)
