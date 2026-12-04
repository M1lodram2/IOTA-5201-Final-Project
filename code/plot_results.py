"""Publication plots from already validated complete training replicates."""
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_style, condition_style, save_figure, DOUBLE_COLUMN_INCHES


def panel_layout():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_INCHES, 3.3))
    fig.subplots_adjust(left=.09, right=.985, bottom=.18, top=.77, wspace=.30)
    for letter, ax in zip('AB', axes):
        ax.text(-.13, 1.05, letter, transform=ax.transAxes, weight='bold')
        ax.margins(x=.015)
    return fig, axes


def add_legend(fig, axes, count):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.53, .995),
               ncol=3 if count > 4 else 2, frameon=False, columnspacing=1.3,
               handlelength=2.5)


def seed_curves(ax, x, ys, style, band=True):
    for y in ys:
        ax.plot(x, y, color=style['color'], linestyle=style['linestyle'],
                linewidth=.45, alpha=.25)
    mean, sd = ys.mean(axis=0), ys.std(axis=0, ddof=1)
    ax.plot(x, mean, **style, markevery=max(1, len(x)//6))
    if band:
        ax.fill_between(x, mean-sd, mean+sd, color=style['color'], alpha=.10)


def plot_group(group, env, conditions, output):
    """conditions maps immutable condition names to all three seed records."""
    apply_style()
    fig, axes = panel_layout()
    for name, values in conditions.items():
        style = condition_style(name)
        workers = sorted({v.get('execution_workers',1) for v in values})
        style['label'] += ' [queue ' + '/'.join(map(str,workers)) + ']'
        steps = np.array([r['step'] for r in values[0]['rows']])/1000
        ys = np.array([[r['return_mean'] for r in v['rows']] for v in values])
        seed_curves(axes[0], steps, ys, style)
        # Each trajectory retains its own measured time coordinates.
        for v, y in zip(values, ys):
            axes[1].plot([r['train_seconds']/60 for r in v['rows']], y,
                         **{k:val for k,val in style.items() if k != 'label'},
                         alpha=.65, linewidth=.8, markevery=max(1,len(y)//6))
    axes[0].set_xlabel('Environment transitions (thousands)')
    axes[1].set_xlabel('Observed training time (minutes)')
    for ax in axes:
        ax.set_ylabel('Evaluation return')
    add_legend(fig, axes, len(conditions))
    save_figure(fig, output / f'{group}_{env}')

    fig, axes = panel_layout()
    for name, values in conditions.items():
        style = condition_style(name)
        workers = sorted({v.get('execution_workers',1) for v in values})
        style['label'] += ' [queue ' + '/'.join(map(str,workers)) + ']'
        # Step zero has no replay batch. Diagnostics begin at the next checkpoint.
        for ax, key in zip(axes, ['q_mean', 'q_abs_max']):
            diagnostic_rows = [[r for r in v['rows'] if key in r] for v in values]
            grids = [[r['step'] for r in rows] for rows in diagnostic_rows]
            cfg = values[0]['config']
            expected = [r['step'] for r in values[0]['rows']
                        if min(cfg['buffer_size'], r['step'] if r['step']==cfg['steps']
                               else max(0,r['step']-1)) >= cfg['batch_size']]
            if not expected or any(grid != expected for grid in grids):
                raise ValueError(f'Incomplete Q-diagnostic grid: {env}/{name}/{key}')
            x = np.asarray(grids[0])/1000
            ys = np.asarray([[r[key] for r in rows] for rows in diagnostic_rows])
            if not np.isfinite(ys).all():
                raise ValueError(f'Nonfinite Q diagnostic: {env}/{name}/{key}')
            seed_curves(ax, x, ys, style, band=False)
    for ax in axes:
        ax.set_xlabel('Environment transitions (thousands)')
    axes[0].set_ylabel('Mean sampled replay Q')
    axes[1].set_ylabel('Maximum sampled |Q|')
    add_legend(fig, axes, len(conditions))
    save_figure(fig, output / f'{group}_{env}_q_diagnostics')
