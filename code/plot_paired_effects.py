"""Seed-level paired effects; explicit partial preview or fail-closed full matrix.

Reuses the validated raw-data collector, predefined contrasts and IEEE style.
This module does not alter training, evaluation or existing analysis outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyze import collect
from factorial_effects import factorial_effects
from plot_style import apply_style, condition_style, save_figure, DOUBLE_COLUMN_INCHES

MAIN = ['sac_w256', 'sac_w1024', 'crossq_w256', 'crossq_w1024', 'sac_w256_utd4']
NORMALIZERS = ['joint_bn', 'separate_bn', 'layer']
SEEDS = [0, 1, 2]
MARKERS = ['o', 's', '^']


def select_scope(runs, missing, scope):
    """Require complete designed groups; never fill missing effects with zeros."""
    if scope not in {'full', 'hopper-main-a'}:
        raise ValueError(f'Unknown scope: {scope}')
    expected = {('main_A', env, name, seed)
                for env in ['Hopper-v4', 'Walker2d-v4'] for name in MAIN for seed in SEEDS}
    expected |= {('B', 'Hopper-v4', f'{norm}_b{batch}', seed)
                 for norm in NORMALIZERS for batch in [256, 32] for seed in SEEDS}
    selected = runs
    if scope == 'hopper-main-a':
        expected = {key for key in expected if key[0] == 'main_A' and key[1] == 'Hopper-v4'}
        selected = [r for r in runs if r['config']['group'] == 'main_A'
                    and r['config']['env'] == 'Hopper-v4']
    elif missing:
        raise ValueError(f'Full matrix incomplete ({len(missing)} missing); no final figures generated')
    keys = [tuple(r['config'][k] for k in ['group', 'env', 'name', 'seed']) for r in selected]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f'{scope} requires exactly {len(expected)} designed runs with seeds 0,1,2')
    return selected


def queue_label(runs, env, names):
    counts = sorted({r['execution_workers'] for r in runs
                     if r['config']['env'] == env and r['config']['name'] in names})
    return '[queue ' + '/'.join(map(str, counts)) + ']'


def effect_panel(ax, items, metric, panel_label):
    """Each item: readable label, factorial_effects estimate and stable color."""
    ax.axvline(0, color='0.35', linestyle='--', linewidth=.9, zorder=0)
    for row, (label, estimate, color) in enumerate(items):
        values = [estimate['by_seed'][str(seed)] for seed in SEEDS]
        for seed, (value, offset) in enumerate(zip(values, [-.26, .18, .36])):
            ax.plot(value, row+offset, marker=MARKERS[seed], linestyle='none',
                    markersize=5, markerfacecolor='white', markeredgecolor=color,
                    markeredgewidth=1.0, zorder=3)
        ax.errorbar(estimate['mean'], row, xerr=estimate['sd'], fmt='D',
                    color=color, markersize=4, capsize=3, linewidth=1.1,
                    markeredgecolor='white', markeredgewidth=.5, zorder=4)
    ax.set_yticks(range(len(items)), [item[0] for item in items])
    ax.set_ylim(len(items)-.55, -.55)
    ax.margins(x=.12)
    ax.set_xlabel('Paired final-return difference' if metric == 'final'
                  else 'Paired normalized-AUC difference')
    ax.grid(axis='y', visible=False)
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    ax.text(0, 1.04, panel_label, transform=ax.transAxes, weight='bold')


def finish(fig, output, stem, preliminary):
    handles = [Line2D([], [], color='0.3', marker=m, markerfacecolor='white',
                      linestyle='none', markersize=5, label=f'Seed {s}')
               for s, m in zip(SEEDS, MARKERS)]
    handles.append(Line2D([], [], color='0.3', marker='D', markersize=4,
                          linewidth=1.1, label='Mean ± sample SD'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, 1),
               ncol=4, frameon=False, columnspacing=1.5)
    if preliminary:
        fig.text(.5, .025, 'PRELIMINARY SCOPE: Hopper main/A complete; full matrix pending',
                 ha='center', fontsize=8, color='0.3')
    save_figure(fig, output/stem)


def render_a(effects, runs, metric, output, preliminary):
    environments = sorted(effects['A'])
    fig, axes = plt.subplots(1, len(environments),
                             figsize=(DOUBLE_COLUMN_INCHES, 3.1), squeeze=False)
    fig.subplots_adjust(left=.19 if preliminary else .145, right=.985,
                        bottom=.25 if preliminary else .20, top=.76, wspace=.64)
    for index, (env, ax) in enumerate(zip(environments, axes[0])):
        stats = effects['A'][env][metric]
        items=[]
        for alg, label in [('sac', 'SAC width'), ('crossq', 'CrossQ width')]:
            names=[f'{alg}_w256', f'{alg}_w1024']
            items.append((label+'\n'+queue_label(runs, env, names),
                          stats[alg+'_width_effect'], condition_style(names[0])['color']))
        items.append(('Width interaction\n'+queue_label(runs, env, MAIN[:4]),
                      stats['interaction'], '#666666'))
        effect_panel(ax, items, metric, f'{chr(65+index)}  {env}')
    stem = ('PRELIMINARY_Hopper_main_A_' if preliminary else 'paired_A_')+metric
    finish(fig, output, stem, preliminary)


def render_b(effects, runs, metric, output):
    env = 'Hopper-v4'
    stats = effects['B'][env][metric]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_INCHES, 3.1))
    fig.subplots_adjust(left=.15, right=.985, bottom=.20, top=.76, wspace=.68)
    batch_items=[]
    interaction_items=[]
    for norm,label in [('joint_bn','Joint BN'),('separate_bn','Separate BN'),('layer','LayerNorm')]:
        names=[f'{norm}_b256', f'{norm}_b32']
        color=condition_style(names[0])['color']
        batch_items.append((label+'\n'+queue_label(runs,env,names),
                            stats[norm+'_batch32_minus256'],color))
        if norm!='joint_bn':
            interaction_items.append((label+' − Joint BN\n'+queue_label(runs,env,names+['joint_bn_b256','joint_bn_b32']),
                                      stats[norm+'_interaction_vs_joint_bn'],color))
    effect_panel(axes[0],batch_items,metric,'A  Batch 32 − 256')
    effect_panel(axes[1],interaction_items,metric,'B  Batch-effect interaction')
    finish(fig,output,'paired_B_'+metric,False)


def make_figures(configs, results, output, scope='full', allow_mixed_concurrency=False):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    runs, missing = collect(configs, results, allow_mixed_concurrency=allow_mixed_concurrency)
    selected = select_scope(runs, missing, scope)
    effects = factorial_effects(selected)
    preliminary = scope != 'full'
    apply_style()
    output.mkdir(parents=True, exist_ok=False)
    for metric in ['final','auc']:
        render_a(effects,selected,metric,output,preliminary)
        if not preliminary:
            render_b(effects,selected,metric,output)
    source_hashes={}
    for path in configs.glob('*.json'):
        cfg=json.loads(path.read_text(encoding='utf-8'))
        if any(r['config']==cfg for r in selected):
            source_hashes[path.stem]=hashlib.sha256((results/path.stem/'evaluations.jsonl').read_bytes()).hexdigest()
    (output/'paired_effects.json').write_text(json.dumps(effects,indent=2),encoding='utf-8')
    (output/'provenance.json').write_text(json.dumps(dict(scope=scope,selected_runs=len(selected),
        full_matrix_complete=not missing,missing_full_matrix=missing,
        allow_mixed_concurrency=allow_mixed_concurrency,
        condition_queue_limits={f"{r['config']['group']}/{r['config']['env']}/{r['config']['name']}":r['execution_workers'] for r in selected},
        raw_evaluation_sha256=source_hashes,
        statistical_unit='paired training seed; 3 seeds; mean +/- sample SD; not confidence intervals'),indent=2),encoding='utf-8')
    (output/'CAPTIONS.txt').write_text(
        'A: Paired critic-width effects (1024 minus 256) and their interaction (CrossQ minus SAC), separately by task. '
        'B: Paired batch effects (32 minus 256) and their differences from joint BN, on Hopper-v4. '
        'Open circle/square/triangle: seeds 0/1/2. Filled diamonds and bars: mean +/- sample standard deviation across the three paired training seeds. '
        'Dashed vertical line: zero effect. Queue annotations identify source execution limits; full condition mapping is in provenance.json. '
        'Differences concern return or normalized AUC, not runtime. '+
        ('Only the completed Hopper A group is plotted; no Walker2d/B result is represented.' if preliminary else ''),encoding='utf-8')
    return effects


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['configs','results','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--scope',choices=['full','hopper-main-a'],default='full')
    p.add_argument('--allow-mixed-concurrency',action='store_true')
    args=p.parse_args()
    make_figures(args.configs,args.results,args.output,args.scope,args.allow_mixed_concurrency)
    print(f'Created paired-effect figures: {args.output} (scope={args.scope})')
