"""Shared IEEE figure typography and stable condition identities."""
import matplotlib.pyplot as plt

DOUBLE_COLUMN_INCHES = 7.16
STYLE = {
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.linewidth': .6, 'lines.linewidth': 1.2, 'lines.markersize': 3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': .2, 'grid.linestyle': ':',
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 300,
}
# Names are manifest identities; never assign colors from input iteration order.
CONDITIONS = {
    'sac_w256': ('SAC 256', '#0072B2', 'o', '-'),
    'sac_w1024': ('SAC 1024', '#56B4E9', 's', '--'),
    'crossq_w256': ('CrossQ 256', '#D55E00', '^', '-'),
    'crossq_w1024': ('CrossQ 1024', '#E69F00', 'D', '--'),
    'sac_w256_utd4': ('SAC 256, UTD 4', '#009E73', 'v', '-.'),
    'joint_bn_b256': ('Joint BN, B=256', '#0072B2', 'o', '-'),
    'joint_bn_b32': ('Joint BN, B=32', '#0072B2', 'o', '--'),
    'separate_bn_b256': ('Separate BN, B=256', '#D55E00', 's', '-'),
    'separate_bn_b32': ('Separate BN, B=32', '#D55E00', 's', '--'),
    'layer_b256': ('LayerNorm, B=256', '#009E73', '^', '-'),
    'layer_b32': ('LayerNorm, B=32', '#009E73', '^', '--'),
}


def apply_style():
    plt.rcParams.update(STYLE)


def condition_style(name):
    label, color, marker, line = CONDITIONS[name]
    return dict(label=label, color=color, marker=marker, linestyle=line)


def save_figure(fig, path):
    for suffix in ['pdf', 'svg', 'png']:
        fig.savefig(path.with_suffix('.' + suffix), dpi=300)
    plt.close(fig)
