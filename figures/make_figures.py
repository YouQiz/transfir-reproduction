"""Generate the three figures for the reproduction paper.

All numbers are read from ../experiments.json, so figures cannot drift from the
tables. Outputs PNG (300 dpi) and PDF into the same folder.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# sandboxed python cannot write to ~/.matplotlib
os.environ.setdefault('MPLCONFIGDIR', os.path.join(HERE, '.mplconfig'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = json.load(open(os.path.join(HERE, '..', '..', 'experiments.json')))

plt.rcParams.update({
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
})

C_FILT = '#2a6f97'
C_UNF = '#e07a5f'
C_GREY = '#6c757d'


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print('  wrote', name + '.png/.pdf')


# ---------------------------------------------------------------- Figure 1
ADATKG_BASE = {'ICEWS14': 0.1763, 'ICEWS05-15': 0.2177}   # AdaTKG, arXiv 2605.07121, Table 2


def fig1_reproduction():
    """Every run, under each of the three ranking protocols, both datasets.

    The figure is the paper's main empirical claim in one panel: on ICEWS14 the
    three protocols separate cleanly and none of the seven runs reaches either the
    paper's value or AdaTKG's; on ICEWS05-15 the runs sit at or above the paper's
    line and the protocols overlap.
    """
    repro = DATA['reproduction']
    runs14 = sorted(repro.items(), key=lambda kv: (kv[1]['seed'], kv[0]))
    sec = DATA['secondary_dataset']
    seeds05 = [str(s) for s in sec['seeds']]

    data = {
        'ICEWS14': {
            'released': [v['unfiltered']['MRR'] for _, v in runs14],
            'same-timestamp': [v['same_timestamp']['MRR'] for _, v in runs14],
            'full-graph': [v['all_timestamp']['MRR'] for _, v in runs14],
        },
        'ICEWS05-15': {
            'released': [sec['unfiltered']['MRR_per_seed'][s] for s in seeds05],
            'same-timestamp': [sec['time_aware']['MRR_per_seed'][s] for s in seeds05],
            'full-graph': [sec['full_graph_filtered']['MRR_per_seed'][s] for s in seeds05],
        },
    }

    protos = ['released', 'same-timestamp', 'full-graph']
    colors = {'released': C_UNF, 'same-timestamp': '#7a7a7a', 'full-graph': C_FILT}
    markers = {'released': 'o', 'same-timestamp': 's', 'full-graph': 'D'}
    paper = {'ICEWS14': 0.1687, 'ICEWS05-15': 0.2204}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    fig.subplots_adjust(wspace=0.30, bottom=0.32)

    for ax, name in zip(axes, ('ICEWS14', 'ICEWS05-15')):
        for i, p in enumerate(protos):
            y = len(protos) - 1 - i
            vals = np.array(data[name][p])
            jit = np.linspace(-0.13, 0.13, len(vals))
            ax.scatter(vals, y + jit, s=15, color=colors[p], marker=markers[p],
                       alpha=0.85, zorder=3, linewidths=0)
            mu, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
            ax.plot([mu - sd, mu + sd], [y, y], color='black', lw=1.2, zorder=2)
            ax.plot([mu], [y], marker='|', ms=9, color='black', zorder=4)

        ax.axvline(paper[name], color='black', ls='--', lw=0.9, zorder=0)
        ax.axvline(ADATKG_BASE[name], color='#c0392b', ls=':', lw=1.0, zorder=0)
        ax.text(paper[name], -0.50, 'paper', ha='center', va='bottom', fontsize=6.2,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
        ax.text(ADATKG_BASE[name], -0.86, 'AdaTKG', ha='center', va='bottom', fontsize=6.2,
                color='#c0392b', bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
        ax.set_yticks(range(len(protos)), protos[::-1])
        ax.set_ylim(-1.00, len(protos) - 0.4)
        ax.set_xlabel('Emerging-entity MRR')
        ax.set_title(f'{name} ({len(data[name]["released"])} runs)', fontsize=9)

    save(fig, 'fig1_reproduction')


# ---------------------------------------------------------------- Figure 2
def fig2_slices():
    sl = DATA['slices']['baseline']
    panels = [('tail_freq', 'Tail-entity frequency in train'),
              ('rel_freq', 'Relation frequency in train'),
              ('recency', 'Gap since head last seen (days)')]
    order = {
        'tail_freq': ['0 (unseen)', '1', '2-5', '6-20', '20+'],
        'rel_freq': ['1-10', '11-50', '51-200', '200+'],
        'recency': ['31-90', '90+', 'never'],
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, (key, title) in zip(axes, panels):
        vals = sl[key]
        ks = [k for k in order[key] if k in vals]
        v = [vals[k] for k in ks]
        colors = [C_GREY] * len(ks)
        # highlight the weakest bucket
        colors[int(np.argmin(v))] = C_UNF
        ax.bar(range(len(ks)), v, color=colors)
        labels = ['unseen' if k.startswith('0') else k for k in ks]
        ax.set_xticks(range(len(ks)), labels, rotation=0)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, max(v) * 1.28)
        for i, y in enumerate(v):
            ax.text(i, y + max(v) * 0.03, f'{y:.3f}', ha='center', fontsize=6.3)
    axes[0].set_ylabel('MRR')
    fig.suptitle('Where the model fails (seed 42, split 30, filtered)', y=1.04, fontsize=9.5)
    save(fig, 'fig2_slices')


# ---------------------------------------------------------------- Figure 3
def fig3_splits():
    sp = DATA['temporal_splits']
    ratios = sorted(sp.keys(), key=lambda r: int(r))
    mrr = [sp[r]['filtered']['MRR'] for r in ratios]
    h10 = [sp[r]['filtered']['H@10'] for r in ratios]
    n_eme = [sp[r]['n_emerging'] for r in ratios]

    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax2 = ax.twinx()
    xs = [int(r) for r in ratios]

    l1, = ax.plot(xs, mrr, 'o-', color=C_FILT, label='MRR (left)')
    l2, = ax2.plot(xs, h10, 's--', color=C_UNF, label='H@10 (right)')
    for x, y in zip(xs, mrr):
        ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points', xytext=(0, 9),
                    ha='center', fontsize=6.5, color=C_FILT)
    for x, y in zip(xs, h10):
        ax2.annotate(f'{y:.3f}', (x, y), textcoords='offset points', xytext=(0, -15),
                     ha='center', fontsize=6.5, color=C_UNF)

    ax.set_xticks(xs, [f'{x}%\n{n}' for x, n in zip(xs, n_eme)])
    ax.set_xlabel('Test horizon (share of timeline) / number of emerging test triples')
    ax.set_ylabel('MRR on emerging subset', color=C_FILT)
    ax2.set_ylabel('H@10 on emerging subset', color=C_UNF)
    ax.tick_params(axis='y', colors=C_FILT)
    ax2.tick_params(axis='y', colors=C_UNF)
    ax.set_ylim(0.140, 0.182)
    ax2.set_ylim(0.280, 0.360)
    ax.set_title('Robustness across temporal splits (ICEWS14, seed 42)')
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc='lower left', frameon=False)
    save(fig, 'fig3_splits')


if __name__ == '__main__':
    print('generating figures into', HERE)
    fig1_reproduction()
    fig2_slices()
    fig3_splits()
    print('done')
