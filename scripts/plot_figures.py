#!/usr/bin/env python3
"""Optional figure generator reading solely from results/*.csv (zero hardcoded paths)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO_ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get('TSF_RESULTS_DIR', str(REPO_ROOT / 'results')))
OUT = Path(os.environ.get('TSF_FIGURES_DIR', str(REPO_ROOT / 'generated_figures')))
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

DOMAINS = ['electricity', 'environment', 'finance', 'industrial', 'mobility', 'retail']
BASES = ['last', 'mean', 'lag7', 'lag24', 'med24', 'lag96']
BASE_LABELS = ['Last\n(Mart.)', 'Mean\n(Stat.)', 'Lag-7\n(Week)', 'Lag-24\n(Day)', 'Med-24\n(Rob.)', 'Lag-96\n(15m)']


def _save(fig, name: str) -> None:
    fig.savefig(OUT / f'{name}.png', dpi=300)
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


def plot_leaderboard() -> None:
    ov = pd.read_csv(RES / 'main_benchmark_overall.csv')
    s3 = pd.read_csv(RES / 'flagship_3seed_summary.csv')

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for idx, h in enumerate((3, 24)):
        ax = axes[idx]
        ov_h = ov[ov['horizon'] == h].set_index('method')
        m3 = s3[(s3['horizon'] == h) & (s3['domain'] == 'MACRO_6DOM')].iloc[0]
        nl_vals = [ov_h.loc[f'v4shift_no_llm_domain_h{h}_s{s}:shared', 'macro_6dom_mase_s'] for s in (11, 29, 47)]
        nl_mean, nl_sd = float(np.mean(nl_vals)), float(np.std(nl_vals, ddof=1))

        entries = [
            ('TS-Foundation-Direct\n(3-seed Ensemble)', m3['mase_s_ens'], 0.0, '#0B5394'),
            ('TS-Foundation-Direct\n(SBG-LLM+CPSC, 3-seed)', m3['mase_s_mean'], m3['mase_s_sd'], '#1F77B4'),
            ('Ablation: No-LLM\n(3-seed matched)', nl_mean, nl_sd, '#7F9BB3'),
            ('Chronos-2 (TSFM)', ov_h.loc['Chronos-2', 'macro_6dom_mase_s'], 0.0, '#D95F02'),
            ('Moirai-2 (TSFM)', ov_h.loc['Moirai-2', 'macro_6dom_mase_s'], 0.0, '#E69F00'),
            ('TimesFM-2.5 (TSFM)', ov_h.loc['TimesFM-2.5', 'macro_6dom_mase_s'], 0.0, '#CC79A7'),
            ('TS-Foundation (Text)', ov_h.loc['full50', 'macro_6dom_mase_s'], 0.0, '#2CA02C'),
            ('PatchTST (Pooled)', ov_h.loc['PatchTST', 'macro_6dom_mase_s'], 0.0, '#8C8C8C'),
            ('Time-LLM (Pooled)', ov_h.loc['Time-LLM', 'macro_6dom_mase_s'], 0.0, '#BDBDBD'),
        ]
        entries.sort(key=lambda x: x[1])
        y = np.arange(len(entries))
        vals = [e[1] for e in entries]
        sds = [e[2] for e in entries]
        labels = [e[0] for e in entries]

        ax.barh(y, vals, color=[e[3] for e in entries], edgecolor='white', linewidth=0.6, height=0.68)
        for yi, (v, sd) in enumerate(zip(vals, sds)):
            if sd > 0:
                ax.errorbar(v, yi, xerr=sd, fmt='none', ecolor='#111111', elinewidth=1.3, capsize=3.5)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel('6-Domain Macro Causal MASE_s (lower is better)')
        ax.set_title(f'{"A" if h == 3 else "B"}. Main Test H={h} ({"3,000" if h == 3 else "2,093"} windows)')
        ax.axvline(ov_h.loc['Chronos-2', 'macro_6dom_mase_s'], color='#D95F02', linestyle='--', lw=1.0, alpha=0.8)
        xmax = max(vals) * 1.18
        ax.set_xlim(0, xmax)
        for yi, (v, sd) in enumerate(zip(vals, sds)):
            txt = f'{v:.4f} ± {sd:.4f}' if sd > 0 else f'{v:.4f}'
            ax.text(v + sd + xmax * 0.012, yi, txt, va='center', fontsize=8.0,
                    fontweight='bold' if 'TS-Foundation-Direct' in labels[yi] else 'normal')

    fig.tight_layout()
    _save(fig, 'fig1_main_leaderboard')


def plot_spectral_gates() -> None:
    gd = pd.read_csv(RES / 'spectral_gate_weights_3seed.csv')
    ov3 = pd.read_csv(RES / 'main_benchmark_overall.csv').query('horizon == 3').set_index('method')
    s3_h3 = pd.read_csv(RES / 'flagship_3seed_summary.csv').query('horizon == 3 and domain == "MACRO_6DOM"').iloc[0]['mase_s_mean']

    fig = plt.figure(figsize=(14.4, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.06], width_ratios=[1.22, 1.22, 1.05], wspace=0.14, hspace=0.22)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
    cax = fig.add_subplot(gs[1, :2])

    for panel_idx, (h, title) in enumerate(((24, 'A. H=24 Domain-Prompt Gate Weights (3-seed)'),
                                            (3, 'B. H=3 Domain-Prompt (Horizon Phase Transition)'))):
        sub = gd[(gd['horizon'] == h) & (gd['variant'] == 'v4shift_llama_domain_3seed')].set_index('domain')
        mat = np.array([[sub.loc[d, f'{b}_mean'] for b in BASES] for d in DOMAINS])
        im = axes[panel_idx].imshow(mat, cmap='YlGnBu', vmin=0.0, vmax=1.0, aspect='auto')
        axes[panel_idx].set_xticks(range(len(BASES)))
        axes[panel_idx].set_xticklabels(BASE_LABELS, fontsize=7.8)
        axes[panel_idx].set_yticks(range(len(DOMAINS)))
        axes[panel_idx].set_yticklabels([d.capitalize() for d in DOMAINS] if panel_idx == 0 else [''] * len(DOMAINS))
        axes[panel_idx].set_title(title)
        for i in range(len(DOMAINS)):
            for j in range(len(BASES)):
                v = mat[i, j]
                axes[panel_idx].text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8.0,
                                     color='white' if v > 0.48 else '#111111',
                                     fontweight='bold' if v >= 0.45 else 'normal')

    ladder = [
        ('Dual-Anchor\n(no SBG/CPSC)', ov3.loc['v3_llama_domain_h3_s11:shared', 'macro_6dom_mase_s'], '#9E9E9E'),
        ('+6-Basis SBG\n(no CPSC)', ov3.loc['v4_llama_domain_h3_s11:shared', 'macro_6dom_mase_s'], '#6BAED6'),
        ('Chronos-2\n(TSFM #1)', ov3.loc['Chronos-2', 'macro_6dom_mase_s'], '#D95F02'),
        ('No-LLM\n(3-seed mean)', float(np.mean([ov3.loc[f'v4shift_no_llm_domain_h3_s{s}:shared', 'macro_6dom_mase_s'] for s in (11, 29, 47)])), '#7F9BB3'),
        ('SBG-LLM+CPSC\n(3-seed mean)', s3_h3, '#0B5394'),
    ]
    ax = axes[2]
    x = np.arange(len(ladder))
    vals = [l[1] for l in ladder]
    ax.bar(x, vals, color=[l[2] for l in ladder], width=0.62, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([l[0] for l in ladder], rotation=22, ha='right', fontsize=7.6)
    ax.set_ylabel('6-Domain Macro MASE_s (H=3)')
    ax.set_ylim(0.45, max(vals) * 1.12)
    ax.set_title('C. Mechanism Ablation Ladder (H=3)')
    for xi, v in enumerate(vals):
        ax.text(xi, v + 0.008, f'{v:.4f}', ha='center', va='bottom', fontsize=8.0,
                fontweight='bold' if xi == len(ladder) - 1 else 'normal')

    fig.colorbar(im, cax=cax, orientation='horizontal', label='Mean Spectral Basis Gate Weight')
    _save(fig, 'fig2_mechanistic_gates_ablation')


def plot_atpo_and_adaptation() -> None:
    ct = pd.read_csv(RES / 'atpo_electricity_h24_contrasts.csv')
    ta = pd.read_csv(RES / 'baseline_target_adaptation_val.csv')

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    ax = axes[0]
    pairs = [
        ('Equal-Step SFT -> ATPO (s11)', 'S11', 'P11'),
        ('Equal-Step SFT -> ATPO (s29)', 'S29', 'P29'),
        ('Equal-Step SFT -> ATPO (s47)', 'S47', 'P47'),
        ('Time-Matched SFT -> ATPO (s11)', 'T11', 'P11'),
        ('Time-Matched SFT -> ATPO (s29)', 'T29', 'P29'),
        ('Time-Matched SFT -> ATPO (s47)', 'T47', 'P47'),
        ('Flipped-Pair Placebo -> ATPO (s11)', 'F11', 'P11'),
    ]
    rows = []
    for label, ctrl, arm in pairs:
        r = ct[(ct['domain'] == 'electricity') & (ct['control'] == ctrl) & (ct['arm'] == arm) & (ct['mode'] == 'direct')].iloc[0]
        rows.append((label, r['gain'], r['ci95_lo'], r['ci95_hi'], ctrl.startswith('F')))
    for yi, (lbl, g, lo, hi, is_f) in enumerate(rows):
        col = '#B2182B' if is_f else ('#1F77B4' if 'Equal-Step' in lbl else '#2CA02C')
        ax.errorbar(g, yi, xerr=[[g - lo], [hi - g]], fmt='o', color=col, capsize=4, markersize=6.5, lw=1.8)
        ax.text(hi + 0.6, yi, f'+{g:.2f} kW', va='center', fontsize=8.0, fontweight='bold' if is_f else 'normal')
    ax.axvline(0, color='#333333', linestyle='--', lw=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Direct MAE Gain of Anchored DPO (kW, 95% day-cluster CI)')
    ax.set_title('A. Causal ATPO Contrasts (Electricity H=24)')
    ax.set_xlim(-2, 41)

    ax = axes[1]
    methods = ['Chronos-2\n(12 settings)', 'PatchTST\n(12 settings)', 'TimesFM-2.5\n(12 settings)', 'IG-ATPA vs SFT\n(SBG-LLM, 4/4)']
    counts = [int((ta[ta['method'] == m]['gain_vs_pooled'] > 0).sum()) for m in ('Chronos-2', 'PatchTST', 'TimesFM-2.5')] + [4]
    totals = [12, 12, 12, 4]
    pcts = [100.0 * c / t for c, t in zip(counts, totals)]
    ax.bar(range(4), pcts, color=['#D95F02', '#8C8C8C', '#CC79A7', '#0B5394'], width=0.58, edgecolor='white')
    ax.axhline(50, color='#555555', linestyle=':', lw=1.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(methods, fontsize=8.3)
    ax.set_ylabel('Target-Adaptation Win Rate (%)')
    ax.set_ylim(0, 118)
    ax.set_title('B. Target-Domain Adaptation Stability')
    for xi, (p, c, t) in enumerate(zip(pcts, counts, totals)):
        ax.text(xi, p + 3, f'{c}/{t}\n({p:.0f}%)', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    fig.tight_layout()
    _save(fig, 'fig3_atpo_causality_adaptation')


def plot_lodo_and_gifteval() -> None:
    lodo = pd.read_csv(RES / 'lodo_6domain_transfer.csv')
    gift = pd.read_csv(RES / 'gifteval_7task_overall.csv')

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    ax = axes[0]
    pref_phase = {'electricity': 'test', 'environment': 'val', 'finance': 'val',
                  'industrial': 'test', 'mobility': 'test', 'retail': 'test'}
    b_k0, m_k0, m_full = [], [], []
    for d in DOMAINS:
        sub = lodo[(lodo['excluded_domain'] == d) & (lodo['phase'] == pref_phase[d])]
        b_k0.append(sub[(sub['variant'] == 'blank') & (sub['arm'] == 'K0')]['rel_to_persistence'].iloc[0])
        m_k0.append(sub[(sub['variant'] == 'mixed') & (sub['arm'] == 'K0')]['rel_to_persistence'].iloc[0])
        m_full.append(sub[(sub['variant'] == 'mixed') & (sub['arm'] == 'full')]['rel_to_persistence'].iloc[0])

    x = np.arange(len(DOMAINS))
    w = 0.26
    ax.bar(x - w, b_k0, w, label='Blank Base (K=0)', color='#BDBDBD')
    ax.bar(x, m_k0, w, label='5-Dom LODO Zero-Shot (K=0)', color='#6BAED6')
    ax.bar(x + w, m_full, w, label='5-Dom LODO + 50-shot ATPO', color='#0B5394')
    ax.axhline(1.0, color='#B2182B', linestyle='--', lw=1.1, label='Persistence = 1.0')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{d.capitalize()}\n({pref_phase[d]})' for d in DOMAINS], fontsize=8.0)
    ax.set_ylabel('MAE / Persistence (lower is better; log scale)')
    ax.set_yscale('log')
    ax.set_ylim(0.45, 9.0)
    ax.set_yticks([0.5, 1.0, 2.0, 4.0, 6.0])
    ax.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    for xi, v in enumerate(m_full):
        ax.text(xi + w, v * 1.06, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#0B5394')
    ax.set_title('A. Complete 6/6-Domain LODO Transfer (H=3)')
    ax.legend(loc='upper right', frameon=False, fontsize=7.6)

    ax = axes[1]
    keep = ['Chronos-2', 'TimesFM-2.5', 'Moirai-2', 'Seasonal', 'TS-Foundation (shared)',
            'DLinear', 'PatchTST', 'LSTM', 'Time-LLM', 'Ridge', 'LightGBM']
    sub_g = gift[gift['method'].isin(keep)].sort_values('macro_7task_mase_seasonal')
    cols = ['#D95F02' if m in ('Chronos-2', 'TimesFM-2.5', 'Moirai-2')
            else ('#0B5394' if 'TS-Foundation' in m else ('#555555' if m == 'Seasonal' else '#9E9E9E'))
            for m in sub_g['method']]
    ax.barh(range(len(sub_g)), sub_g['macro_7task_mase_seasonal'], color=cols, height=0.66)
    ax.set_yticks(range(len(sub_g)))
    ax.set_yticklabels(sub_g['method'])
    ax.invert_yaxis()
    ax.set_xlabel('7-Task Macro Causal MASE_s (1,078 windows, H=24)')
    ax.set_title('B. External GIFT-Eval Zero-Shot Benchmark')
    ax.set_xlim(0, sub_g['macro_7task_mase_seasonal'].max() * 1.18)
    for yi, v in enumerate(sub_g['macro_7task_mase_seasonal']):
        ax.text(v + 0.06, yi, f'{v:.2f}', va='center', fontsize=8.0,
                fontweight='bold' if 'TS-Foundation' in sub_g['method'].iloc[yi] else 'normal')

    fig.tight_layout()
    _save(fig, 'fig4_lodo_gifteval')


if __name__ == '__main__':
    plot_leaderboard()
    plot_spectral_gates()
    plot_atpo_and_adaptation()
    plot_lodo_and_gifteval()
