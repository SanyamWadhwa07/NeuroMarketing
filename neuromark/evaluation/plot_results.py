"""
plot_results.py -- Generate comprehensive result plots from loso_summary.csv.

Usage:
    cd neuromark
    python evaluation/plot_results.py
    python evaluation/plot_results.py --results-dir results --out-dir results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import CONFIG


def load_results(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[~df['subject'].str.match(r'^(MEAN|STD|W_MEAN)', na=False)].copy()
    for col in ['auc', 'f1_buy', 'bal_acc', 'precision', 'recall', 'n_buy', 'n_total']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df['buy_rate'] = df['n_buy'] / df['n_total']
    return df


def plot_auc_sorted(df: pd.DataFrame, out_dir: str) -> None:
    """Sorted AUC bar chart with colour gradient."""
    d = df.sort_values('auc', ascending=False).reset_index(drop=True)
    mean_auc = df['auc'].mean()

    fig, ax = plt.subplots(figsize=(14, 4.5))
    cmap = plt.cm.RdYlGn
    norm_vals = (d['auc'] - d['auc'].min()) / (d['auc'].max() - d['auc'].min() + 1e-8)
    colors = [cmap(v) for v in norm_vals]

    bars = ax.bar(range(len(d)), d['auc'], color=colors, edgecolor='white', linewidth=0.5)
    ax.axhline(mean_auc, color='#1565C0', linestyle='--', linewidth=1.8,
               label=f'Mean AUC = {mean_auc:.3f}')
    ax.axhline(0.5, color='#888', linestyle=':', linewidth=1.2, label='Chance (0.5)')

    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d['subject'].tolist(), rotation=45, ha='right', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('AUC-ROC', fontsize=11)
    ax.set_title('NeuroMktNet — Per-Subject LOSO AUC (41 subjects, sorted)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)

    for bar, auc_val in zip(bars, d['auc']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                f'{auc_val:.2f}', ha='center', va='bottom', fontsize=6.5)

    plt.tight_layout()
    out = os.path.join(out_dir, 'auc_sorted.png')
    plt.savefig(out, dpi=130)
    plt.close()
    print(f'  Saved: {out}')


def plot_metrics_overview(df: pd.DataFrame, out_dir: str) -> None:
    """4-panel overview: AUC histogram, box plots, scatter, buy rate distribution."""
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.3)

    metrics = ['auc', 'f1_buy', 'bal_acc', 'precision', 'recall']
    labels  = ['AUC', 'F1 (Buy)', 'Bal. Acc', 'Precision', 'Recall']
    colors  = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

    # Panel 1: AUC histogram
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df['auc'], bins=14, color='#2196F3', edgecolor='white', alpha=0.85)
    ax1.axvline(df['auc'].mean(), color='red', linestyle='--', linewidth=1.8,
                label=f'Mean = {df["auc"].mean():.3f}')
    ax1.axvline(0.5, color='gray', linestyle=':', linewidth=1.2, label='Chance')
    ax1.set_xlabel('AUC-ROC', fontsize=10)
    ax1.set_ylabel('Number of subjects', fontsize=10)
    ax1.set_title('AUC Distribution Across 41 Subjects', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8)

    # Panel 2: Box plot of all metrics
    ax2 = fig.add_subplot(gs[0, 1])
    data_box = [df[m].dropna().values for m in metrics]
    bp = ax2.boxplot(data_box, patch_artist=True, notch=False,
                     medianprops=dict(color='black', linewidth=2))
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.axhline(0.5, color='gray', linestyle=':', linewidth=1.0, label='Chance')
    ax2.set_xticks(range(1, len(metrics) + 1))
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel('Score', fontsize=10)
    ax2.set_title('Metric Distributions (Box Plots)', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=8)

    # Panel 3: AUC vs buy rate scatter
    ax3 = fig.add_subplot(gs[1, 0])
    sc = ax3.scatter(df['buy_rate'] * 100, df['auc'],
                     c=df['auc'], cmap='RdYlGn', vmin=0.3, vmax=0.9,
                     s=60, edgecolors='black', linewidth=0.4, alpha=0.85)
    for _, row in df.iterrows():
        ax3.annotate(row['subject'], (row['buy_rate'] * 100, row['auc']),
                     fontsize=5.5, ha='left', va='bottom',
                     xytext=(2, 2), textcoords='offset points')
    ax3.axhline(0.5, color='gray', linestyle=':', linewidth=1.0)
    ax3.set_xlabel('Buy Rate in Test Fold (%)', fontsize=10)
    ax3.set_ylabel('AUC-ROC', fontsize=10)
    ax3.set_title('AUC vs. Buy Rate per Subject', fontsize=11, fontweight='bold')
    plt.colorbar(sc, ax=ax3, label='AUC')

    # Panel 4: Per-subject metric heatmap (top 15 + bottom 5 by AUC)
    ax4 = fig.add_subplot(gs[1, 1])
    plot_df = df.sort_values('auc', ascending=False).reset_index(drop=True)
    heatmap_data = plot_df[metrics].values.T   # (5, n_subjects)
    im = ax4.imshow(heatmap_data, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax4.set_yticks(range(len(metrics)))
    ax4.set_yticklabels(labels, fontsize=9)
    ax4.set_xticks(range(len(plot_df)))
    ax4.set_xticklabels(plot_df['subject'].tolist(), rotation=90, fontsize=6)
    ax4.set_title('Metric Heatmap (Subjects sorted by AUC)', fontsize=11, fontweight='bold')
    plt.colorbar(im, ax=ax4, shrink=0.8)

    fig.suptitle('NeuroMktNet — LOSO Evaluation Summary (41 Subjects)', fontsize=13,
                 fontweight='bold', y=1.01)
    out = os.path.join(out_dir, 'metrics_overview.png')
    plt.savefig(out, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


def plot_radar(df: pd.DataFrame, out_dir: str) -> None:
    """Radar chart comparing NeuroMktNet mean metrics vs baselines."""
    metrics = ['AUC', 'F1 (Buy)', 'Bal. Acc', 'Precision', 'Recall']
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    neuromark_vals  = [df['auc'].mean(), df['f1_buy'].mean(), df['bal_acc'].mean(),
                       df['precision'].mean(), df['recall'].mean()]
    # neurogaze LOSO-7 baseline values from original results
    neurogaze_vals  = [0.611, 0.283, 0.645, 0.239, 0.579]
    # neuma_project within-subject baseline values
    neuma_vals      = [0.576, 0.323, 0.678, None, 0.714]
    neuma_vals_plot = [v if v is not None else 0.0 for v in neuma_vals]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    def _plot_series(vals, label, color, lw=2, ls='-'):
        v = vals + vals[:1]
        ax.plot(angles, v, color=color, linewidth=lw, linestyle=ls, label=label)
        ax.fill(angles, v, color=color, alpha=0.12)

    _plot_series(neuromark_vals, f'NeuroMktNet (41 subj)', '#2196F3', lw=2.5)
    _plot_series(neurogaze_vals, 'neurogaze (7 subj)',     '#FF9800', lw=1.8, ls='--')
    _plot_series(neuma_vals_plot,'neuma_project (7 subj)', '#4CAF50', lw=1.5, ls=':')

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), metrics, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title('Model Comparison — Mean Metrics', fontsize=12, fontweight='bold', pad=18)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)

    plt.tight_layout()
    out = os.path.join(out_dir, 'radar_comparison.png')
    plt.savefig(out, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


def plot_precision_recall_scatter(df: pd.DataFrame, out_dir: str) -> None:
    """Precision vs Recall per subject, sized by n_total."""
    fig, ax = plt.subplots(figsize=(8, 6))

    sizes = (df['n_total'].fillna(20) / df['n_total'].max() * 300 + 30).values
    sc = ax.scatter(df['recall'], df['precision'],
                    s=sizes, c=df['auc'], cmap='RdYlGn', vmin=0.3, vmax=0.9,
                    edgecolors='black', linewidth=0.5, alpha=0.85)

    for _, row in df.iterrows():
        ax.annotate(row['subject'], (row['recall'], row['precision']),
                    fontsize=6.5, ha='left', va='bottom',
                    xytext=(3, 2), textcoords='offset points')

    cb = plt.colorbar(sc, ax=ax)
    cb.set_label('AUC-ROC', fontsize=10)

    ax.set_xlabel('Recall (Buy)', fontsize=11)
    ax.set_ylabel('Precision (Buy)', fontsize=11)
    ax.set_title('Precision–Recall per Subject\n(marker size ∝ test set size; colour = AUC)',
                 fontsize=11, fontweight='bold')
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(-0.02, 1.08)

    # F1 iso-curves
    r_grid = np.linspace(0.01, 1.0, 300)
    for f1_target in [0.3, 0.5, 0.7, 0.9]:
        p_grid = f1_target * r_grid / (2 * r_grid - f1_target + 1e-9)
        mask = (p_grid > 0) & (p_grid <= 1.0)
        ax.plot(r_grid[mask], p_grid[mask], 'k--', linewidth=0.6, alpha=0.35)
        idx = mask.nonzero()[0]
        if len(idx):
            ax.text(r_grid[idx[-1]], p_grid[idx[-1]] + 0.02,
                    f'F1={f1_target}', fontsize=7, color='gray')

    plt.tight_layout()
    out = os.path.join(out_dir, 'precision_recall_scatter.png')
    plt.savefig(out, dpi=130)
    plt.close()
    print(f'  Saved: {out}')


def plot_epoch_count(df: pd.DataFrame, out_dir: str) -> None:
    """Bar chart of test-fold epoch counts coloured by buy rate."""
    d = df.sort_values('n_total', ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 4))

    cmap = plt.cm.YlOrRd
    colors = [cmap(r) for r in d['buy_rate'].fillna(0)]

    ax.bar(range(len(d)), d['n_total'], color=colors, edgecolor='white', linewidth=0.5,
           label='Total epochs')
    buy_bars = ax.bar(range(len(d)), d['n_buy'], color='#c62828', alpha=0.7,
                      edgecolor='white', linewidth=0.5, label='Buy epochs')

    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d['subject'].tolist(), rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Epoch count', fontsize=10)
    ax.set_title('Test-Fold Epoch Counts per Subject (red = buy epochs)', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Buy rate')

    plt.tight_layout()
    out = os.path.join(out_dir, 'epoch_counts.png')
    plt.savefig(out, dpi=130)
    plt.close()
    print(f'  Saved: {out}')


def print_summary(df: pd.DataFrame) -> None:
    metrics = ['auc', 'f1_buy', 'bal_acc', 'precision', 'recall']
    print()
    print('=' * 60)
    print('  NeuroMktNet LOSO Summary')
    print('=' * 60)
    print(f'  Subjects evaluated : {len(df)}')
    print(f'  Total test epochs  : {int(df["n_total"].sum())}')
    print(f'  Total buy epochs   : {int(df["n_buy"].sum())}')
    print(f'  Overall buy rate   : {df["n_buy"].sum()/df["n_total"].sum():.1%}')
    print()
    print(f'  {"Metric":<14} {"Mean":>8} {"Std":>8} {"Min":>8} {"Max":>8}')
    print(f'  {"-"*50}')
    for m in metrics:
        v = df[m]
        print(f'  {m:<14} {v.mean():>8.3f} {v.std():>8.3f} {v.min():>8.3f} {v.max():>8.3f}')
    print()
    top5 = df.nlargest(5, 'auc')[['subject', 'auc', 'f1_buy', 'bal_acc']]
    print(f'  Top 5 subjects by AUC:')
    for _, r in top5.iterrows():
        print(f'    {r["subject"]:6}  AUC={r["auc"]:.3f}  F1={r["f1_buy"]:.3f}  BalAcc={r["bal_acc"]:.3f}')
    print()
    bot5 = df.nsmallest(5, 'auc')[['subject', 'auc', 'f1_buy', 'bal_acc']]
    print(f'  Bottom 5 subjects by AUC:')
    for _, r in bot5.iterrows():
        print(f'    {r["subject"]:6}  AUC={r["auc"]:.3f}  F1={r["f1_buy"]:.3f}  BalAcc={r["bal_acc"]:.3f}')
    print('=' * 60)


def main():
    parser = argparse.ArgumentParser(description='Generate NeuroMktNet result plots')
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results'))
    parser.add_argument('--out-dir',     default=None)
    args = parser.parse_args()

    results_dir = os.path.realpath(args.results_dir)
    out_dir     = os.path.realpath(args.out_dir) if args.out_dir else results_dir
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, 'loso_summary.csv')
    if not os.path.exists(csv_path):
        print(f'ERROR: {csv_path} not found. Run train.py first.')
        sys.exit(1)

    df = load_results(csv_path)
    print_summary(df)

    print('\nGenerating plots...')
    plot_auc_sorted(df, out_dir)
    plot_metrics_overview(df, out_dir)
    plot_radar(df, out_dir)
    plot_precision_recall_scatter(df, out_dir)
    plot_epoch_count(df, out_dir)
    print('\nAll plots saved to:', out_dir)


if __name__ == '__main__':
    main()
