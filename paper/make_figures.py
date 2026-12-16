#!/usr/bin/env python3
"""Vector (PDF) figures for the paper, read directly from the result files in paper/data and docs/closed_loop.

Run from the repo root:
  uv run --no-project --with numpy --with pandas --with matplotlib python paper/make_figures.py
"""
import json
import os
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'paper' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.titlesize': 8})
BLUE, ORANGE, GREY = '#2c6fbb', '#e07b28', '#9a9a9a'
PREVIEW = os.environ.get('PREVIEW_DIR')  # optional PNG copies (README uses PREVIEW_DIR=paper/figures)


def save(fig, name):
  fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
  if PREVIEW:
    fig.savefig(Path(PREVIEW) / f'{name}.png', bbox_inches='tight', dpi=200)
  plt.close(fig)

# ---------------------------------------------------------------- Fig. 2: collision mechanisms
MECH = [('detected, no timely reaction (committed)', 'Detected, no reaction'),
        ('detected, reacted too late', 'Detected, reacted late'),
        ('perception miss', 'Not detected'),
        ('static object (TF++ has no box class)', 'Static object'),
        ('struck by other (ego slow / from behind)', 'Struck by other')]
COLORS = ['#b2182b', '#ef8a62', '#67a9cf', '#999999', '#d9d9d9']
pol = {'TF++': 'paper/data/tfpp_seed100_collision_summary.json',
       'DriveTransformer': 'paper/data/drivetransformer_seed100_collision_summary.json'}
fig, ax = plt.subplots(figsize=(3.4, 1.35))
for i, (name, p) in enumerate(pol.items()):
  f = [x for x in json.load(open(REPO / p))['failures'] if x.get('first') == 'collision']
  c = Counter(x['mechanism'] for x in f)
  left = 0.0
  for (key, lab), col in zip(MECH, COLORS):
    share = 100 * c.get(key, 0) / len(f)
    ax.barh(i, share, left=left, color=col, edgecolor='white', linewidth=0.5, label=lab if i == 0 else None)
    if share >= 7:
      ax.text(left + share / 2, i, f'{share:.0f}', ha='center', va='center', fontsize=7,
              color='white' if col in ('#b2182b', '#67a9cf', '#999999') else 'black')
    left += share
  ax.text(101, i, f'n={len(f)}', va='center', fontsize=7)
ax.set_yticks([0, 1], list(pol))
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel('Share of collisions (%)')
ax.legend(ncol=3, fontsize=6, frameon=False, loc='lower center', bbox_to_anchor=(0.45, 1.0),
          handlelength=1, columnspacing=0.8)
save(fig, 'fig_mechanism')

# ---------------------------------------------------------------- Fig. 3: feature-group ablation
fg = pd.read_csv(REPO / 'paper' / 'data' / 'feature_groups.csv')
groups = [g for g in fg['group'].unique() if g != 'All groups']
fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
for ax, setting, title in zip(axes, ('alone', 'drop'),
                              ('(a) One group alone: AUROC', '(b) Full model minus one group: change in AUROC')):
  for j, (p, col) in enumerate((('TF++', BLUE), ('DriveTransformer', ORANGE))):
    sub = fg[(fg['policy'] == p) & (fg['setting'] == setting)].set_index('group').reindex(groups)
    full = fg[(fg['policy'] == p) & (fg['group'] == 'All groups')]['auroc'].iloc[0]
    vals = sub['auroc'] if setting == 'alone' else sub['auroc'] - full
    y = [k + (j - 0.5) * 0.36 for k in range(len(groups))]
    ax.barh(y, vals.fillna(0), height=0.34, color=col, label=p)
    for yy, v in zip(y, vals):
      if pd.isna(v):
        ax.text(0.505 if setting == 'alone' else 0.001, yy, 'n/a: no speed distribution', va='center', fontsize=6,
                color='#555555')
  if setting == 'alone':
    ax.set_xlim(0.5, 0.85)
    ax.axvline(0.5, color='black', lw=0.5)
  else:
    ax.axvline(0, color='black', lw=0.5)
  ax.set_title(title, loc='left')
axes[0].set_yticks(range(len(groups)), groups)
axes[0].invert_yaxis()
fig.tight_layout(rect=(0, 0, 1, 0.9))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=2, fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.0))
save(fig, 'fig_feature_groups')

# ---------------------------------------------------------------- Fig. 4: closed loop
means = pd.read_csv(REPO / 'docs/closed_loop/means.csv').set_index('cond')
seeds = pd.read_csv(REPO / 'docs/closed_loop/per_seed_collision.csv').set_index('cond')
order = [('c0', 'None\n(C0)'), ('c5', 'Random\n(C5)'), ('c1', 'Speed-only\n(C1)'), ('c3', 'Monitor,\ncap (C3)'),
         ('c3brake', 'Monitor,\nbrake (C3b)'), ('c6', 'GT oracle\n(C6)')]
cols = [GREY, GREY, GREY, BLUE, BLUE, '#4d4d4d']
fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.8))
for ax, metric, lab in ((axes[0], 'collision', 'Routes with a collision (%)'),
                        (axes[1], 'deadlock', 'Routes ending in deadlock (%)')):
  x = range(len(order))
  ax.bar(x, [100 * means.loc[c, metric] for c, _ in order], color=cols, width=0.65)
  if metric == 'collision':
    for k, (c, _) in enumerate(order):
      ax.scatter([k] * 3, 100 * seeds.loc[c, ['100', '200', '300']].to_numpy(), s=7, color='black', zorder=3)
  for k, (c, _) in enumerate(order):
    top = 100 * means.loc[c, metric]
    if metric == 'collision':
      top = max(top, 100 * seeds.loc[c, ['100', '200', '300']].max())
    ax.text(k, top + 0.5, f'{100 * means.loc[c, metric]:.1f}', ha='center', va='bottom', fontsize=6.5)
  ax.set_xticks(list(x), [l for _, l in order], fontsize=6)
  ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
  ax.set_ylabel(lab)
fig.tight_layout()
save(fig, 'fig_closed_loop')
print('wrote', sorted(p.name for p in OUT.glob('*.pdf')))
