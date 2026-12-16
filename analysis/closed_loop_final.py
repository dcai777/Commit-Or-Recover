"""Final closed-loop analysis over every full-suite run (220 routes x seeds).

Reads the per-route tables written by closed_loop_eval.py into analysis/data/closed_loop/eval_*_seed*/,
pools all conditions and seeds, and writes analysis/data/closed_loop/final/{summary.md, means.csv, diffs.csv}.
Paired differences use only route-seed pairs present in both conditions; 95% CIs come from a bootstrap that
resamples routes (all seeds of a route move together).

    python analysis/closed_loop_final.py
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT_ROOT = Path(__file__).resolve().parent / 'data' / 'closed_loop'
OUT = OUT_ROOT / 'final'
NAMES = {'c0': 'C0 none', 'c1': 'C1 speed-only', 'c3': 'C3 monitor (cap)', 'c3brake': 'C3brake monitor (brake)',
         'c5': 'C5 random', 'c6': 'C6 oracle'}
ORDER = ['c0', 'c5', 'c1', 'c3', 'c3brake', 'c6']
RATES = ['collision', 'collision_vehicle', 'success', 'deadlock']  # shown in percentage points
METRICS = RATES + ['ds', 'duration_game']
PAIRS = [('c3', 'c0'), ('c3', 'c5'), ('c5', 'c0'), ('c6', 'c0'), ('c6', 'c3'), ('c1', 'c0'), ('c3', 'c1'),
         ('c1', 'c5'), ('c3brake', 'c0'), ('c3brake', 'c3')]
N_BOOT = 2000


def load():
  frames = []
  for f in glob.glob(str(OUT_ROOT / 'eval_*_seed*' / 'per_route.csv')):
    d = pd.read_csv(f)
    d = d[d.condition.str.contains('_all_seed')]
    frames.append(d)
  d = pd.concat(frames, ignore_index=True)
  m = d.condition.str.extract(r'cl_(c\w+?)_all_seed(\d+)')
  d['cond'], d['seed'] = m[0], m[1].astype(int)
  return d.drop_duplicates(['cond', 'seed', 'route']).reset_index(drop=True)


def paired_diff(d, a, b, k, rng):
  x = d[d.cond == a].set_index(['route', 'seed'])[k]
  y = d[d.cond == b].set_index(['route', 'seed'])[k]
  diff = (x - y).dropna()
  routes = diff.index.get_level_values(0)
  uniq = routes.unique()
  groups = [np.flatnonzero(routes == r) for r in uniq]
  vals = diff.values
  boots = []
  for _ in range(N_BOOT):
    pick = rng.integers(0, len(uniq), len(uniq))
    boots.append(vals[np.concatenate([groups[i] for i in pick])].mean())
  lo, hi = np.percentile(boots, [2.5, 97.5])
  return vals.mean(), lo, hi, len(vals), sorted(set(diff.index.get_level_values(1)))


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  d = load()
  conds = [c for c in ORDER if c in set(d.cond)]
  seeds = d.groupby('cond').seed.unique().apply(sorted)

  means = d.groupby('cond')[METRICS].mean().reindex(conds)
  ev = d.groupby('cond')[['onsets', 'onsets_justified', 'moving_min', 'rear_end',
                          'contacts_during_intervention']].sum().reindex(conds)
  means['onsets_per_min'] = ev.onsets / ev.moving_min
  means['justified_share'] = ev.onsets_justified / ev.onsets.replace(0, np.nan)
  means['rear_end_per_100_routes'] = 100 * ev.rear_end / d.groupby('cond').size().reindex(conds)
  grp = d.groupby(['cond', 'group']).collision.mean().unstack().reindex(conds)
  means['collision_crash_group'] = grp.get('crash')
  means['collision_pass_group'] = grp.get('pass')
  means['seeds'] = [','.join(map(str, seeds[c])) for c in conds]
  means.to_csv(OUT / 'means.csv')

  per_seed = d.groupby(['cond', 'seed']).collision.mean().unstack().reindex(conds)
  per_seed.to_csv(OUT / 'per_seed_collision.csv')

  rng = np.random.default_rng(0)
  rows = []
  for a, b in PAIRS:
    if a not in conds or b not in conds:
      continue
    for k in METRICS:
      est, lo, hi, n, s = paired_diff(d, a, b, k, rng)
      sc = 100 if k in RATES else 1
      rows.append(dict(a=a, b=b, metric=k, est=est * sc, lo=lo * sc, hi=hi * sc, n_pairs=n,
                       seeds=','.join(map(str, s)), sig=(lo > 0) or (hi < 0)))
  diffs = pd.DataFrame(rows)
  diffs.to_csv(OUT / 'diffs.csv', index=False)

  # Share of the oracle's collision reduction captured by each monitor (same route-seed pairs, bootstrap CI).
  share = {}
  if 'c6' in conds:
    for c in [x for x in ('c3', 'c3brake', 'c1', 'c5') if x in conds]:
      w = d[d.cond.isin(['c0', c, 'c6'])].pivot_table(index=['route', 'seed'], columns='cond',
                                                       values='collision').dropna()
      gain_c, gain_o = (w[c] - w['c0']).values, (w['c6'] - w['c0']).values
      routes = w.index.get_level_values(0)
      uniq = routes.unique()
      groups = [np.flatnonzero(routes == r) for r in uniq]
      bs = []
      for _ in range(N_BOOT):
        ii = np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))])
        bs.append(gain_c[ii].mean() / gain_o[ii].mean())
      share[c] = (gain_c.mean() / gain_o.mean(), *np.percentile(bs, [2.5, 97.5]))

  pd.DataFrame(share, index=['share', 'lo', 'hi']).T.to_csv(OUT / 'oracle_share.csv')

  def pct(v):
    return f'{100 * v:.1f}%'

  lines = ['# Closed-loop final results', '',
           f'Routes per run: 220. Seeds per condition: '
           + '; '.join(f'{NAMES[c]} = {means.seeds[c]}' for c in conds) + '.', '',
           '## Means (pooled over seeds)', '',
           '| | ' + ' | '.join(NAMES[c] for c in conds) + ' |', '|---|' + '---|' * len(conds)]
  table = [('Any collision', 'collision', pct), ('Vehicle collision', 'collision_vehicle', pct),
           ('Driving score', 'ds', lambda v: f'{v:.1f}'), ('Success', 'success', pct),
           ('Deadlock', 'deadlock', pct), ('Route time (game s)', 'duration_game', lambda v: f'{v:.1f}'),
           ('Alarm onsets / min', 'onsets_per_min', lambda v: f'{v:.1f}'),
           ('Justified alarms', 'justified_share', lambda v: '–' if pd.isna(v) else pct(v)),
           ('Crash-group collision', 'collision_crash_group', pct),
           ('Pass-group collision', 'collision_pass_group', pct),
           ('Rear-ends / 100 routes', 'rear_end_per_100_routes', lambda v: f'{v:.1f}')]
  for label, k, f in table:
    lines.append(f'| {label} | ' + ' | '.join(f(means.loc[c, k]) for c in conds) + ' |')
  lines += ['', '## Collision rate per seed', '',
            '| | ' + ' | '.join(str(s) for s in per_seed.columns) + ' |', '|---|' + '---|' * len(per_seed.columns)]
  for c in conds:
    lines.append(f'| {NAMES[c]} | ' + ' | '.join('–' if pd.isna(v) else pct(v) for v in per_seed.loc[c]) + ' |')
  lines += ['', '## Paired differences (A − B; pp for rates; 95% route-bootstrap CI; * = CI excludes 0)', '',
            '| A − B | seeds | collision | DS | success | deadlock | route time (s) |', '|---|---|---|---|---|---|---|']
  for (a, b), g in diffs.groupby(['a', 'b'], sort=False):
    g = g.set_index('metric')
    cell = lambda k: f"{g.est[k]:+.1f} [{g.lo[k]:+.1f}, {g.hi[k]:+.1f}]{'*' if g.sig[k] else ''}"
    lines.append(f'| {NAMES[a]} − {NAMES[b]} | {g.seeds.iloc[0]} | ' + ' | '.join(
        cell(k) for k in ['collision', 'ds', 'success', 'deadlock', 'duration_game']) + ' |')
  if share:
    lines += ['', '## Share of the oracle (C6) collision reduction captured', '']
    lines += [f'- {NAMES[c]}: {100 * s:.0f}% [{100 * lo:.0f}%, {100 * hi:.0f}%]' for c, (s, lo, hi) in share.items()]
  (OUT / 'summary.md').write_text('\n'.join(lines) + '\n')
  print('\n'.join(lines))


if __name__ == '__main__':
  main()
