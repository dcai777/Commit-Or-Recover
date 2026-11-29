#!/usr/bin/env python3
"""Pool Phase C seeds (docs/closed_loop_plan.md, Step 5): paired differences per (route, seed),
95% CI from a route-cluster bootstrap. Reads per_route.csv from closed_loop_eval.py outputs.
Usage: python analysis/closed_loop_pool.py analysis/data/closed_loop/eval_all_s100 eval_all_s200 ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M = ['collision', 'collision_vehicle', 'ds', 'success', 'deadlock', 'rc', 'duration_game']
frames = []
for p in sys.argv[1:]:
  d = pd.read_csv(Path(p) / 'per_route.csv', dtype={'route': str})
  d['seed'] = d['condition'].str.extract(r'seed(\d+)')[0]
  d['cond'] = d['condition'].str.extract(r'cl_(\w+?)_all')[0]
  frames.append(d)
d = pd.concat(frames, ignore_index=True)
d = d.drop_duplicates(['cond', 'seed', 'route'])
rng = np.random.default_rng(0)
routes = d['route'].unique()


def paired(a, b, m):
  x = d[d.cond == a].set_index(['seed', 'route'])[m]
  y = d[d.cond == b].set_index(['seed', 'route'])[m]
  j = x.index.intersection(y.index)
  diff = (x.loc[j] - y.loc[j]).astype(float)
  per_route = diff.groupby(level='route').agg(['sum', 'count'])
  s, c = per_route['sum'].to_numpy(), per_route['count'].to_numpy()
  bs = []
  for _ in range(5000):
    i = rng.integers(0, len(s), len(s))
    bs.append(s[i].sum() / c[i].sum())
  return diff.mean(), np.quantile(bs, .025), np.quantile(bs, .975), len(j)


print('== means (all seeds available per condition)')
agg = d.groupby('cond').agg(runs=('route', 'size'), seeds=('seed', 'nunique'), **{m: (m, 'mean') for m in M})
tot = d.groupby('cond')[['onsets', 'onsets_false', 'onsets_justified', 'moving_min', 'contacts_during_intervention',
                         'rear_end_during_intervention', 'rear_end']].sum()
agg['onsets/min'] = tot['onsets'] / tot['moving_min']
agg['false/min'] = tot['onsets_false'] / tot['moving_min']
agg['justified'] = tot['onsets_justified'] / tot['onsets'].clip(lower=1)
agg['harm_contacts'] = tot['contacts_during_intervention']
agg['harm_rear'] = tot['rear_end_during_intervention']
agg['rear_end'] = tot['rear_end']
pd.set_option('display.width', 250)
print(agg.round(3).to_string())
c = d.groupby('cond')['collision'].mean()
if 'c6' in c:
  print('\n== share of C0->C6 collision gap closed:',
        {k: f"{100*(c['c0']-c[k])/(c['c0']-c['c6']):.0f}%" for k in c.index})
print('\n== paired differences (mean [95% route-bootstrap CI], n pairs)')
for a, b in [('c3', 'c0'), ('c5', 'c0'), ('c6', 'c0'), ('c3', 'c5'), ('c3brake', 'c0'), ('c3brake', 'c5'),
             ('c3brake', 'c3'), ('c1', 'c0'), ('c3', 'c1')]:
  if a in set(d.cond) and b in set(d.cond):
    out = {m: '%+.3f [%+.3f,%+.3f]' % paired(a, b, m)[:3] for m in ['collision', 'collision_vehicle', 'ds', 'success', 'deadlock']}
    print(f'{a}-{b} (n={paired(a, b, "ds")[3]}):', out)
d.to_csv(Path(sys.argv[1]).parent / 'phase_c_per_route.csv', index=False)
