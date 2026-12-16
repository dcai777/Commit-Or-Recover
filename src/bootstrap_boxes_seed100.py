#!/usr/bin/env python3
"""Paired route bootstrap: monitor with vs without the plan-vs-own-boxes features, seed 100, both policies.

Same data, model, CV, smoothing and thresholds (2 false-alarm onsets per minute) as feature_groups.py.
Each failure route has one collision, so resampling routes resamples collisions and normal driving together.
Thresholds are kept fixed inside the bootstrap.

Run:  uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib \
        python src/bootstrap_boxes_seed100.py
Output: results/bootstrap_boxes_seed100.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / 'src', REPO / 'analysis'):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from monitor_fp import BOX, MOVING  # noqa: E402
import dt_monitor as dm  # noqa: E402
from feature_groups import GROUPS, POLICIES, prepare  # noqa: E402

N_BOOT = 2000


def oof_scores(d, cols, splits):
  from sklearn.ensemble import HistGradientBoostingClassifier
  y = d['label_3s'].to_numpy()
  X = d[cols].astype(float).to_numpy()
  oof = np.full(len(y), np.nan)
  for tr, te in splits:
    oof[te] = HistGradientBoostingClassifier(**dm.PARAMS).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
  return oof


def leads(d, proc, thr):
  """Lead time of the earliest alarm in the 3 s before each failure (0 if none), per failure route."""
  ttf = d['time_to_failure'].to_numpy()
  pre = d.assign(alarm=proc >= thr)[(ttf >= 0) & (ttf <= dm.HORIZON)]
  out = {}
  for rid, s in pre.groupby('route_id'):
    out[rid] = s.loc[s['alarm'], 'time_to_failure'].max() if s['alarm'].any() else 0.0
  return pd.Series(out)


def main():
  from sklearn.metrics import roc_auc_score
  from sklearn.model_selection import GroupKFold
  rng = np.random.default_rng(0)
  rows = []
  for pol, path in POLICIES.items():
    d = prepare(path).reset_index(drop=True)
    y = d['label_3s'].to_numpy()
    routes = d['route_id'].astype(str).to_numpy()
    splits = list(GroupKFold(n_splits=5).split(d, y, routes))
    full = [c for g in GROUPS.values() for c in g]
    nobox = [c for c in full if c not in BOX]
    ttf = d['time_to_failure'].to_numpy()
    normal = (np.isnan(ttf) | (ttf > 6)) & (d['ego_speed'].to_numpy() > MOVING)
    res = {}
    for name, cols in (('boxes', full), ('no_boxes', nobox)):
      oof = oof_scores(d, cols, splits)
      proc = dm.ema(d, oof)
      thr = dm.thr_for_rate(d, normal, proc, 2.0)
      res[name] = (oof, leads(d, proc, thr))
    # failures counted as in dt_monitor.warned: routes with moving steps within 6 s of the failure
    fails = sorted(d.loc[(ttf >= 0) & (ttf <= 6), 'route_id'].unique())
    la = res['boxes'][1].reindex(fails).fillna(0.0)
    lb = res['no_boxes'][1].reindex(fails).fillna(0.0)
    uniq = np.unique(routes)
    idx_by_route = {r: np.flatnonzero(routes == r) for r in uniq}
    est = {'auroc': roc_auc_score(y, res['boxes'][0]) - roc_auc_score(y, res['no_boxes'][0]),
           'warned_1s': float(np.mean(la >= 1) - np.mean(lb >= 1)),
           'warned_2s': float(np.mean(la >= 2) - np.mean(lb >= 2))}
    boots = {k: [] for k in est}
    fail_set = set(fails)
    for _ in range(N_BOOT):
      samp = rng.choice(uniq, size=len(uniq), replace=True)
      ix = np.concatenate([idx_by_route[r] for r in samp])
      if y[ix].min() == y[ix].max():
        continue
      boots['auroc'].append(roc_auc_score(y[ix], res['boxes'][0][ix]) - roc_auc_score(y[ix], res['no_boxes'][0][ix]))
      fs = [r for r in samp if r in fail_set]
      a, b = la.reindex(fs).to_numpy(), lb.reindex(fs).to_numpy()
      boots['warned_1s'].append(float(np.mean(a >= 1) - np.mean(b >= 1)))
      boots['warned_2s'].append(float(np.mean(a >= 2) - np.mean(b >= 2)))
    for k, v in est.items():
      lo, hi = np.percentile(boots[k], [2.5, 97.5])
      rows.append(dict(policy=pol, metric=k, est=v, lo=lo, hi=hi, n_failures=len(fails)))
      print(f'{pol:16s} {k:10s} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]  (failures {len(fails)})', flush=True)
  pd.DataFrame(rows).to_csv(REPO / 'results' / 'bootstrap_boxes_seed100.csv', index=False)


if __name__ == '__main__':
  main()
