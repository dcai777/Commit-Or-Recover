#!/usr/bin/env python3
"""Which monitor inputs matter? Feature-group ablation for TF++ and DriveTransformer (seed 100 each).

Uses the per-step tables written by tfpp_monitor_seed100.py and dt_monitor.py, the same model, CV, smoothing
and alarm evaluation, and the full 'outputs+intent+map+boxes' feature set split into groups. For each group:
  * alone: a model on that group only;
  * drop: the full model without that group.
It also reports the single-feature AUROC of a few signals (oriented so that > 0.5 means "higher = riskier"
or "lower = riskier", whichever direction holds).

Run:  uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib \
        python src/feature_groups.py
Output: results/feature_groups.csv, results/single_signals.csv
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

from monitor_fp import BOX, MOVING, add_intent_features  # noqa: E402
from analyze_failures import TEMPORAL  # noqa: E402
from online_monitor import CMD_CODE  # noqa: E402
import dt_monitor as dm  # noqa: E402

GROUPS = {
    'Ego motion': ['ego_speed', 'acceleration', 'yaw_rate', 'd_speed_0.5s', 'd_speed_1s', 'abs_yaw_rate_max_1s'],
    'Controls': ['steer', 'throttle', 'brake', 'brake_frac_1s', 'throttle_mean_1s'],
    'Planned speed': ['target_speed_scalar', 'speed_gap', 'd_target_speed_0.5s', 'd_target_speed_1s'],
    'Confidence': ['speed_entropy', 'speed_top_prob', 'speed_margin', 'd_entropy_0.5s', 'd_entropy_1s'],
    'Path shape': ['path_end_lat', 'path_end_heading', 'path_curvature', 'abs_path_end_lat_max_1s',
                   'd_path_end_lat_0.5s', 'd_path_end_lat_1s', 'command'],
    'Temporal instability': list(TEMPORAL),
    'Plan vs own boxes': list(BOX),
}
SIGNALS = ['ego_speed', 'target_speed_scalar', 'speed_entropy', 'path_disagree_mean_1s', 'speed_js_mean_1s',
           'steer_tv_1s', 'ttc_plan_min_1s', 'clear_plan_min_1s', 'conflict_frac_1s']
POLICIES = {
    'TF++': REPO / 'results/bench2drive_tf++/early_warning/monitor_seed100/steps.parquet',
    'DriveTransformer': REPO / 'results/bench2drive_drivetransformer/early_warning/monitor/steps.parquet',
}


def prepare(path):
  s = pd.read_parquet(path)
  if not pd.api.types.is_numeric_dtype(s['command']):
    s['command'] = s['command'].astype(object).map(CMD_CODE).astype(float)
  s = add_intent_features(s)
  s = s[(s['post_failure'] == 0) & (s['timestamp'] > 1.0)]
  return s[s['ego_speed'] > MOVING].copy()


def evaluate(d, cols, splits):
  from sklearn.ensemble import HistGradientBoostingClassifier
  from sklearn.metrics import roc_auc_score
  y = d['label_3s'].to_numpy()
  X = d[cols].astype(float).to_numpy()
  oof = np.full(len(y), np.nan)
  for tr, te in splits:
    oof[te] = HistGradientBoostingClassifier(**dm.PARAMS).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
  proc = dm.ema(d, oof)
  ttf = d['time_to_failure'].to_numpy()
  normal = (np.isnan(ttf) | (ttf > 6)) & (d['ego_speed'].to_numpy() > MOVING)
  thr = dm.thr_for_rate(d, normal, proc, 2.0)
  w1, w2, n = dm.warned(d, proc, thr)
  return roc_auc_score(y, oof), w1, w2, n


def main():
  from sklearn.metrics import roc_auc_score
  from sklearn.model_selection import GroupKFold
  rows, sig_rows = [], []
  for pol, path in POLICIES.items():
    d = prepare(path)
    y = d['label_3s'].to_numpy()
    splits = list(GroupKFold(n_splits=5).split(d, y, d['route_id'].astype(str).to_numpy()))
    full = [c for g in GROUPS.values() for c in g]
    auc, w1, w2, n = evaluate(d, full, splits)
    rows.append(dict(policy=pol, group='All groups', setting='full', auroc=auc, warned_1s=w1, warned_2s=w2, n=n))
    print(f'{pol:16s} full                     AUROC {auc:.3f}  w1 {w1:.2f}  w2 {w2:.2f}  n {n}', flush=True)
    for g, cols in GROUPS.items():
      const = all(d[c].nunique(dropna=True) <= 1 for c in cols)
      for setting, use in (('alone', cols), ('drop', [c for c in full if c not in cols])):
        if setting == 'alone' and const:
          rows.append(dict(policy=pol, group=g, setting=setting, auroc=np.nan, warned_1s=np.nan,
                           warned_2s=np.nan, n=n, note='constant for this policy'))
          continue
        auc, w1, w2, n = evaluate(d, use, splits)
        rows.append(dict(policy=pol, group=g, setting=setting, auroc=auc, warned_1s=w1, warned_2s=w2, n=n,
                         note='constant for this policy' if const else ''))
        print(f'{pol:16s} {g:22s} {setting:5s}  AUROC {auc:.3f}  w1 {w1:.2f}  w2 {w2:.2f}', flush=True)
    for c in SIGNALS:
      v = d[c].astype(float)
      ok = v.notna().to_numpy()
      if v[ok].nunique() <= 1:
        sig_rows.append(dict(policy=pol, signal=c, auroc=np.nan, direction='constant'))
        continue
      a = roc_auc_score(y[ok], v[ok])
      sig_rows.append(dict(policy=pol, signal=c, auroc=max(a, 1 - a), direction='higher' if a >= 0.5 else 'lower'))
  out = REPO / 'results'
  pd.DataFrame(rows).to_csv(out / 'feature_groups.csv', index=False)
  pd.DataFrame(sig_rows).to_csv(out / 'single_signals.csv', index=False)
  print(pd.DataFrame(sig_rows).to_string())


if __name__ == '__main__':
  main()
