#!/usr/bin/env python3
"""Freeze the monitors for the closed-loop study (docs/closed_loop_plan.md, Step 1).

Same data, features, model and CV split as analysis/monitor_fp.py (--box-features), except the TF++
command is encoded with a fixed table (src/online_monitor.CMD_CODE; identical to the pandas category
codes on this data) so the live monitor encodes it the same way.

For each monitor (speed_only, tfpp+intent+map, tfpp+intent+map+boxes):
  * 5 HistGradientBoosting models, one per route-grouped fold; route_fold[route] = the fold whose
    model never saw that route (used live, so closed-loop routes are always held out).
  * Thresholds on the out-of-fold EMA(span 10) score, set so that alarm onsets in normal moving
    driving (no failure within 6 s, speed > 2 m/s) are 1 or 2 per minute. 'off' (release) threshold
    = the score quantile with twice the alarm-time share of 'on'.

Usage: python analysis/train_online_monitor.py [--data analysis/data/boxes_3seeds] [--out analysis/data/closed_loop]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'analysis'))
from online_monitor import CMD_CODE, EMA_SPAN, FEATURE_SETS, encode_command  # noqa: E402
from monitor_fp import DT, HORIZON, MOVING, add_box_features, add_intent_features  # noqa: E402

RATES = ('1', '2')
PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
              class_weight='balanced', random_state=0)


def ema(d, score):
  sr = pd.Series(score, index=d.index)
  return sr.groupby([d['run'], d['route_id']], sort=False).transform(
      lambda x: x.ewm(span=EMA_SPAN, adjust=False).mean()).to_numpy()


def onset_rate(d, normal, proc, thr):
  a = pd.Series((proc >= thr).astype(np.int8), index=d.index)[normal]
  dn = d[normal]
  prev = a.groupby([dn['run'], dn['route_id']], sort=False).shift(1).fillna(0)
  return float(((a == 1) & (prev == 0)).sum()) / (normal.sum() * DT / 60)


def thr_for_rate(d, normal, proc, rate):
  lo, hi = 0.0, 1.0  # onsets/min decreases (not strictly) with the threshold
  for _ in range(40):
    mid = 0.5 * (lo + hi)
    if onset_rate(d, normal, proc, mid) > rate:
      lo = mid
    else:
      hi = mid
  return hi


def warned(d, proc, thr):
  ttf = d['time_to_failure'].to_numpy()
  pre = d.assign(alarm=proc >= thr)[(ttf >= 0) & (ttf <= HORIZON)]
  fails = d[(ttf >= 0) & (ttf <= 6)].groupby(['run', 'route_id']).ngroups
  leads = [s.loc[s['alarm'], 'time_to_failure'].max() if s['alarm'].any() else 0.0
           for _, s in pre.groupby(['run', 'route_id'])]
  leads = np.array(leads + [0.0] * (fails - len(leads)))
  return float(np.mean(leads >= 1.0)), float(np.mean(leads >= 2.0)), int(leads.size)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--data', type=Path, default=REPO / 'analysis' / 'data' / 'boxes_3seeds')
  ap.add_argument('--out', type=Path, default=REPO / 'analysis' / 'data' / 'closed_loop')
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)

  s = pd.read_parquet(args.data / 'steps.parquet')
  routes = pd.read_parquet(args.data / 'routes.parquet')
  cats = sorted(s['command'].dropna().unique())
  assert {c: i for i, c in enumerate(cats)} == CMD_CODE, (cats, CMD_CODE)
  s = add_intent_features(encode_command(s))
  s = add_box_features(s, args.data / 'box_steps.parquet')
  s = s[(s['post_failure'] == 0) & (s['timestamp'] > 1.0)]
  d = s[s['ego_speed'] > MOVING].copy()
  rkey = routes[['run', 'route_id']].copy()
  rkey['run_failed'] = routes['first_failure_kind'].notna().to_numpy()
  d = d.merge(rkey, on=['run', 'route_id'], how='left')
  y = d['label_3s'].to_numpy()
  groups = d['route_id'].astype(str).to_numpy()
  ttf = d['time_to_failure'].to_numpy()
  normal = (np.isnan(ttf) | (ttf > 6)) & (d['ego_speed'].to_numpy() > MOVING)
  print(f'moving steps {len(d):,}, positives {int(y.sum()):,}, routes {len(set(groups))}', flush=True)

  splits = list(GroupKFold(n_splits=5).split(d, y, groups))
  route_fold = {}
  for k, (_, te) in enumerate(splits):
    for r in set(groups[te]):
      route_fold[str(r)] = k

  bundle = {'models': {}, 'thresholds': {}, 'route_fold': route_fold, 'feature_sets': FEATURE_SETS,
            'cmd_code': CMD_CODE, 'ema_span': EMA_SPAN, 'params': PARAMS}
  report = {}
  oof_all = {}
  for name, cols in FEATURE_SETS.items():
    X = d[cols].astype(float).to_numpy()
    oof = np.full(len(y), np.nan)
    models = []
    for tr, te in splits:
      m = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr])
      oof[te] = m.predict_proba(X[te])[:, 1]
      models.append(m)
    proc = ema(d, oof)
    oof_all[name] = proc
    bundle['models'][name] = models
    bundle['thresholds'][name] = {}
    report[name] = {'auroc': roc_auc_score(y, oof), 'auprc': average_precision_score(y, oof)}
    for rate in RATES:
      on = thr_for_rate(d, normal, proc, float(rate))
      share = float(np.mean(proc[normal] >= on))
      off = float(np.quantile(proc[normal], 1 - min(2 * share, 0.5)))
      w1, w2, nf = warned(d, proc, on)
      bundle['thresholds'][name][rate] = {'on': on, 'off': min(off, on)}
      report[name][rate] = {'on': on, 'off': min(off, on), 'alarm_time_share': share,
                            'onsets_per_min': onset_rate(d, normal, proc, on), 'warned_ge_1s': w1,
                            'warned_ge_2s': w2, 'n_failures': nf}
    print(name, json.dumps(report[name], default=float), flush=True)

  with open(args.out / 'monitor_bundle.pkl', 'wb') as f:
    pickle.dump(bundle, f)
  (args.out / 'monitor_offline_report.json').write_text(json.dumps(report, indent=1, default=float))
  pd.DataFrame({**{f'ema:{k}': v for k, v in oof_all.items()}, 'run': d['run'].values,
                'route_id': d['route_id'].astype(str).values, 'step': d['step'].values,
                'label_3s': y, 'time_to_failure': ttf}).to_parquet(args.out / 'oof_ema.parquet')
  print('wrote', args.out / 'monitor_bundle.pkl')


if __name__ == '__main__':
  main()
