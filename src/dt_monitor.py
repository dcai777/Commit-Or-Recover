#!/usr/bin/env python3
"""Offline collision monitor (the TF++ 'tfpp+intent+map+boxes' recipe) trained on a Bench2Drive run folder.

Same feature code, model, CV and alarm evaluation as analysis/train_online_monitor.py:
  * step features: analysis/build_dataset.step_features (outputs + 1 s / 2 s history)
  * intent features: analysis/monitor_fp.add_intent_features
  * box geometry: src/online_monitor.BoxStream (plan vs the policy's own boxes, streamed per step)
  * HistGradientBoosting, route-grouped 5-fold CV, label = collision within 3 s, moving steps only
  * score smoothed with EMA (span 10); thresholds set to 1 and 2 false-alarm onsets per minute of
    normal moving driving; a failure is warned >= X s if an alarm fires 3 s..X s before it.

DriveTransformer (--model drivetransformer, schema-v3 logs) goes through dt_collision_analysis.convert
plus: target speed = distance covered by the first 1 s of its fixed-time path (0.1 s spacing);
no target-speed distribution (confidence features are constant); target-point and map features
(tp_*, gt_is_junction, gt_lane_width) are left out because they are not logged in the ego frame.

Labels come from the collision analysis cache (first counted collision per route). Failure routes
without a timed collision (e.g. off-route only) are left out, as in analyze_failures.

Run:  uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib \
        python src/dt_monitor.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / 'src', REPO / 'analysis'):  # analysis/ first: monitor_fp needs analysis/analyze_failures
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from build_dataset import step_features  # noqa: E402
from monitor_fp import BOX, INTENT, MOVING, add_intent_features  # noqa: E402
from analyze_failures import SINGLE_FRAME, TEMPORAL  # noqa: E402  (analysis/analyze_failures.py)
from online_monitor import CMD_CODE, BoxStream  # noqa: E402
import dt_collision_analysis as dca  # noqa: E402

DT = 0.05
HORIZON = 3.0
PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
              class_weight='balanced', random_state=0)
DROP = {'tp_dist', 'tp_angle'}  # target point not logged in the ego frame for DriveTransformer
BASE = [c for c in SINGLE_FRAME if c not in DROP] + TEMPORAL + INTENT + ['command']
FEATURE_SETS = {
    'speed_only': ['ego_speed'],
    'outputs+intent+map': BASE,
    'outputs+intent+map+boxes': BASE + BOX,
}


def path_speed(path):
  """Straight-line distance to the 1 s point of a fixed-time path (0.1 s spacing) -> m/s.
  (Arc length would add the point jitter DriveTransformer shows when stopped.)"""
  p = np.asarray(path, float)
  return float(np.hypot(*p[min(9, len(p) - 1)]))


def load_records(log_path: Path, score_thr: float):
  rows = [json.loads(l) for l in gzip.open(log_path, 'rt')]
  conv = dca.convert(rows, score_thr)
  tss_at = {r['step']: path_speed(r['predicted_path'] or [[0.0, 0.0]] * 10) for r in rows}
  recs = []
  for r, c in zip(rows, conv):
    c.update(step=r['step'], dt=r['dt'], carla_frame=r.get('carla_frame'), target_point=[1.0, 0.0],
             target_speed_scalar=tss_at.get(r.get('prediction_step'), tss_at[r['step']]), privileged=None)
    recs.append(c)
  return recs


def route_table(args):
  rid, log_path, fail_step, score_thr = args
  recs = load_records(Path(log_path), score_thr)
  df = step_features(recs)
  bs = BoxStream()
  box = pd.DataFrame([bs.update(r) for r in recs])
  df = pd.concat([df.reset_index(drop=True), box[[c for c in BOX]].reset_index(drop=True)], axis=1)
  df.insert(0, 'run', 'seed100')
  df.insert(1, 'route_id', rid)
  idx = np.arange(len(df))
  if fail_step is None:
    df['time_to_failure'] = np.nan
    df['post_failure'] = 0
  else:
    df['time_to_failure'] = np.where(idx <= fail_step, (fail_step - idx) * DT, np.nan)
    df['post_failure'] = (idx > fail_step).astype(int)
  df['label_3s'] = ((df['time_to_failure'] >= 0) & (df['time_to_failure'] <= HORIZON)).astype(int)
  return df


def ema(d, score, span=10):
  sr = pd.Series(score, index=d.index)
  return sr.groupby([d['run'], d['route_id']], sort=False).transform(
      lambda x: x.ewm(span=span, adjust=False).mean()).to_numpy()


def onset_rate(d, normal, proc, thr):
  a = pd.Series((proc >= thr).astype(np.int8), index=d.index)[normal]
  dn = d[normal]
  prev = a.groupby([dn['run'], dn['route_id']], sort=False).shift(1).fillna(0)
  return float(((a == 1) & (prev == 0)).sum()) / (normal.sum() * DT / 60)


def thr_for_rate(d, normal, proc, rate):
  lo, hi = 0.0, 1.0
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
  from sklearn.ensemble import HistGradientBoostingClassifier
  from sklearn.metrics import average_precision_score, roc_auc_score
  from sklearn.model_selection import GroupKFold

  ap = argparse.ArgumentParser()
  ap.add_argument('--results', type=Path, default=REPO / 'results/bench2drive_drivetransformer')
  ap.add_argument('--score-thr', type=float, default=0.3)
  ap.add_argument('--workers', type=int, default=6)
  args = ap.parse_args()
  out = args.results / 'early_warning' / 'monitor'
  out.mkdir(parents=True, exist_ok=True)
  steps_path = out / 'steps.parquet'

  if steps_path.exists():
    s = pd.read_parquet(steps_path)
  else:
    cache = pickle.load(open(args.results / 'analysis' / f'cache_thr{args.score_thr}.pkl', 'rb'))
    ckpts = {p.stem: dca.af.parse_checkpoint(p) for p in sorted((args.results / 'checkpoints').glob('*.json'))}
    jobs, skipped = [], []
    for rid, d in sorted(cache.items(), key=lambda kv: int(kv[0])):
      ck = ckpts.get(rid)
      if ck and ck['failure_kinds'] and d['fail_step'] is None:
        skipped.append(rid)  # failure without a timed collision
        continue
      jobs.append((rid, str(args.results / 'logs' / rid / 'steps.jsonl.gz'), d['fail_step'], args.score_thr))
    print(f'routes {len(jobs)}, skipped (untimed failure) {skipped}', flush=True)
    parts = []
    with ProcessPoolExecutor(args.workers) as ex:
      for i, df in enumerate(ex.map(route_table, jobs, chunksize=2)):
        parts.append(df)
        if (i + 1) % 20 == 0:
          print(f'  features {i + 1}/{len(jobs)}', flush=True)
    s = pd.concat(parts, ignore_index=True)
    s.to_parquet(steps_path)

  if not pd.api.types.is_numeric_dtype(s['command']):  # newer pandas reads it as a string dtype, not object
    s['command'] = s['command'].astype(object).map(CMD_CODE).astype(float)
  s = add_intent_features(s)
  s = s[(s['post_failure'] == 0) & (s['timestamp'] > 1.0)]
  d = s[s['ego_speed'] > MOVING].copy()
  y = d['label_3s'].to_numpy()
  groups = d['route_id'].astype(str).to_numpy()
  ttf = d['time_to_failure'].to_numpy()
  normal = (np.isnan(ttf) | (ttf > 6)) & (d['ego_speed'].to_numpy() > MOVING)
  print(f'moving steps {len(d):,}, positives {int(y.sum()):,}, routes {len(set(groups))}, '
        f'failures with moving steps in 3 s window {d[y == 1].route_id.nunique()}', flush=True)

  splits = list(GroupKFold(n_splits=5).split(d, y, groups))
  report, oof_all = {'n_moving_steps': len(d), 'n_positive_steps': int(y.sum()),
                     'box_score_threshold': args.score_thr}, {}
  for name, cols in FEATURE_SETS.items():
    X = d[cols].astype(float).to_numpy()
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
      m = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr])
      oof[te] = m.predict_proba(X[te])[:, 1]
    proc = ema(d, oof)
    oof_all[name] = proc
    r = {'n_features': len(cols), 'auroc': roc_auc_score(y, oof), 'auprc': average_precision_score(y, oof)}
    for rate in ('1', '2'):
      on = thr_for_rate(d, normal, proc, float(rate))
      w1, w2, nf = warned(d, proc, on)
      r[f'{rate}_per_min'] = {'threshold': on, 'onsets_per_min': onset_rate(d, normal, proc, on),
                              'alarm_time_share': float(np.mean(proc[normal] >= on)),
                              'warned_ge_1s': w1, 'warned_ge_2s': w2, 'n_failures': nf}
    report[name] = r
    print(f"{name:28s} feats {len(cols):2d}  AUROC {r['auroc']:.3f}  AUPRC {r['auprc']:.3f}  "
          f"warned>=1s @1/min {r['1_per_min']['warned_ge_1s']:.2f}  @2/min {r['2_per_min']['warned_ge_1s']:.2f}  "
          f"(failures {r['2_per_min']['n_failures']})", flush=True)

  (out / 'monitor_report.json').write_text(json.dumps(report, indent=1, default=float))
  pd.DataFrame({**{f'ema:{k}': v for k, v in oof_all.items()}, 'route_id': groups, 'step': d['step'].values,
                'label_3s': y, 'time_to_failure': ttf}).to_parquet(out / 'oof_ema.parquet')
  print('wrote', out)


if __name__ == '__main__':
  main()
