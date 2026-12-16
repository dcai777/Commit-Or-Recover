#!/usr/bin/env python3
"""Offline collision monitor on the single-seed TF++ run (seed 100), with exactly the recipe of dt_monitor.py.

Makes the TF++ vs DriveTransformer comparison like for like: one seed each, same labels (first timed
collision from the collision-analysis cache), same features, same model, CV and alarm evaluation.

Feature sets:
  * speed_only, outputs+intent+map, outputs+intent+map+boxes: identical columns to dt_monitor.py
    (target-point features left out, map features constant because seed-100 logs carry no privileged block).
  * outputs+intent+map+boxes (+tp): the same plus TF++'s target point, which DriveTransformer does not log.

Run:  uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib \
        python src/tfpp_monitor_seed100.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / 'src', REPO / 'analysis'):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from build_dataset import step_features  # noqa: E402
from monitor_fp import BOX, MOVING, add_intent_features  # noqa: E402
from online_monitor import CMD_CODE, BoxStream  # noqa: E402
import dt_monitor as dm  # noqa: E402
import dt_collision_analysis as dca  # noqa: E402

FEATURE_SETS = dict(dm.FEATURE_SETS)
FEATURE_SETS['outputs+intent+map+boxes (+tp)'] = dm.BASE + ['tp_dist', 'tp_angle'] + BOX


def route_table(args):
  rid, log_path, fail_step = args
  recs = [json.loads(l) for l in open(log_path) if l.strip()]
  df = step_features(recs)
  bs = BoxStream()
  box = pd.DataFrame([bs.update(r) for r in recs])
  df = pd.concat([df.reset_index(drop=True), box[list(BOX)].reset_index(drop=True)], axis=1)
  df.insert(0, 'run', 'seed100')
  df.insert(1, 'route_id', rid)
  idx = np.arange(len(df))
  if fail_step is None:
    df['time_to_failure'] = np.nan
    df['post_failure'] = 0
  else:
    df['time_to_failure'] = np.where(idx <= fail_step, (fail_step - idx) * dm.DT, np.nan)
    df['post_failure'] = (idx > fail_step).astype(int)
  df['label_3s'] = ((df['time_to_failure'] >= 0) & (df['time_to_failure'] <= dm.HORIZON)).astype(int)
  return df


def main():
  from sklearn.ensemble import HistGradientBoostingClassifier
  from sklearn.metrics import average_precision_score, roc_auc_score
  from sklearn.model_selection import GroupKFold

  ap = argparse.ArgumentParser()
  ap.add_argument('--results', type=Path, default=REPO / 'results/bench2drive_tf++')
  ap.add_argument('--workers', type=int, default=6)
  args = ap.parse_args()
  out = args.results / 'early_warning' / 'monitor_seed100'
  out.mkdir(parents=True, exist_ok=True)
  steps_path = out / 'steps.parquet'

  if steps_path.exists():
    s = pd.read_parquet(steps_path)
  else:
    cache = pickle.load(open(args.results / 'analysis' / 'cache.pkl', 'rb'))
    ckpts = {p.stem: dca.af.parse_checkpoint(p) for p in sorted((args.results / 'checkpoints').glob('*.json'))}
    jobs, skipped = [], []
    for rid, d in sorted(cache.items(), key=lambda kv: int(kv[0])):
      ck = ckpts.get(rid)
      if ck and ck['failure_kinds'] and d['fail_step'] is None:
        skipped.append(rid)
        continue
      logs = sorted((args.results / 'logs' / rid).glob('*.jsonl'))
      if len(logs) != 1:
        skipped.append(rid)
        continue
      jobs.append((rid, str(logs[0]), d['fail_step']))
    print(f'routes {len(jobs)}, skipped {skipped}', flush=True)
    parts = []
    with ProcessPoolExecutor(args.workers) as ex:
      for i, df in enumerate(ex.map(route_table, jobs, chunksize=2)):
        parts.append(df)
        if (i + 1) % 20 == 0:
          print(f'  features {i + 1}/{len(jobs)}', flush=True)
    s = pd.concat(parts, ignore_index=True)
    s.to_parquet(steps_path)

  if not pd.api.types.is_numeric_dtype(s['command']):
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
  report = {'n_moving_steps': len(d), 'n_positive_steps': int(y.sum())}
  for name, cols in FEATURE_SETS.items():
    X = d[cols].astype(float).to_numpy()
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
      m = HistGradientBoostingClassifier(**dm.PARAMS).fit(X[tr], y[tr])
      oof[te] = m.predict_proba(X[te])[:, 1]
    proc = dm.ema(d, oof)
    r = {'n_features': len(cols), 'auroc': roc_auc_score(y, oof), 'auprc': average_precision_score(y, oof)}
    for rate in ('1', '2'):
      on = dm.thr_for_rate(d, normal, proc, float(rate))
      w1, w2, nf = dm.warned(d, proc, on)
      r[f'{rate}_per_min'] = {'threshold': on, 'onsets_per_min': dm.onset_rate(d, normal, proc, on),
                              'alarm_time_share': float(np.mean(proc[normal] >= on)),
                              'warned_ge_1s': w1, 'warned_ge_2s': w2, 'n_failures': nf}
    report[name] = r
    print(f"{name:32s} feats {len(cols):2d}  AUROC {r['auroc']:.3f}  AUPRC {r['auprc']:.3f}  "
          f"w>=1s @1/min {r['1_per_min']['warned_ge_1s']:.2f}  @2/min {r['2_per_min']['warned_ge_1s']:.2f}  "
          f"w>=2s @2/min {r['2_per_min']['warned_ge_2s']:.2f}  (failures {r['2_per_min']['n_failures']})", flush=True)

  (out / 'monitor_report.json').write_text(json.dumps(report, indent=1, default=float))
  print('wrote', out)


if __name__ == '__main__':
  main()
