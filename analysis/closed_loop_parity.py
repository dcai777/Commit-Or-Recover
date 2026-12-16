#!/usr/bin/env python3
"""Parity check: live monitor (src/online_monitor.py) vs the offline training pipeline.

For each route log it computes the monitor probabilities two ways:
  offline: build_dataset.load_route -> add_intent_features -> box_features.one -> add_box_features -> fold model
  live:    either the values the agent logged (mon_p:* fields, shadow / closed-loop runs), or, with
           --replay, by feeding the logged records through OnlineMonitor step by step.
and reports the largest absolute difference per monitor and route (moving, pre-failure, t > 1 s steps,
i.e. exactly the steps the monitor was trained and thresholded on).

Usage: python analysis/closed_loop_parity.py RUN_DIR [--routes id ...] [--replay] [--max-routes N]
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'analysis'))
from online_monitor import FEATURE_SETS, OnlineMonitor, encode_command  # noqa: E402
from build_dataset import load_route  # noqa: E402
from monitor_fp import MOVING, add_box_features, add_intent_features  # noqa: E402
import box_features  # noqa: E402


def offline(run_dir: Path, route_dir: Path, bundle: dict) -> pd.DataFrame:
  out = load_route(run_dir, route_dir)
  if out is None:
    return None
  df = add_intent_features(encode_command(out[0]))
  b = box_features.one((str(run_dir), str(route_dir)))
  with tempfile.TemporaryDirectory(dir=REPO / 'analysis' / 'data' / 'closed_loop') as tmp:
    p = Path(tmp) / 'b.parquet'
    b.to_parquet(p)
    df = add_box_features(df, p)
  fold = bundle['route_fold'].get(route_dir.name, 0)
  for name, cols in FEATURE_SETS.items():
    df[f'off:{name}'] = bundle['models'][name][fold].predict_proba(df[cols].astype(float).to_numpy())[:, 1]
  df['keep'] = (df['post_failure'] == 0) & (df['timestamp'] > 1.0) & (df['ego_speed'] > MOVING)
  return df


def live_logged(route_dir: Path) -> pd.DataFrame:
  log = next(route_dir.glob('*.jsonl'))
  rows = []
  for line in log.open():
    r = json.loads(line)
    rows.append({'step': r['step'], **{f'live:{k}': r.get(f'mon_p:{k}', np.nan) for k in FEATURE_SETS}})
  return pd.DataFrame(rows)


def live_replay(route_dir: Path) -> pd.DataFrame:
  os.environ.setdefault('MONITOR_MODE', 'shadow')
  mon = OnlineMonitor(route_dir.name)
  rows = []
  for line in next(route_dir.glob('*.jsonl')).open():
    r = json.loads(line)
    out = mon.step(r)
    rows.append({'step': r['step'], **{f'live:{k}': out.get(f'mon_p:{k}', np.nan) for k in FEATURE_SETS}})
  return pd.DataFrame(rows)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('run', type=Path)
  ap.add_argument('--routes', nargs='*', default=None)
  ap.add_argument('--replay', action='store_true')
  ap.add_argument('--max-routes', type=int, default=None)
  args = ap.parse_args()
  bundle_path = os.environ.setdefault('MONITOR_BUNDLE', str(REPO / 'analysis/data/closed_loop/monitor_bundle.pkl'))
  bundle = pd.read_pickle(bundle_path)
  dirs = sorted(d for d in (args.run / 'logs').iterdir() if d.is_dir())
  if args.routes:
    dirs = [d for d in dirs if d.name in set(args.routes)]
  dirs = dirs[:args.max_routes] if args.max_routes else dirs
  res = []
  for d in dirs:
    off = offline(args.run, d, bundle)
    if off is None:
      continue
    live = live_replay(d) if args.replay else live_logged(d)
    m = off.merge(live, on='step', how='inner')
    m = m[m['keep']]
    row = {'route': d.name, 'steps': len(m)}
    for k in FEATURE_SETS:
      diff = (m[f'off:{k}'] - m[f'live:{k}']).abs()
      row[f'maxdiff:{k}'] = float(diff.max()) if len(diff) else np.nan
      row[f'nan_live:{k}'] = int(m[f'live:{k}'].isna().sum())
    res.append(row)
    print(row, flush=True)
  r = pd.DataFrame(res)
  print(r.describe().T.to_string())
  worst = r[[c for c in r if c.startswith('maxdiff')]].max().max()
  print(f'PARITY {"OK" if worst < 1e-6 else "MISMATCH"}: worst |p_live - p_offline| = {worst:.3g} over {len(r)} routes')


if __name__ == '__main__':
  main()
