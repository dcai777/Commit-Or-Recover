#!/usr/bin/env python3
"""Evaluate closed-loop conditions against the shadow baseline (docs/closed_loop_plan.md, Steps 4-5).

Per route run (Bench2Drive checkpoint + temporal log):
  outcome   DS, route completion, success, collision (any / vehicle), deadlock (TickRuntime, blocked,
            route timeout), duration, mean moving speed
  monitor   intervention onsets per moving minute, share of moving time intervened
  near-miss each intervention onset is JUSTIFIED if GT time-to-collision along TF++'s plan
            (mon_gt_ttc_plan) < 1.5 s at any step from the onset to 1 s after it (Finding 7 rule)
  harm      collisions starting while an intervention is active or < 3 s after it ended;
            rear-end = the struck actor was behind the ego (ego-frame x < 0) at contact

Conditions are compared with C0 route by route (paired), with route-bootstrap 95% CIs.

Usage: python analysis/closed_loop_eval.py --base cl_c0_pilot_seed100 --runs cl_c1_pilot_seed100 ... \
         [--results carla_garage/results] [--out analysis/data/closed_loop/eval_pilot]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SAFETY = ['collisions_vehicle', 'collisions_pedestrian', 'collisions_layout', 'red_light', 'stop_infraction',
          'outside_route_lanes', 'yield_emergency_vehicle_infractions', 'route_dev', 'vehicle_blocked',
          'scenario_timeouts', 'route_timeout']
COLLISIONS = ['collisions_vehicle', 'collisions_pedestrian', 'collisions_layout']
DT = 0.05
NEAR_TTC = 1.5
FWD = 20
HARM_AFTER = 60
METRICS = ['ds', 'rc', 'success', 'collision', 'collision_vehicle', 'deadlock', 'duration_game', 'mean_speed']


def route_log(path: Path) -> dict:
  steps, active, onset, gt_ttc, speed, moving, pos, yaw, coll, actors = [], [], [], [], [], [], [], [], [], {}
  for line in path.open():
    r = json.loads(line)
    steps.append(r['step'])
    active.append(bool(r.get('mon_intervene', False)))
    onset.append(bool(r.get('mon_onset', False)) and bool(r.get('monitor_act', False)))
    gt_ttc.append(float(r.get('mon_gt_ttc_plan', np.inf)))
    speed.append(float(r['ego_speed']))
    moving.append(float(r['ego_speed']) > 2.0)
    for c in r.get('collisions') or []:
      if 'vehicle' in str(c.get('other_type', '')):
        a = next((x for x in r.get('gt_actors') or [] if x.get('id') == c.get('other_id')), None)
        coll.append({'i': len(steps) - 1, 'other_id': c.get('other_id'), 'rel_x': a['x'] if a else np.nan})
  active, onset, gt_ttc = np.array(active), np.array(onset), np.array(gt_ttc)
  moving, speed = np.array(moving), np.array(speed)
  n = len(steps)
  hazard = gt_ttc < NEAR_TTC
  just = [bool(hazard[i:i + FWD + 1].any()) for i in np.flatnonzero(onset)]
  # collision events: first contact per actor (contacts < 1 s apart are one event)
  events, last = [], {}
  for c in coll:
    k = c['other_id']
    if k not in last or c['i'] - last[k] > 20:
      events.append(c)
    last[k] = c['i']
  recent = np.zeros(n, bool)  # active now or within HARM_AFTER steps after an active step
  idx = np.flatnonzero(active)
  for i in idx:
    recent[i:min(n, i + HARM_AFTER + 1)] = True
  harm = [e for e in events if recent[e['i']]]
  moving_min = moving.sum() * DT / 60
  return {'n_steps': n, 'moving_min': moving_min, 'mean_speed': float(speed[moving].mean()) if moving.any() else 0.0,
          'onsets': int(onset.sum()), 'onsets_justified': int(sum(just)), 'onsets_false': int(len(just) - sum(just)),
          'active_share': float(active[moving].mean()) if moving.any() else 0.0,
          'active_s': float(active.sum() * DT),
          'veh_contacts': len(events), 'contacts_during_intervention': len(harm),
          'rear_end_during_intervention': int(sum(1 for e in harm if e['rel_x'] < 0)),
          'rear_end': int(sum(1 for e in events if e['rel_x'] < 0))}


def load_run(run_dir: Path) -> pd.DataFrame:
  rows = []
  for ck in sorted((run_dir / 'checkpoints').glob('*.json')):
    route = ck.stem
    try:
      recs = json.loads(ck.read_text())['_checkpoint']['records']
    except (json.JSONDecodeError, KeyError):
      recs = []
    if not recs:
      continue
    r = recs[0]
    row = {'route': route, 'status': r['status'], 'ds': r['scores']['score_composed'],
           'rc': r['scores']['score_route'], 'duration_game': r['meta'].get('duration_game', np.nan),
           **{k: len(v) for k, v in r['infractions'].items()}}
    logs = list((run_dir / 'logs' / route).glob('*.jsonl'))
    if len(logs) == 1:
      row.update(route_log(logs[0]))
    rows.append(row)
  df = pd.DataFrame(rows)
  for k in SAFETY:
    df[k] = df.get(k, 0)
    df[k] = df[k].fillna(0)
  df['tickruntime'] = df['status'].eq('Failed - TickRuntime')
  df['success'] = ((df['rc'] >= 100) & (df[SAFETY].sum(axis=1) == 0) & ~df['tickruntime']).astype(float)
  df['collision'] = (df[COLLISIONS].sum(axis=1) > 0).astype(float)
  df['collision_vehicle'] = (df['collisions_vehicle'] > 0).astype(float)
  # TickRuntime in these runs is almost always TF++ stuck behind its safety box (see 4-seed report)
  df['deadlock'] = (df['tickruntime'] | (df['vehicle_blocked'] > 0) | (df['route_timeout'] > 0)).astype(float)
  return df


def boot(diff: np.ndarray, n=5000, seed=0):
  rng = np.random.default_rng(seed)
  diff = diff[~np.isnan(diff)]
  if diff.size == 0:
    return np.nan, np.nan, np.nan
  m = rng.choice(diff, (n, diff.size)).mean(1)
  return float(diff.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--base', required=True)
  ap.add_argument('--runs', nargs='+', required=True)
  ap.add_argument('--results', type=Path, default=REPO / 'carla_garage' / 'results')
  ap.add_argument('--groups', type=Path, default=REPO / 'analysis/data/closed_loop/pilot_routes.json')
  ap.add_argument('--out', type=Path, default=REPO / 'analysis/data/closed_loop/eval')
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  groups = json.loads(args.groups.read_text()) if args.groups.exists() else {}
  gmap = {r: g for g, ids in groups.items() for r in ids}

  base = load_run(args.results / args.base).set_index('route')
  allrows, summary = [], []
  for name in [args.base] + args.runs:
    df = load_run(args.results / name).set_index('route')
    df['condition'] = name
    df['group'] = [gmap.get(r, 'all') for r in df.index]
    allrows.append(df.reset_index())
    common = df.index.intersection(base.index)
    d, b = df.loc[common], base.loc[common]
    valid = ~(d['tickruntime'] & False)
    row = {'condition': name, 'routes': len(common)}
    for m in METRICS:
      row[m] = float(d[m].mean())
      if name != args.base:
        row[f'd_{m}'], row[f'd_{m}_lo'], row[f'd_{m}_hi'] = boot((d[m] - b[m]).to_numpy(float))
    mm = d['moving_min'].sum()
    row.update({'onsets_per_min': d['onsets'].sum() / mm if mm else np.nan,
                'false_onsets_per_min': d['onsets_false'].sum() / mm if mm else np.nan,
                'justified_share': d['onsets_justified'].sum() / max(d['onsets'].sum(), 1),
                'active_share': float((d['active_share'] * d['moving_min']).sum() / mm) if mm else np.nan,
                'contacts_during_intervention': int(d['contacts_during_intervention'].sum()),
                'rear_end_during_intervention': int(d['rear_end_during_intervention'].sum()),
                'rear_end': int(d['rear_end'].sum())})
    for g in sorted(set(df['group'])):
      sel = d[d['group'] == g]
      row[f'collision[{g}]'] = float(sel['collision'].mean())
      row[f'ds[{g}]'] = float(sel['ds'].mean())
      row[f'duration[{g}]'] = float(sel['duration_game'].mean())
    summary.append(row)
    print(json.dumps(row, default=float), flush=True)
  per_route = pd.concat(allrows, ignore_index=True)
  per_route.to_csv(args.out / 'per_route.csv', index=False)
  s = pd.DataFrame(summary)
  s.to_csv(args.out / 'summary.csv', index=False)
  pd.set_option('display.width', 250)
  print(s.round(3).T.to_string())


if __name__ == '__main__':
  main()
