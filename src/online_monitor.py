"""Live (closed-loop) collision monitor and intervention for TF++.

The monitor consumes the same per-step record that sensor_agent writes to the temporal log
(schema v2), and computes features with the SAME offline code used for training:
  * analysis/build_dataset.step_features      (TF++ outputs + 1 s / 2 s history)
  * analysis/monitor_fp.add_intent_features   (intent + map context)
  * src/ew_analysis box geometry + BoxTracker (TF++ box features), streamed row by row
on a rolling buffer of the last WINDOW records. Every window used offline is <= 2 s (40 steps) plus
one diff, so the last row of a 64-record buffer equals the full-route value (checked by
analysis/closed_loop_parity.py on shadow runs).

Score smoothing matches the offline evaluation: EMA (span 10) over moving steps only
(ego_speed > 2 m/s, timestamp > 1 s). Alarms can only start on moving steps.

Configuration (environment variables, read once per route):
  MONITOR_MODE      off | shadow | speed_only | tfpp+intent+map | tfpp+intent+map+boxes |
                    tfpp_bb | random | oracle          (default off)
  MONITOR_ACT       0/1   apply the intervention (shadow mode logs only)          (default 0)
  MONITOR_BUNDLE    path to the pickled model bundle (analysis/train_online_monitor.py)
  MONITOR_RATE      target false-alarm onsets per minute used for the threshold    (default 2)
  INTERVENTION      cap | brake                                                    (default cap)
  CAP_FRAC          speed cap as a fraction of speed at alarm onset                (default 0.5)
  HOLD_S            minimum intervention duration in seconds                       (default 1.0)
  RANDOM_RATE       onsets per moving minute for MONITOR_MODE=random
  RANDOM_DUR_S      comma-separated pool of episode durations (s) for random mode, sampled uniformly
  RANDOM_SEED       seed for random mode (route id is mixed in)
  ORACLE_TTC        GT time-to-collision threshold for MONITOR_MODE=oracle         (default 1.5)
"""
from __future__ import annotations

import collections
import math
import os
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / 'analysis', REPO / 'src'):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

import ew_analysis as ew  # noqa: E402
from build_dataset import COMMANDS, step_features  # noqa: E402
from monitor_fp import BOX, INTENT, MAP_CTX, MOVING, add_intent_features  # noqa: E402
from analyze_failures import SINGLE_FRAME, TEMPORAL  # noqa: E402

DT = 0.05
WINDOW = 64
EMA_SPAN = 10
EMA_ALPHA = 2.0 / (EMA_SPAN + 1.0)
CMD_CODE = {name: i for i, name in enumerate(sorted(COMMANDS.values()))}  # == pandas cat codes on the training data
FEATURE_SETS = {
    'speed_only': ['ego_speed'],
    'tfpp+intent+map': SINGLE_FRAME + TEMPORAL + INTENT + MAP_CTX,
    'tfpp+intent+map+boxes': SINGLE_FRAME + TEMPORAL + INTENT + MAP_CTX + BOX,
}
MODEL_MODES = tuple(FEATURE_SETS)
TTC_KEYS = ('ttc_plan', 'pet_plan', 'ttc_ctrv', 'gt_ttc_plan', 'gt_pet_plan', 'gt_ttc_ctrv')


def encode_command(df: pd.DataFrame) -> pd.DataFrame:
  if df['command'].dtype == object:
    df['command'] = df['command'].map(CMD_CODE).astype(float)
  return df


class BoxStream:
  """Streaming version of the per-step loop in ew_analysis.extract_route (box + GT geometry)."""

  def __init__(self):
    self.tracker = ew.BoxTracker()
    self.i = 0
    self.hist = collections.deque(maxlen=21)

  def update(self, r: dict) -> dict:
    i = self.i
    self.i += 1
    v, w = float(r['ego_speed']), float(r['yaw_rate'])
    path = np.asarray(r['predicted_path'], float)
    tss = float(r['target_speed_scalar'])
    pos = np.asarray(r['ego_position'], float)
    yaw = float(r['ego_yaw'])
    ego = ew.plan_rollout(path, v, tss)
    ego_p = ew.plan_rollout(path, v, tss, ew.TAUP)
    b = ew._boxes(r)  # pylint: disable=protected-access
    vel, head = self.tracker.update(i, b, pos, yaw)
    G = {k: np.inf for k in TTC_KEYS}
    G.update(clear_plan=30.0, gt_clear_plan=30.0, conflict_plan=0.0, corr_dist=40.0, corr_close=0.0,
             n_boxes=float(len(b)))
    if len(b):
      bvx, bvy = vel[:, 0], vel[:, 1]
      ttc, clear, conf, pet = ew.interaction(ego, ego_p, b[:, 0], b[:, 1], head, bvx, bvy, b[:, 2], b[:, 3])
      G['ttc_plan'], G['clear_plan'] = ttc.min(), min(clear.min(), 30.0)
      G['pet_plan'], G['conflict_plan'] = pet.min(), float(conf.any())
      G['ttc_ctrv'] = ew.ctrv_ttc(v, w, b[:, 0], b[:, 1], head, bvx, bvy, b[:, 2], b[:, 3]).min()
      ahead = (b[:, 0] > 0) & (np.abs(b[:, 1]) < 2.5)
      if ahead.any():
        j = int(np.argmin(np.where(ahead, b[:, 0], np.inf)))
        G['corr_dist'] = min(b[j, 0], 40.0)
        G['corr_close'] = v - bvx[j]
    a = ew._dyn(r)  # pylint: disable=protected-access
    if a:
      A = {k: np.array([x[k] for x in a], float) for k in ('x', 'y', 'yaw', 'vx', 'vy', 'ext_x', 'ext_y')}
      ttc, clear, _, pet = ew.interaction(ego, ego_p, A['x'], A['y'], A['yaw'], A['vx'], A['vy'], A['ext_x'], A['ext_y'])
      G['gt_ttc_plan'], G['gt_clear_plan'], G['gt_pet_plan'] = ttc.min(), min(clear.min(), 30.0), pet.min()
      G['gt_ttc_ctrv'] = ew.ctrv_ttc(v, w, A['x'], A['y'], A['yaw'], A['vx'], A['vy'], A['ext_x'], A['ext_y']).min()
    G = {k: float(x) for k, x in G.items()}
    raw = dict(G)
    for k in TTC_KEYS:  # monitor_fp.add_box_features
      G[k] = min(G[k], 5.0)
    self.hist.append(G)
    h = list(self.hist)
    last20 = h[-20:]
    G['ttc_plan_min_1s'] = min(x['ttc_plan'] for x in last20)
    G['clear_plan_min_1s'] = min(x['clear_plan'] for x in last20)
    G['d_clear_plan_0.5s'] = G['clear_plan'] - h[-11]['clear_plan'] if len(h) >= 11 else np.nan
    G['conflict_frac_1s'] = float(np.mean([x['conflict_plan'] for x in last20]))
    G['corr_dist_min_1s'] = min(x['corr_dist'] for x in last20)
    G['raw_gt_ttc_plan'] = raw['gt_ttc_plan']
    return G


class OnlineMonitor:

  def __init__(self, route_id: str):
    env = os.environ.get
    self.route_id = str(route_id)
    self.mode = env('MONITOR_MODE', 'off')
    self.act = env('MONITOR_ACT', '0') == '1'
    self.intervention = env('INTERVENTION', 'cap')
    self.cap_frac = float(env('CAP_FRAC', '0.5'))
    self.hold_steps = int(round(float(env('HOLD_S', '1.0')) / DT))
    self.oracle_ttc = float(env('ORACLE_TTC', '1.5'))
    self.records = collections.deque(maxlen=WINDOW)
    self.boxes = BoxStream()
    self.ema = {}
    self.active = False
    self.active_steps = 0
    self.cap = None
    self.n_onsets = 0
    self.models = {}
    self.thr = {}
    self.rng = None
    if self.mode == 'off':
      return
    bundle_path = env('MONITOR_BUNDLE')
    rate = env('MONITOR_RATE', '2')
    if bundle_path:
      with open(bundle_path, 'rb') as f:
        bundle = pickle.load(f)
      fold = bundle['route_fold'].get(self.route_id)
      for name in MODEL_MODES:
        models = bundle['models'][name]
        # Model whose training folds excluded this route (route-grouped CV); unseen routes use fold 0.
        self.models[name] = models[fold if fold is not None else 0]
        self.thr[name] = bundle['thresholds'][name][rate]
      self.fold = fold
    elif self.mode in MODEL_MODES or self.mode == 'shadow':
      raise RuntimeError('MONITOR_BUNDLE is required for model-based monitor modes')
    if self.mode == 'random':
      self.random_rate = float(env('RANDOM_RATE', '2'))
      self.random_durs = [float(x) for x in env('RANDOM_DUR_S', '1.0').split(',')]
      seed = int(env('RANDOM_SEED', '0')) ^ zlib.crc32(self.route_id.encode())
      self.rng = np.random.default_rng(seed)
      self.random_left = 0

  # ------------------------------------------------------------------ features
  def _features(self, box_g: dict) -> pd.DataFrame:
    df = step_features(list(self.records))
    df.insert(0, 'run', 'live')
    df.insert(1, 'route_id', self.route_id)
    df = encode_command(df)
    df = add_intent_features(df)
    last = df.iloc[[-1]].copy()
    for k, x in box_g.items():
      last[k] = x
    return last

  # ------------------------------------------------------------------ main step
  def step(self, record: dict) -> dict:
    """Score one step. Returns the monitor state for logging and the intervention decision."""
    out = {'monitor_mode': self.mode, 'monitor_act': self.act}
    if self.mode == 'off':
      return out
    self.records.append(record)
    box_g = self.boxes.update(record)
    speed = float(record['ego_speed'])
    moving = speed > MOVING and float(record['timestamp']) > 1.0
    scores = {}
    # The first record has no predecessor (no path/speed-change features); offline it is never scored
    # (timestamp <= 1 s), so the models start from the second record.
    if self.models and len(self.records) >= 2:
      feats = self._features(box_g)
      for name, model in self.models.items():
        x = feats[FEATURE_SETS[name]].astype(float).to_numpy()
        p = float(model.predict_proba(x)[0, 1])
        scores[name] = p
        if moving:
          prev = self.ema.get(name)
          self.ema[name] = p if prev is None else EMA_ALPHA * p + (1 - EMA_ALPHA) * prev
      out.update({f'mon_p:{k}': v for k, v in scores.items()})
      out.update({f'mon_ema:{k}': v for k, v in self.ema.items()})
    out['mon_moving'] = bool(moving)
    out['mon_gt_ttc_plan'] = box_g['raw_gt_ttc_plan']
    out['mon_box'] = {k: box_g[k] for k in ('ttc_plan', 'clear_plan', 'conflict_plan', 'corr_dist')}

    # ---------------------------------------------------------------- alarm signal for the acting mode
    trigger = False
    release_ok = True
    if self.mode in MODEL_MODES:
      e = self.ema.get(self.mode)
      trigger = moving and e is not None and e >= self.thr[self.mode]['on']
      release_ok = (not moving) or e is None or e < self.thr[self.mode]['off']
    elif self.mode == 'tfpp_bb':
      trigger = moving and bool(record.get('tfpp_bb_in_front', False))
      release_ok = not trigger
    elif self.mode == 'oracle':
      trigger = moving and box_g['raw_gt_ttc_plan'] < self.oracle_ttc
      release_ok = not trigger
    elif self.mode == 'random':
      if self.random_left > 0:
        self.random_left -= 1
      elif moving and not self.active and self.rng.random() < self.random_rate * DT / 60.0:
        self.random_left = int(round(self.rng.choice(self.random_durs) / DT))
      trigger = self.random_left > 0
      release_ok = self.random_left <= 0
    out['mon_trigger'] = bool(trigger)

    # ---------------------------------------------------------------- intervention state machine
    onset = False
    if not self.active and trigger:
      self.active, self.active_steps, onset = True, 0, True
      self.cap = self.cap_frac * speed
      self.n_onsets += 1
    elif self.active:
      self.active_steps += 1
      if self.active_steps >= self.hold_steps and release_ok and not trigger:
        self.active, self.cap = False, None
    out.update({'mon_active': self.active, 'mon_onset': onset, 'mon_cap': self.cap,
                'mon_intervene': bool(self.act and self.active)})
    return out

  def apply(self, decision: dict, config, steer, throttle, brake, speed):
    """Return (steer, throttle, brake) after the intervention. Never adds throttle or steers."""
    if not decision.get('mon_intervene'):
      return steer, throttle, brake
    if self.intervention == 'brake':
      return steer, 0.0, True
    from nav_planner import get_throttle  # pylint: disable=import-outside-toplevel
    cap = float(self.cap)
    cap_brake = cap < 0.01 or (speed / max(cap, 1e-6)) > config.brake_ratio
    cap_throttle, cap_brake = get_throttle(config, cap_brake, cap, speed)
    return steer, float(min(throttle, cap_throttle)), bool(brake or cap_brake)
