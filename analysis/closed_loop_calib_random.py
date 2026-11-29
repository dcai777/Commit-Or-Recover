#!/usr/bin/env python3
"""C5 calibration (docs/closed_loop_plan.md): match the random monitor to a C3 run's intervention rate
and episode durations. Prints RANDOM_RATE (onsets per moving, non-intervening minute) and RANDOM_DUR_S
(the 5th..95th percentile pool of C3 intervention episode lengths, seconds).
Usage: python analysis/closed_loop_calib_random.py carla_garage/results/cl_c3_pilot_seed100
"""
import json
import sys
from pathlib import Path

import numpy as np

DT = 0.05
run = Path(sys.argv[1])
onsets, free_steps, durs, moving_steps, active_moving = 0, 0, [], 0, 0
for log in run.glob('logs/*/*.jsonl'):
  cur = 0
  for line in log.open():
    r = json.loads(line)
    act, mov = bool(r.get('mon_intervene')), float(r['ego_speed']) > 2.0
    if mov:
      moving_steps += 1
      active_moving += act
      free_steps += not act
    if act:
      cur += 1
      if cur == 1:
        onsets += 1
    elif cur:
      durs.append(cur * DT)
      cur = 0
  if cur:
    durs.append(cur * DT)
durs = np.array(durs)
rate = onsets / (free_steps * DT / 60)
pool = np.quantile(durs, np.linspace(0.05, 0.95, 19)).round(2)
print(f'onsets {onsets}, moving min {moving_steps*DT/60:.1f}, active share of moving {active_moving/moving_steps:.3f}')
print(f'durations: mean {durs.mean():.2f}s median {np.median(durs):.2f}s')
print(f'RANDOM_RATE={rate:.3f}')
print('RANDOM_DUR_S=' + ','.join(str(x) for x in pool))
