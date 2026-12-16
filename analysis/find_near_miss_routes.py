"""Rank routes for near-miss videos (Finding 7 rule) from the closed-loop C0 runs (monitor in shadow mode).

An alarm = C3 monitor score (EMA) crossing its threshold while moving. It is a near-miss if, within 1 s of its
start, the ground-truth TTC of the real actors along TF++'s plan drops below 1.5 s and no collision follows
within 3 s. Keeps routes with no collision in C0, so a rerun is likely to show a close call without a crash.

    python analysis/find_near_miss_routes.py  -> analysis/data/closed_loop/near_miss_routes.csv
"""
import glob
import json
import pickle
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "carla_garage" / "results"
SCORE = "tfpp+intent+map+boxes"
by_rate = pickle.load(open(REPO / "analysis/data/closed_loop/monitor_bundle.pkl", "rb"))["thresholds"][SCORE]
THR = next(v for k, v in by_rate.items() if float(k) == 2)["on"]

rows = []
for seed in (100, 200, 300):
    for log in glob.glob(str(RES / f"cl_c0_all_seed{seed}" / "logs" / "*" / "*.jsonl")):
        route = Path(log).parent.name
        recs = [json.loads(line) for line in open(log)]
        t = [r["timestamp"] for r in recs]
        hits = [r["timestamp"] for r in recs if r.get("collisions")]
        on = False
        for i, r in enumerate(recs):
            e = r.get(f"mon_ema:{SCORE}")
            a = bool(e is not None and e >= THR and r.get("mon_moving"))
            if a and not on:
                j = i
                ttc = []
                while j < len(recs) and t[j] <= t[i] + 1.0:
                    ttc.append(recs[j].get("mon_gt_ttc_plan") or 99)
                    j += 1
                m = min(ttc)
                crash_after = any(t[i] <= h <= t[i] + 3 for h in hits)
                rows.append(dict(route=route, seed=seed, t=t[i], speed=r["ego_speed"], ttc_min=m,
                                 near_miss=(m < 1.5 and not crash_after), any_collision=bool(hits)))
            on = a
d = pd.DataFrame(rows)
nm = d[d.near_miss]
g = nm.groupby("route").agg(seeds=("seed", "nunique"), n=("t", "size"), ttc_min=("ttc_min", "min"),
                            max_speed=("speed", "max"))
coll = d.groupby(["route", "seed"]).any_collision.first().groupby("route").sum().rename("coll_seeds")
g = g.join(coll)
g = g[(g.coll_seeds == 0)].sort_values(["seeds", "max_speed"], ascending=False)
out = REPO / "analysis/data/closed_loop/near_miss_routes.csv"
g.to_csv(out)
print(f"{len(d)} alarms, {d.near_miss.sum()} near-misses; candidates without any C0 collision:")
print(g.head(15).to_string())
print("example times (seed 100):")
print(nm[(nm.route.isin(g.head(6).index)) & (nm.seed == 100)][["route", "t", "speed", "ttc_min"]].to_string())
