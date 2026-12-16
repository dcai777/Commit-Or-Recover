#!/usr/bin/env python3
"""Collision analysis of frozen DriveTransformer on Bench2Drive (schema-v3 logs).

Reuses the TF++ collision categorisation in analyze_failures.py unchanged (geometry, maneuver,
mechanism, detection of the struck actor) by converting each DriveTransformer step record into
the TF++ schema-v2 fields that code reads. The temporal-monitor baseline part of
analyze_failures.py is not run: DriveTransformer has no target-speed distribution.

Inputs (results/bench2drive_drivetransformer, same layout as results/bench2drive_tf++)
  checkpoints/<route>.json               leaderboard record
  logs/<route>/steps.jsonl.gz            per-step schema-v3 log
  carla_garage/leaderboard/data/bench2drive220.xml

Adapter choices
  * pred_boxes: decoded boxes with score >= --score-thr; car/van/truck/bicycle -> TF++ class 0,
    pedestrian -> 1, other classes (signs, cones, lights, others) dropped.
  * held predictions (DriveTransformer infers every other tick) are moved from the ego frame of
    prediction_step into the current ego frame using the logged ground-truth ego pose.
  * command: raw CARLA RoadOption (1..6) -> TF++ 0-indexed (0..5).
  * target speed: not predicted by DriveTransformer; logged as NaN, TF++ flags as False.

Run:  python3 src/dt_collision_analysis.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import pickle
import sys
from pathlib import Path

import importlib.util

import numpy as np

# src/analyze_failures.py, loaded under its own name: analysis/ has a different module with the same name.
_spec = importlib.util.spec_from_file_location("src_analyze_failures", Path(__file__).resolve().parent / "analyze_failures.py")
af = importlib.util.module_from_spec(_spec)
sys.modules["src_analyze_failures"] = af
_spec.loader.exec_module(af)

REPO = Path(__file__).resolve().parents[1]
VEHICLE_CLASSES = {"car", "van", "truck", "bicycle"}
WALKER_CLASSES = {"pedestrian"}


def to_frame(x, y, yaw, src, dst):
    """Move ego-frame points/headings from the ego pose `src` to the ego pose `dst` (both gt_ego dicts)."""
    c, s = math.cos(src["yaw"]), math.sin(src["yaw"])
    wx, wy = src["x"] + c * x - s * y, src["y"] + s * x + c * y
    c, s = math.cos(dst["yaw"]), math.sin(dst["yaw"])
    dx, dy = wx - dst["x"], wy - dst["y"]
    return c * dx + s * dy, -s * dx + c * dy, yaw + src["yaw"] - dst["yaw"]


def convert(rows, score_thr):
    """Schema-v3 DriveTransformer rows -> the schema-v2 fields analyze_failures.extract_route reads."""
    ego_at = {r["step"]: r.get("gt_ego") for r in rows}
    out = []
    for r in rows:
        names = r.get("class_names") or []
        boxes = []
        for b in r.get("pred_boxes") or []:
            if b[8] is None or b[8] < score_thr or b[2] <= 0 or b[3] <= 0:
                continue
            name = names[int(b[7])] if int(b[7]) < len(names) else ""
            cls = 0 if name in VEHICLE_CLASSES else 1 if name in WALKER_CLASSES else None
            if cls is None:
                continue
            boxes.append([b[0], b[1], b[2], b[3], b[4], b[5] or 0.0, 0.0, cls, b[8]])
        path = r.get("predicted_path") or [[0.0, 0.0]] * 30
        src, dst = ego_at.get(r.get("prediction_step")), r.get("gt_ego")
        if not r.get("prediction_updated", True) and src and dst:
            bx = np.array(boxes, float).reshape(-1, 9)
            if len(bx):
                bx[:, 0], bx[:, 1], bx[:, 4] = to_frame(bx[:, 0], bx[:, 1], bx[:, 4], src, dst)
                boxes = bx.tolist()
            p = np.array(path, float)
            px, py, _ = to_frame(p[:, 0], p[:, 1], 0.0, src, dst)
            path = np.stack([px, py], 1).tolist()
        out.append({
            "timestamp": r["timestamp"], "ego_speed": r["ego_speed"], "ego_yaw": r["ego_yaw"],
            "yaw_rate": r["yaw_rate"], "acceleration": r["acceleration"], "ego_position": r["ego_position"],
            "steer": r["steer"], "throttle": r["throttle"], "brake": r["brake"],
            "target_speed_scalar": float("nan"), "target_speed_probabilities": [0.125] * 8,
            "predicted_path": path, "command": int(r["command"]) - 1,
            "tfpp_emergency_stop": False, "tfpp_force_move": False, "tfpp_stop_sign_stop": False,
            "tfpp_bb_in_front": False,
            "gt_actors": r.get("gt_actors") or [], "pred_boxes": boxes, "collisions": r.get("collisions") or [],
        })
    return out


class _Lines:
    """Stands in for open(path) inside analyze_failures.extract_route: yields converted JSON lines."""

    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        return (json.dumps(r) for r in self.rows)


def extract(log_path, ck, score_thr):
    rows = [json.loads(l) for l in gzip.open(log_path, "rt")]
    conv = convert(rows, score_thr)
    af.open = lambda *_a, **_k: _Lines(conv)      # extract_route reads `open(log_path)`
    try:
        return af.extract_route(log_path, ck)
    finally:
        del af.open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results/bench2drive_drivetransformer")
    ap.add_argument("--routes-xml", type=Path, default=REPO / "carla_garage/leaderboard/data/bench2drive220.xml")
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.results / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"cache_thr{args.score_thr}.pkl"
    routes = af.load_routes(args.routes_xml)

    ckpts = {p.stem: af.parse_checkpoint(p) for p in sorted((args.results / "checkpoints").glob("*.json"))}
    if cache.exists():
        data = pickle.load(open(cache, "rb"))
    else:
        data = {}
        for i, (rid, ck) in enumerate(ckpts.items()):
            lp = args.results / "logs" / rid / "steps.jsonl.gz"
            if ck is None or not lp.exists():
                continue
            data[rid] = extract(lp, ck, args.score_thr)
            print(f"[{i + 1}/{len(ckpts)}] {rid} steps={data[rid]['n']} fail_step={data[rid]['fail_step']}", flush=True)
        pickle.dump(data, open(cache, "wb"))

    valid = {r: c for r, c in ckpts.items() if c is not None}
    fail_routes = {r for r, c in valid.items() if c["failure_kinds"]}
    coll_routes = {r for r, c in valid.items() if any(k in af.COLLISION_KEYS for k in c["failure_kinds"])}
    inf_events, inf_routes = collections.Counter(), collections.Counter()
    for c in valid.values():
        for k, v in c["infractions"].items():
            inf_events[k] += v
            inf_routes[k] += bool(v)

    first_kind = {}
    for r in fail_routes:
        d, kinds = data.get(r), valid[r]["failure_kinds"]
        if d is not None and d["fail_step"] is not None:
            first_kind[r] = "collision"
        elif any(k in af.COLLISION_KEYS for k in kinds):
            first_kind[r] = "collision (untimed)"
        elif "outside_route_lanes" in kinds:
            first_kind[r] = "off-route"
        elif "vehicle_blocked" in kinds:
            first_kind[r] = "blocked"
        else:
            first_kind[r] = "route timeout (stuck)"

    fam_of = lambda r: af.FAMILY.get(routes[r]["scenario"], "other")
    cats = []
    for r in sorted(fail_routes, key=int):
        base = {"route": r, "scenario": routes[r]["scenario"], "family": fam_of(r), "town": routes[r]["town"],
                "kinds": "|".join(valid[r]["failure_kinds"]), "first": first_kind[r], "ds": valid[r]["ds"]}
        if first_kind[r] == "collision":
            base.update(af.categorize(r, data[r], valid[r]))
        else:
            base.update({"geometry": first_kind[r], "maneuver": "-", "mechanism": "non-collision"})
        cats.append(base)

    timed = [c for c in cats if c["first"] == "collision"]
    det1 = [c["det"]["1s"] for c in timed if c["det"].get("1s") in ("detected", "missed")]
    fam = collections.defaultdict(lambda: {"routes": 0, "fail": 0, "collision": 0, "ds": []})
    for r, c in valid.items():
        f = fam[fam_of(r)]
        f["routes"] += 1
        f["fail"] += r in fail_routes
        f["collision"] += r in coll_routes
        f["ds"].append(c["ds"])

    summary = {
        "model": "DriveTransformer-Large", "seed": 100, "box_score_threshold": args.score_thr,
        "run": {
            "routes_total": len(ckpts), "routes_with_result": len(valid),
            "failure_routes": len(fail_routes), "failure_rate": len(fail_routes) / len(valid),
            "collision_routes": len(coll_routes), "collision_rate": len(coll_routes) / len(valid),
            "mean_ds": float(np.mean([c["ds"] for c in valid.values()])),
            "mean_rc": float(np.mean([c["rc"] for c in valid.values()])),
            "statuses": dict(collections.Counter(c["status"] for c in valid.values())),
            "inf_events": dict(inf_events), "inf_routes": dict(inf_routes),
            "steps": int(sum(d["n"] for d in data.values())),
        },
        "first_failure": dict(collections.Counter(first_kind.values())),
        "collisions_timed": len(timed),
        "geometry": dict(collections.Counter(c["geometry"] for c in timed)),
        "maneuver": dict(collections.Counter(c["maneuver"] for c in timed)),
        "mechanism": dict(collections.Counter(c["mechanism"] for c in timed)),
        "struck_actor_detected_1s": {"detected": det1.count("detected"), "of": len(det1)},
        "family": {k: {"routes": v["routes"], "fail": v["fail"], "collision": v["collision"],
                       "ds": float(np.mean(v["ds"]))} for k, v in fam.items()},
        "failures": cats,
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)

    keys = ["route", "scenario", "family", "town", "first", "kinds", "geometry", "maneuver", "mechanism", "otype",
            "v_impact", "v_1p5s", "braked_1p5s", "brake_onset_s", "rel_yaw_deg", "rel_x", "rel_y", "det_frac_2s",
            "first_det_s", "geo_onset_ttc2", "geo_onset_ttc3", "ds"]
    with open(out / "failures.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys + ["det_3s", "det_2s", "det_1s", "det_0.5s"])
        for c in cats:
            det = c.get("det", {})
            w.writerow([c.get(k, "") for k in keys] + [det.get(s, "") for s in ("3s", "2s", "1s", "0.5s")])

    s = summary
    print(json.dumps({k: s[k] for k in ("run", "first_failure", "collisions_timed", "geometry", "maneuver",
                                         "mechanism", "struck_actor_detected_1s")}, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
