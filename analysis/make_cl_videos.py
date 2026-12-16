"""Videos of closed-loop reruns recorded with VIDEO_DIR (scripts/hpc/run_cl_videos.sbatch).

    python analysis/make_cl_videos.py --route 26408 --seed 100 --attempt 1 --conds c0 c5 c3 c6

For each condition writes results/videos/<route>/<cond>.mp4 (chase + bird's-eye view with a live overlay:
speed, the monitor's risk score against its alarm threshold, the ground-truth time to collision along TF++'s plan,
an INTERVENING banner, a yellow NEAR-MISS frame (Finding 7: true TTC < 1.5 s and no collision in the next 3 s),
a red COLLISION flash), and
compare.mp4 with all conditions stacked and aligned on the route timeline (the shorter runs freeze on their
last frame, so it is visible who is still driving). Output is H.264 so it plays in browsers and slides.
"""
import argparse
import glob
import json
import pickle
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "carla_garage" / "results"
FPS = 20
SCORE = "tfpp+intent+map+boxes"  # the C3 monitor; logged in every condition (C0 = shadow: scored, not acted on)
NAMES = {"c0": "C0  no monitor", "c1": "C1  speed-only monitor", "c3": "C3  our monitor (speed cap)",
         "c3brake": "C3brake  our monitor (hard brake)", "c5": "C5  random braking (same rate)",
         "c6": "C6  oracle (sees ground truth)"}
NEAR_TTC = 1.5  # s, Finding 7 near-miss cutoff
W, H = 1440, 405  # one panel: chase | bev, each 720x405


def load(run_dir):
    log = sorted(glob.glob(str(run_dir / "logs" / "*" / "*.jsonl")))[0]
    recs = [json.loads(line) for line in open(log)]
    ckpt = json.load(open(next((run_dir / "checkpoints").glob("*.json"))))["_checkpoint"]["records"]
    return recs, (ckpt[0] if ckpt else {})


def img(run_dir, view, frame):
    p = run_dir / "frames" / view / f"{frame:08d}.jpg"
    im = cv2.imread(str(p)) if p.exists() else None
    if im is None:  # camera callbacks can lag a tick; fall back to the previous frame
        p = run_dir / "frames" / view / f"{frame - 1:08d}.jpg"
        im = cv2.imread(str(p)) if p.exists() else None
    return im if im is not None else np.zeros((540, 960, 3), np.uint8)


def text(im, s, xy, color=(255, 255, 255), scale=0.7, thick=2):
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def panel(run_dir, rec, label, thr, hit_step, outcome, done=False):
    frame = rec["gt_ego"]["frame"]
    im = cv2.resize(np.hstack([img(run_dir, "chase", frame), img(run_dir, "bev", frame)]), (W, H))
    active = bool(rec.get("mon_intervene"))
    text(im, label, (12, 30), (0, 200, 255) if active else (255, 255, 255), 0.8)
    text(im, f"t={rec['timestamp']:5.1f}s   speed {rec['gt_ego']['speed'] * 3.6:5.1f} km/h", (12, 60))
    # risk bar: C3 monitor EMA score vs its alarm threshold
    e = rec.get(f"mon_ema:{SCORE}")
    x0, y0, bw, bh = 12, 75, 300, 16
    cv2.rectangle(im, (x0, y0), (x0 + bw, y0 + bh), (60, 60, 60), -1)
    if e is not None:
        col = (0, 0, 255) if e >= thr else (0, 200, 0)
        cv2.rectangle(im, (x0, y0), (x0 + int(bw * min(e, 1)), y0 + bh), col, -1)
    tx = x0 + int(bw * thr)
    cv2.line(im, (tx, y0 - 4), (tx, y0 + bh + 4), (255, 255, 255), 2)
    text(im, f"monitor risk {e:.2f}" if e is not None else "monitor risk -", (x0 + bw + 10, y0 + 14), scale=0.55)
    ttc = rec.get("mon_gt_ttc_plan")
    if ttc is not None:  # ground truth, for the viewer only; the monitor never sees it
        danger = ttc < NEAR_TTC
        text(im, f"true time-to-collision {ttc:.1f} s" if ttc < 10 else "true time-to-collision: clear",
             (12, 120), (0, 230, 255) if danger else (255, 255, 255), 0.6)
    if active:
        cap = rec.get("mon_cap")
        msg = f"INTERVENING: speed cap {cap * 3.6:.0f} km/h" if cap is not None else "INTERVENING"
        cv2.rectangle(im, (0, H - 44), (470, H), (0, 140, 255), -1)
        text(im, msg, (12, H - 14), (255, 255, 255), 0.75)
    if rec.get("_near_miss") and not (hit_step is not None and hit_step <= rec["step"] < hit_step + 2 * FPS):
        cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 230, 255), 8)
        text(im, "NEAR-MISS", (W - 200, H - 16), (0, 230, 255), 1.0, 3)
    if hit_step is not None and hit_step <= rec["step"] < hit_step + 2 * FPS:
        cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 0, 255), 10)
        text(im, "COLLISION", (W - 210, H - 16), (0, 0, 255), 1.0, 3)
    if done:
        overlay = im.copy()
        cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
        im = cv2.addWeighted(overlay, 0.45, im, 0.55, 0)
        text(im, f"route ended: {outcome}", (W // 2 - 260, H // 2), (255, 255, 255), 0.9)
    return im


def outcome_of(ckpt):
    inf = ckpt.get("infractions", {})
    bits = []
    n = sum(len(inf.get(k, [])) for k in ("collisions_vehicle", "collisions_pedestrian", "collisions_layout"))
    if n:
        bits.append(f"{n} collision(s)")
    if inf.get("vehicle_blocked") or inf.get("route_timeout"):
        bits.append("stuck / timeout")
    ds = ckpt.get("scores", {}).get("score_composed")
    return (", ".join(bits) or "no collision") + (f"  DS {ds:.0f}" if ds is not None else "")


def h264(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", "-movflags", "+faststart", str(dst)], check=True)
    src.unlink()


def write(path, frames_iter):
    tmp = path.with_suffix(".tmp.mp4")
    out = None
    for im in frames_iter:
        if out is None:
            out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (im.shape[1], im.shape[0]))
        out.write(im)
    out.release()
    h264(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True)
    ap.add_argument("--seed", default="100")
    ap.add_argument("--attempt", default="1")
    ap.add_argument("--conds", nargs="+", default=["c0", "c5", "c3"])
    ap.add_argument("--max-s", type=float, default=None, help="cut the videos after this many seconds")
    a = ap.parse_args()
    by_rate = pickle.load(open(REPO / "analysis/data/closed_loop/monitor_bundle.pkl", "rb"))["thresholds"][SCORE]
    thr = next(v for k, v in by_rate.items() if float(k) == 2)["on"]  # MONITOR_RATE=2 false onsets/min
    out_dir = RES / "videos" / a.route
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for c in a.conds:
        d = RES / f"vid_{c}_{a.route}_seed{a.seed}_a{a.attempt}"
        recs, ckpt = load(d)
        hits = [r["step"] for r in recs if r.get("collisions")]
        hit_t = [r["timestamp"] for r in recs if r.get("collisions")]
        for r in recs:  # near-miss: on a collision course now, but no collision within the next 3 s
            ttc = r.get("mon_gt_ttc_plan")
            r["_near_miss"] = bool(ttc is not None and ttc < NEAR_TTC and r["gt_ego"]["speed"] > 0.5 and
                                   not any(r["timestamp"] <= h <= r["timestamp"] + 3.0 for h in hit_t))
        last = -1e9  # keep the tag on screen for 1 s so a one-step close call is visible
        for r in recs:
            if r["_near_miss"]:
                last = r["timestamp"]
            elif r["timestamp"] - last <= 1.0 and not any(r["timestamp"] <= h <= r["timestamp"] + 3.0 for h in hit_t):
                r["_near_miss"] = True
        runs[c] = (d, recs, hits[0] if hits else None, outcome_of(ckpt))
        print(f"{c}: {len(recs)} steps, first collision step {runs[c][2]}, {runs[c][3]}")
    # logged every other sim step (10 Hz); repeat each record twice for real-time playback at 20 fps
    rep = max(1, round(FPS * (runs[a.conds[0]][1][1]["timestamp"] - runs[a.conds[0]][1][0]["timestamp"])))
    n_max = max(len(r[1]) for r in runs.values())
    if a.max_s:
        n_max = min(n_max, int(a.max_s * FPS / rep))
    for c, (d, recs, hit, oc) in runs.items():
        write(out_dir / f"{c}.mp4", (panel(d, r, NAMES[c], thr, hit, oc)
                                     for r in recs[:n_max] for _ in range(rep)))

    def stacked():
        for i in range(n_max):
            rows = []
            for c, (d, recs, hit, oc) in runs.items():
                done = i >= len(recs)
                rows.append(panel(d, recs[min(i, len(recs) - 1)], NAMES[c], thr, hit, oc, done))
            im = np.vstack(rows)
            for _ in range(rep):
                yield im
    write(out_dir / "compare.mp4", stacked())
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
