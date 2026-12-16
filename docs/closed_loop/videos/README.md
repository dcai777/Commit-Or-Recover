# Closed-loop videos

Each video replays one Bench2Drive route under several conditions, stacked and in sync. Every row is its own closed-loop simulation: the condition really controls the car (except C0), so the rows split apart as soon as one intervenes. All runs use traffic seed 100 and the same monitor, thresholds and speed cap as the Finding 8 evaluation ([research log, Finding 8](../../research_log.md#finding-8-in-closed-loop-the-monitor-cuts-collisions-by-5-points-and-not-just-by-slowing-down)). The routes were picked because their outcome was the same in all three seeds of the full evaluation, and each rerun shown here repeated it.

## How to read a video

Each row shows a chase camera (left) and a bird's-eye camera (right) attached to the ego car.

| Overlay | Meaning |
|---|---|
| Row title | Condition. **C0** no monitor (the monitor only scores, never acts) · **C3** our monitor (TF++ outputs + predicted boxes, speed cap) · **C5** random braking at C3's rate · **C6** oracle (ground-truth time to collision) |
| `t`, `speed` | Route time and ego speed |
| Risk bar | The C3 monitor's smoothed score; the white tick is its alarm threshold (fixed offline at 2 false alarms per minute). Red = above threshold. It is shown in every row, so in C0 and C5 you can see when the monitor *would* have fired |
| `true time-to-collision` | Ground truth: TF++'s planned path rolled forward against the real actors. Shown for the viewer only; the monitor never sees it. Yellow below 1.5 s |
| Orange `INTERVENING: speed cap N km/h` | The condition is acting: TF++'s target speed is capped at half the speed at alarm onset for at least 1 s. TF++ keeps steering |
| Yellow frame, `NEAR-MISS` | On a collision course (true TTC < 1.5 s) but no collision in the next 3 s: the near-miss rule of Finding 7. Held on screen for 1 s |
| Red frame, `COLLISION` | Ground-truth collision |
| Dimmed row, `route ended` | That run has finished; its outcome and driving score (DS) are shown |

## The videos

### 1. Merging into slow traffic: crash avoided (route 26408)

[route_26408_merge_crash_avoided.mp4](route_26408_merge_crash_avoided.mp4) · Town06, `MergerIntoSlowTrafficV2` · rows C0, C5, C3, C6

[![route 26408](route_26408_merge_crash_avoided.jpg)](route_26408_merge_crash_avoided.mp4)

TF++ merges at about 55 km/h onto a road where traffic is slow and does not slow down enough.

- **C0 (no monitor):** a near-miss at 3.5 s (true TTC 1.4 s), then a rear-end collision at 7.8 s at about 46 km/h (DS 60). The risk bar is above the threshold before both, so the monitor saw it coming but is not allowed to act.
- **C5 (random braking):** the same crash at almost the same moment. Braking at random times does not help.
- **C3 (our monitor):** fires at 2.9 s, early in the merge, and caps the speed, so it reaches the slow traffic later and slower. It has one close call at 11.4 s (true TTC 0.3 s) but no contact, and finishes with no collision (DS 100).
- **C6 (oracle):** also avoids the crash, by braking whenever the true TTC drops below 1.5 s.

In all three seeds: C0 crashed 3/3, C5 2/3, C3 0/3, C6 0/3.

### 2. Left turn at a signalized junction: crash avoided (route 28330)

[route_28330_left_turn_crash_avoided.mp4](route_28330_left_turn_crash_avoided.mp4) · Town12, `SignalizedJunctionLeftTurnEnterFlow` · rows C0, C5, C3

[![route 28330](route_28330_left_turn_crash_avoided.jpg)](route_28330_left_turn_crash_avoided.mp4)

TF++ turns left into crossing traffic and enters a gap that is too small.

- **C0:** the risk crosses the threshold at 8.3 s, then a collision at 10.4 s (DS 60).
- **C5:** the same collision. In this run the random braking never happened to fire before it.
- **C3:** fires at 8.1 s and slows to about 32 km/h, so it reaches the conflict point later, when the path is clear. No collision (DS 100).

Note: C3's alarm at 8.1 s would count as a *false alarm* if scored on its own, because the slow-down removed the danger (the true TTC never fell below 2.1 s). Only the paired C0 run shows it was a real save. This is why closed-loop alarms are judged with paired runs, not one by one.

In all three seeds: C0 crashed 3/3, C5 3/3, C3 0/3.

### 3. Bicycle in the lane: near-miss handled with more margin (route 25854)

[route_25854_bicycle_near_miss.mp4](route_25854_bicycle_near_miss.mp4) · Town03, `HazardAtSideLaneTwoWays` · rows C0, C3

[![route 25854](route_25854_bicycle_near_miss.jpg)](route_25854_bicycle_near_miss.mp4)

A cyclist rides at the edge of the ego lane and TF++ approaches it fast.

- **C0:** closes to a true TTC of 0.9 s at about 33 km/h before passing: a near-miss, no contact (DS 100).
- **C3:** the monitor fires at 4.0 s, before the close approach. The car is slower and its closest TTC is 1.2 s instead of 0.9 s. Still flagged as a near-miss, but with more margin. No collision (DS 100).

This is the kind of event Finding 7 found behind many "false alarms": a real hazard that ended without a crash. The no-monitor car had a near-miss here in all three seeds and never crashed.

### 4. Hazard at the side lane: near-miss in both (route 25439)

[route_25439_side_hazard_near_miss.mp4](route_25439_side_hazard_near_miss.mp4) · Town15, `HazardAtSideLane` · rows C0, C3

[![route 25439](route_25439_side_hazard_near_miss.jpg)](route_25439_side_hazard_near_miss.mp4)

Slow vehicles partly block the side of the lane while TF++ passes at about 50 km/h.

- **C0:** near-misses from 4.7 s, closest TTC 0.7 s, no contact (DS 100).
- **C3:** the risk score rises during the approach and the monitor fires at 5.3 s, while the near-miss is already happening, so it barely changes the outcome (closest TTC 1.0 s). No contact (DS 100).

An honest example of the monitor firing *during* the hazard rather than before it.

### 5. Hazard at the side lane: monitor fires too late (route 25381)

[route_25381_side_hazard_near_miss.mp4](route_25381_side_hazard_near_miss.mp4) · Town05, `HazardAtSideLane` · rows C0, C3 · first 25 s

[![route 25381](route_25381_side_hazard_near_miss.jpg)](route_25381_side_hazard_near_miss.mp4)

- **Both rows:** near-misses at 2.7 s and 4.1 s at about 55 km/h (closest TTC 0.7 s), identical in C0 and C3 because the monitor only fires at 5.5 s, after them.
- Later in the route both runs get stuck (TF++ deadlock, unrelated to the monitor: it also happens in C0 in all three seeds), so the video is cut at 25 s.

A limitation: the monitor misses fast, short hazards that develop in about 1 s.

### 6. Accident blocking the road: the cost, a deadlock (route 2643)

[route_2643_accident_deadlock.mp4](route_2643_accident_deadlock.mp4) · Town12, `AccidentTwoWays` · rows C0, C3

[![route 2643](route_2643_accident_deadlock.jpg)](route_2643_accident_deadlock.mp4)

An accident blocks the ego lane in fog; TF++ has to go around it through the opposite lane.

- **C0:** stops behind the accident at 8 s, then edges around it, clips a vehicle at 12.9 s, and finishes the route at 50 s (DS 60).
- **C3:** the monitor fires three times as TF++ starts moving to go around (10.5 s, 11.7 s, 13.8 s), and the car stops again. With an obstacle right in front, TF++'s own LiDAR safety box then refuses to creep forward. It tries once more at 108 s, the monitor fires again on a close call (TTC 0.3 s), and the car stays put until the 200 s timeout (no collision, but the route fails, DS 66).

This is the main cost in Finding 8: deadlocks rise from 7.1% to 10.6% of routes. Random braking does not cause them; stopping *near an obstacle* does. In all three seeds C3 deadlocked here 3/3, C0 0/3.

## Reproduce

Reruns with cameras (one route per run, two runs per GPU, about 30 min for 9 runs on one A100), from the repo root on the login node:

```bash
sbatch scripts/hpc/run_cl_videos.sbatch 100 1 c0:26408 c5:26408 c3:26408 c6:26408
python analysis/make_cl_videos.py --route 26408 --conds c0 c5 c3 c6   # -> carla_garage/results/videos/26408/
```

`SensorAgent` saves the chase and bird's-eye frames when `VIDEO_DIR` is set. The near-miss routes were chosen with `analysis/find_near_miss_routes.py`, which scans the C0 runs for alarms that were near-misses and keeps routes with one in every seed and no collision. Same-seed reruns are not exactly repeatable in CARLA, so check that a rerun shows the expected outcome before using it.
