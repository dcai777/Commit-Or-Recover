"""Build a PDF summary + deep dive of every TF++ run, from analysis/data/combined.

Usage: python analysis/make_report_pdf.py [--data analysis/data/combined] [--out <pdf>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

INK = colors.HexColor('#1f2328')
MUTED = colors.HexColor('#59636e')
RULE = colors.HexColor('#d0d7de')
HEAD_BG = colors.HexColor('#eef2f6')
ACCENT = colors.HexColor('#2f5f98')

ss = getSampleStyleSheet()
BODY = ParagraphStyle('body', parent=ss['Normal'], fontName='Helvetica', fontSize=9.5, leading=13.5, textColor=INK,
                      spaceAfter=6)
SMALL = ParagraphStyle('small', parent=BODY, fontSize=8, leading=10.5, textColor=MUTED)
CELL = ParagraphStyle('cell', parent=BODY, fontSize=8, leading=10, spaceAfter=0)
CELLB = ParagraphStyle('cellb', parent=CELL, fontName='Helvetica-Bold')
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontName='Helvetica-Bold', fontSize=15, leading=19, textColor=INK,
                    spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='Helvetica-Bold', fontSize=11.5, leading=15,
                    textColor=ACCENT, spaceBefore=8, spaceAfter=4)
TITLE = ParagraphStyle('title', parent=ss['Title'], fontName='Helvetica-Bold', fontSize=21, leading=26,
                       textColor=INK, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle('sub', parent=BODY, alignment=TA_CENTER, textColor=MUTED, fontSize=10)
BULLET = ParagraphStyle('bullet', parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)
CAPTION = ParagraphStyle('cap', parent=SMALL, alignment=TA_CENTER, spaceAfter=8)

WIDTH = letter[0] - 1.5 * inch


def p(text, style=BODY):
  return Paragraph(text, style)


def bullets(items):
  return [Paragraph(t, BULLET, bulletText='•') for t in items]


def table(rows, col_widths=None, header=True, align_right_from=1):
  data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
  t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0, hAlign='LEFT')
  style = [
      ('LINEBELOW', (0, 0), (-1, 0), 0.8, INK),
      ('LINEBELOW', (0, 1), (-1, -1), 0.25, RULE),
      ('VALIGN', (0, 0), (-1, -1), 'TOP'),
      ('TOPPADDING', (0, 0), (-1, -1), 3),
      ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
      ('LEFTPADDING', (0, 0), (-1, -1), 4),
      ('RIGHTPADDING', (0, 0), (-1, -1), 4),
  ]
  if header:
    style.append(('BACKGROUND', (0, 0), (-1, 0), HEAD_BG))
  t.setStyle(TableStyle(style))
  return t


def figure(path, caption, max_w=WIDTH, max_h=3.6 * inch):
  w, h = PILImage.open(path).size
  scale = min(max_w / w, max_h / h)
  return KeepTogether([Image(str(path), width=w * scale, height=h * scale), p(caption, CAPTION)])


def pct(x, d=0):
  return '—' if pd.isna(x) else f'{100 * x:.{d}f}%'


def num(x, d=1):
  return '—' if pd.isna(x) else f'{x:.{d}f}'


def at_alarm_rate(curve, rate, col):
  # interpolate in log(alarm rate): the sweep is log-spaced
  c = curve.sort_values('alarm_onsets_per_min')
  return float(np.interp(np.log(rate), np.log(c['alarm_onsets_per_min']), c[col]))


def footer(canvas, doc):
  canvas.saveState()
  canvas.setFont('Helvetica', 7.5)
  canvas.setFillColor(MUTED)
  canvas.drawString(0.75 * inch, 0.5 * inch, 'Commit or Recover - TF++ failure analysis')
  canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f'Page {doc.page}')
  canvas.restoreState()


SITUATION_TEXT = {
    'junction turn / crossing': 'Collision while inside or just after a junction (left/right turns, crossing flows).',
    'lane change / side-swipe': 'Collision while changing lanes or angled 8-60 deg to the lane (merges, exits).',
    'opposite lane during bypass': 'Collision while in the opposite lane going around a blockage (heading >120 deg).',
    'stuck (route timeout)': 'Never collided, but stopped and never moved on until the route timed out.',
    'other vehicle conflict': 'Vehicle collisions on a straight lane not covered by the rules above (door opening, hard brake).',
    'lane departure': 'Left the route lanes (off-route infraction) on turns.',
    'pedestrian': 'Struck a pedestrian (crossing, parked-car emergence).',
    'static obstacle': 'Struck a static object (construction cones, invading-turn obstacles).',
    'rear-end (vehicle ahead)': 'Hit a vehicle ahead closer than 15 m on a straight lane.',
}


def main():
  ap = argparse.ArgumentParser()
  root = Path(__file__).resolve().parent
  ap.add_argument('--data', default=str(root / 'data' / 'combined'))
  ap.add_argument('--out', default=None)
  args = ap.parse_args()
  d = Path(args.data)
  out = Path(args.out) if args.out else d / 'TFpp_failure_analysis.pdf'
  fig = d / 'figures'

  routes = pd.read_parquet(d / 'routes.parquet')
  events = pd.read_parquet(d / 'events.parquet')
  summ = json.loads((d / 'summary.json').read_text())
  deep = json.loads((d / 'deep_dive_summary.json').read_text())
  fam = pd.read_csv(d / 'outcomes_by_family.csv')
  town = pd.read_csv(d / 'outcomes_by_town.csv')
  focus = pd.read_csv(d / 'outcomes_by_focus_scenario.csv')
  sit = pd.read_csv(d / 'situation_summary.csv')
  warn = pd.read_csv(d / 'warning_by_situation.csv')
  seeds = pd.read_csv(d / 'selected_routes_by_seed.csv')
  rep = pd.read_csv(d / 'same_seed_repeatability.csv')
  uni = pd.read_csv(d / 'univariate_label3s_moving.csv')
  cv = pd.read_csv(d / 'grouped_cv_with_speed_baseline.csv')
  mv = pd.read_csv(d / 'model_scores_moving_and_alarms.csv')
  oc = pd.DataFrame(deep['operating_curves'])

  routes['fail'] = routes['first_failure_kind'].notna() & (routes['first_failure_kind'] != '')
  n_runs, n_fail = len(routes), int(routes['fail'].sum())
  n_steps = summ['n_steps']
  km = routes['route_length'].sum() / 1000
  sim_h = routes['duration_game'].sum() / 3600
  n_pred = int(cv['failures'].iloc[0])

  models = ['single+temporal/gbm', 'single_frame/gbm', 'temporal/gbm', 'speed_only/gbm']
  names = {'single+temporal/gbm': 'Single-frame + temporal', 'single_frame/gbm': 'Single-frame only',
           'temporal/gbm': 'Temporal only', 'speed_only/gbm': 'Speed only (baseline)'}
  det = {m: {r: at_alarm_rate(oc[oc.model == m], r, 'detected_ge_1s') for r in (1, 3, 10)} for m in models}
  det2 = {m: {r: at_alarm_rate(oc[oc.model == m], r, 'detected_ge_2s') for r in (1, 3, 10)} for m in models}
  best, base = det['single+temporal/gbm'], det['speed_only/gbm']
  sit_counts = deep['situations']
  top2 = list(sit_counts.items())[:2]

  story = []
  # ---------------- Title + summary
  story += [Spacer(1, 0.3 * inch), p('Commit or Recover', TITLE),
            p('Where and why frozen TransFuser++ fails in CARLA, and whether failures can be predicted', SUB),
            p('CMPE249 team project - CARLA 0.9.15, Bench2Drive routes - analysis date 2026-11-06', SUB),
            Spacer(1, 0.25 * inch)]
  story.append(p('1. Executive summary', H1))
  story += bullets([
      f'<b>What ran:</b> {n_runs} route runs ({(routes.seed == 100).sum()} at seed 100 covering all suites, plus the '
      f'20 selected focus routes repeated at seeds 200 and 300). {n_steps:,} control steps at 20 Hz, '
      f'{km:.1f} km driven, {sim_h:.1f} h of simulated driving.',
      f'<b>How often it fails:</b> {n_fail} of {n_runs} runs ({pct(n_fail / n_runs)}) had a failure. '
      f'Mean driving score {routes.score_composed.mean():.1f}, mean route completion {routes.score_route.mean():.1f}%.',
      f'<b>What kind:</b> {summ["context"]["kind"]["collision_vehicle"]} vehicle collisions, '
      f'{summ["context"]["kind"]["collision_static"]} static, {summ["context"]["kind"]["collision_pedestrian"]} '
      f'pedestrian, {summ["context"]["kind"]["off_route_lanes"]} off-route, '
      f'{int((routes.first_failure_kind == "stuck_timeout").sum())} stuck until timeout. Vehicle-vs-vehicle '
      f'conflicts are {pct(summ["context"]["kind"]["collision_vehicle"] / n_fail)} of all failures.',
      f'<b>Where:</b> {top2[0][1]} failures happen in a <b>{top2[0][0]}</b> and {top2[1][1]} in a '
      f'<b>{top2[1][0]}</b>; together {pct((top2[0][1] + top2[1][1]) / n_fail)} of failures. By family, lane '
      f'merges fail most ({pct(fam.set_index("family").loc["lane_merge", "failure_rate"])}), then junctions '
      f'({pct(fam.set_index("family").loc["junction", "failure_rate"])}).',
      f'<b>Is it consistent?</b> Mostly. Of the 20 focus routes run at three seeds, '
      f'{deep["seed_consistency"]["3"]} failed every time and {deep["seed_consistency"]["0"]} never failed; only '
      f'{deep["seed_consistency"]["1"] + deep["seed_consistency"]["2"]} were mixed. A same-seed rerun matched on '
      f'{deep["same_seed_repeat"]["same_outcome"]} of {deep["same_seed_repeat"]["routes"]}. Failures are driven '
      f'by the scenario, not by random chance.',
      f'<b>Can we predict them?</b> Only weakly from TF++\'s own outputs. Step-level AUROC looks good '
      f'({cv.auroc.max():.2f}) but most of that is "the car is moving"; on moving steps only it drops to '
      f'{mv.auroc_moving.max():.2f}, versus {mv[mv.features == "speed_only"].auroc_moving.max():.2f} for speed '
      f'alone. At a usable 1 false alarm per minute the best model warns at least 1 s ahead for '
      f'{pct(best[1])} of failures, versus {pct(base[1])} for speed alone.',
      '<b>Recommendation:</b> the monitor needs scene information. TF++ already predicts bounding boxes of other '
      'actors (detect_boxes=1); feeding those (distance, closing speed, time-to-collision to the nearest predicted '
      'box) to the GRU is the most promising next step. Planner-uncertainty signals only rise in the last 1-2 s.',
  ])

  # ---------------- What ran
  story += [PageBreak(), p('2. What ran', H1)]
  story.append(p('Setup', H2))
  story += bullets([
      'Model: frozen TransFuser++ (carla_garage, all_towns checkpoint model_0030_0). No fine-tuning.',
      'Simulator: CARLA 0.9.15 with AdditionalMaps, run headless on SJSU coe-hpc3 A100 nodes via Slurm '
      '(2 nodes x 4 workers, shared claim queue so routes spread across workers).',
      'Routes and scenarios: Bench2Drive route set, evaluated with the Bench2Drive leaderboard and scenario '
      'runner (the carla_garage leaderboard silently skips several Bench2Drive scenario types, so its early '
      'results were discarded).',
      'Logging: per-step JSONL from the agent (controls, speed, planner outputs, uncertainty signals) plus a '
      'privileged ground-truth block (nearby actors, junction state, lane geometry) used only for labeling and '
      'situation analysis, never as a monitor input. Infraction events are recorded with their simulator frame.',
      'Robustness: a 15-minute stall watchdog was added to the runner because CARLA occasionally crashes '
      'mid-route and the evaluator would otherwise wait forever; hung routes are killed and retried.',
  ])
  story.append(p('Runs', H2))
  by_run = routes.groupby('run').agg(n=('fail', 'size'), fail=('fail', 'mean'), ds=('score_composed', 'mean'),
                                     rc=('score_route', 'mean'), seed=('seed', 'first')).reset_index()
  desc = {'all_seed100': 'All suites (route families + other Bench2Drive routes)',
          'selected_seed100': '20 selected focus routes', 'selected_seed200': '20 selected focus routes',
          'selected_seed300': '20 selected focus routes'}
  rows = [['Run', 'Contents', 'Seed', 'Routes', 'Failure rate', 'Driving score', 'Route completion']]
  for _, r in by_run.iterrows():
    rows.append([r.run, desc.get(r.run, ''), int(r.seed), int(r.n), pct(r.fail), num(r.ds), f'{r.rc:.1f}%'])
  rows.append(['<b>Total</b>', '', '', n_runs, pct(n_fail / n_runs), num(routes.score_composed.mean()),
               f'{routes.score_route.mean():.1f}%'])
  story.append(table(rows, [1.1 * inch, 2.3 * inch, 0.45 * inch, 0.55 * inch, 0.8 * inch, 0.8 * inch, 0.95 * inch]))
  story.append(Spacer(1, 6))
  story.append(p('Each route+seed pair is counted once; where a route was in both the all-suites run and the '
                 'selected run at seed 100 the duplicate was dropped. The 20 selected focus routes cover '
                 'junction, lane-merge and obstacle families, two to three routes per scenario type.', SMALL))

  story.append(p('All infraction events recorded', H2))
  ev = events.groupby('type').agg(n=('route_id', 'size'), routes=('route_id', 'nunique'),
                                  fail=('is_failure', 'max')).reset_index().sort_values('n', ascending=False)
  rows = [['Event type', 'Events', 'Routes affected', 'Counted as failure?']]
  for _, r in ev.iterrows():
    rows.append([r.type, int(r.n), int(r.routes), 'yes' if r.fail else 'no (minor)'])
  story.append(table(rows, [2.8 * inch, 0.8 * inch, 1.1 * inch, 1.4 * inch]))
  story.append(p('A run is a failure if it has a collision, leaves the route lanes, is blocked, or times out stuck. '
                 'Minimum-speed, red-light and emergency-vehicle infractions lower the driving score but are not '
                 'safety failures. The route\'s first failure is the one analysed below.', SMALL))

  # ---------------- Where
  story += [PageBreak(), p('3. Where TF++ fails', H1)]
  story.append(p('By scenario family', H2))
  rows = [['Family', 'Routes', 'Failure rate', 'Driving score', 'Route completion']]
  for _, r in fam.sort_values('failure_rate', ascending=False).iterrows():
    rows.append([r.family, int(r.n), pct(r.failure_rate, 1), num(r.mean_driving_score), f'{r.mean_route_completion:.1f}%'])
  story.append(table(rows, [1.5 * inch, 0.8 * inch, 1.0 * inch, 1.0 * inch, 1.2 * inch]))
  story.append(Spacer(1, 6))
  story.append(figure(fig / 'failure_rate_by_family.png', 'Failure rate by scenario family.', max_h=2.6 * inch))
  story.append(p('By focus scenario (selected routes, all three seeds)', H2))
  rows = [['Focus scenario', 'Runs', 'Failure rate', 'Driving score', 'Route completion']]
  for _, r in focus.iterrows():
    rows.append([r.focus_scenario, int(r.n), pct(r.failure_rate), num(r.mean_driving_score),
                 f'{r.mean_route_completion:.1f}%'])
  story.append(table(rows, [2.3 * inch, 0.6 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch]))
  story.append(p('AccidentTwoWays, HazardAtSideLane, NonSignalizedJunctionLeftTurn and SequentialLaneChange failed '
                 'on every run. EnterActorFlow, ParkedObstacle and T_Junction never caused a failure. '
                 'Unprotected left turns and going around an obstacle into oncoming traffic are the clearest '
                 'weaknesses.', BODY))
  story.append(figure(fig / 'failure_rate_by_focus_scenario.png', 'Failure rate by focus scenario.'))
  story.append(p('By town', H2))
  rows = [['Town', 'Routes', 'Failure rate', 'Driving score', 'Route completion']]
  for _, r in town.iterrows():
    rows.append([r.town, int(r.n), pct(r.failure_rate), num(r.mean_driving_score), f'{r.mean_route_completion:.1f}%'])
  story.append(table(rows, [1.3 * inch, 0.8 * inch, 1.0 * inch, 1.0 * inch, 1.2 * inch]))
  story.append(p('Most routes are in Town12 and Town13 (the large Bench2Drive towns), so the town numbers for the '
                 'small towns rest on 4-13 routes each and should not be over-read. Town03 stands out (55%, '
                 'completion 77%).', SMALL))
  story.append(figure(fig / 'failure_rate_by_town.png', 'Failure rate by town.'))
  story.append(p('Weather and time of day', H2))
  wet = routes.weather_precip > 20
  night = routes.weather_sun_alt < 0
  rows = [['Condition', 'Routes', 'Failure rate'],
          ['Dry (precipitation <= 20)', int((~wet).sum()), pct(routes.fail[~wet].mean())],
          ['Wet (precipitation > 20)', int(wet.sum()), pct(routes.fail[wet].mean())],
          ['Day (sun above horizon)', int((~night).sum()), pct(routes.fail[~night].mean())],
          ['Night (sun below horizon)', int(night.sum()), pct(routes.fail[night].mean())]]
  story.append(table(rows, [2.5 * inch, 0.8 * inch, 1.0 * inch]))
  story.append(p('Neither rain nor darkness raises the failure rate in this data; the scenario itself matters far '
                 'more than the weather.', BODY))

  # ---------------- Situations
  story += [PageBreak(), p('4. In which situations failures happen', H1)]
  story.append(p('Each failure was assigned to one situation with fixed rules over the privileged ground truth at '
                 'the failure moment (failure type, junction state, heading relative to the lane, current '
                 'command, nearest actor ahead). Rules are applied in order: stuck, pedestrian, static, lane '
                 'departure, junction, opposite lane, lane change, rear-end, other.', BODY))
  rows = [['Situation', 'Count', 'Share', 'Speed at failure (m/s)', 'Speed 1.5 s before', 'Braking before',
           'Top scenario types']]
  for _, r in sit.sort_values('n', ascending=False).iterrows():
    rows.append([r.situation, int(r.n), pct(r.n / n_fail), num(r.speed_at_fail), num(r.speed_1p5s_before),
                 pct(r.braking_share_before), r.top_scenario_types])
  story.append(table(rows, [1.35 * inch, 0.5 * inch, 0.45 * inch, 0.75 * inch, 0.7 * inch, 0.6 * inch, 2.65 * inch]))
  story.append(Spacer(1, 6))
  story.append(figure(fig / 'failures_by_situation.png', 'Failures by situation.', max_h=3.0 * inch))
  story.append(p('What each situation looks like', H2))
  story += bullets([f'<b>{k}</b> ({sit_counts.get(k, 0)}): {v}' for k, v in SITUATION_TEXT.items()
                    if sit_counts.get(k, 0)])
  story.append(p('Trends', H2))
  jn = sit.set_index('situation')
  story += bullets([
      f'<b>Failures happen at speed and without braking.</b> In junctions TF++ is at {num(jn.loc["junction turn / crossing", "speed_at_fail"])} m/s '
      f'when it hits, and braked in only {pct(jn.loc["junction turn / crossing", "braking_share_before"])} of the '
      f'1.5 s before. In other words, it does not see the conflict coming; it commits to the turn.',
      f'<b>Junction failures accelerate into the collision</b> (from {num(jn.loc["junction turn / crossing", "speed_1p5s_before"])} '
      f'to {num(jn.loc["junction turn / crossing", "speed_at_fail"])} m/s), typical of an unprotected left turn '
      'into crossing traffic or merging into a flow it misjudged.',
      f'<b>Lane-change failures are side-swipes at a {num(jn.loc["lane change / side-swipe", "heading_err_abs"])} deg angle</b> '
      'with about 5 actors within 20 m: TF++ cuts in without a gap (SequentialLaneChange, HighwayExit, '
      'HazardAtSideLane).',
      'Bypass failures (AccidentTwoWays, ConstructionObstacleTwoWays) happen with the car fully in the opposite '
      'lane (heading ~172 deg off the route lane) meeting oncoming traffic.',
      f'Pedestrian and "other vehicle" cases are the only ones with substantial braking beforehand '
      f'({pct(jn.loc["pedestrian", "braking_share_before"])} and {pct(jn.loc["other vehicle conflict", "braking_share_before"])}): '
      'TF++ reacts, but too late.',
      f'Only {pct(summ["context"]["in_junction_rate"])} of collisions occur with the ego strictly inside a '
      'junction polygon; the rest of the "junction" cases are just after exiting while the turn completes.',
  ])

  # ---------------- Seeds
  story += [PageBreak(), p('5. Repeatability across seeds', H1)]
  story.append(p('The 20 selected routes were run at seeds 100, 200 and 300 (traffic and scenario randomness '
                 'change with the seed). A failure that repeats on every seed is a systematic weakness of the '
                 'policy, not bad luck.', BODY))
  rows = [['Family', 'Focus scenario', 'Route', 'Seed 100', 'Seed 200', 'Seed 300', 'Failed seeds']]
  for _, r in seeds.iterrows():
    f = lambda v: 'FAIL' if str(v) == 'True' else 'ok'
    rows.append([r.family, r.focus_scenario, int(r.route_id), f(r['100.0']), f(r['200.0']), f(r['300.0']),
                 f'{int(r.n_failed_seeds)}/3'])
  story.append(table(rows, [0.8 * inch, 2.0 * inch, 0.6 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch, 0.8 * inch]))
  story.append(Spacer(1, 6))
  story += bullets([
      f'{deep["seed_consistency"]["3"]} routes failed on all three seeds, {deep["seed_consistency"]["0"]} never '
      f'failed, and only {deep["seed_consistency"]["1"] + deep["seed_consistency"]["2"]} '
      '(23670, 26956, 2509) were mixed.',
      f'Re-running the same seed gave the same outcome on {deep["same_seed_repeat"]["same_outcome"]} of '
      f'{deep["same_seed_repeat"]["routes"]} routes; the two differences (1790, 26956) show some simulator '
      'non-determinism even at a fixed seed.',
      'For the monitor this is useful: failure-prone situations are reproducible, so training data can be '
      'collected deliberately from these routes.',
  ])

  # ---------------- Precursors
  story += [PageBreak(), p('6. Precursors: what changes before a failure', H1)]
  story.append(p('Every logged signal was scored on its own for separating steps in the 3 s before a failure from '
                 'all other steps, using only steps where the car is moving (>2 m/s), so that "the car is '
                 'stopped, so it cannot crash" does not inflate the score. AUROC 0.5 is chance.', BODY))
  rows = [['Signal', 'Group', 'Direction', 'AUROC (moving)', 'AUPRC']]
  for _, r in uni.head(15).iterrows():
    rows.append([r.signal, r.group, 'higher before failure' if r.direction == '+' else 'lower before failure',
                 f'{r.auroc:.3f}', f'{r.auprc:.3f}'])
  story.append(table(rows, [1.9 * inch, 0.9 * inch, 1.4 * inch, 1.0 * inch, 0.8 * inch]))
  story.append(p(f'Base rate (share of moving steps within 3 s of a failure): {pct(uni.base_rate.iloc[0], 1)}.', SMALL))
  story += bullets([
      f'<b>No single signal reaches 0.70.</b> The best is the jitter of the predicted path end point over the '
      f'last second ({uni.signal.iloc[0]}, {uni.auroc.iloc[0]:.2f}), followed by path curvature and '
      'disagreement between consecutive planned paths.',
      'Speed and target speed alone score about 0.65-0.66: failures happen when TF++ is driving faster and '
      'wants to go faster.',
      'Speed-head uncertainty (entropy, top probability, margin) is weak (0.59-0.64), and lower entropy, not '
      'higher, comes before failures: TF++ is confidently wrong.',
      'Control-level signals (throttle, brake, steer, jerk, reversals) are close to chance.',
  ])
  story.append(PageBreak())
  story.append(figure(fig / 'precursor_traces.png', 'Signal traces aligned on the failure moment (t = 0), '
                      'failures versus matched non-failure windows.', max_h=3.2 * inch))
  story.append(figure(fig / 'precursors_by_situation.png', 'Precursor traces split by situation.', max_h=2.2 * inch))
  story.append(p('The traces show the key problem for a monitor: planner instability rises only in the last 1-2 s '
                 'before impact. Up to then, the failing runs look like normal driving.', BODY))

  # ---------------- Prediction
  story += [PageBreak(), p('7. Can we predict failures?', H1)]
  story.append(p(f'Classifiers were trained to flag steps within 3 s of a failure, using only signals TF++ itself '
                 f'produces. Evaluation is 5-fold cross-validation grouped by route, so a route at another seed '
                 f'never appears in both train and test. {n_pred} collision/off-route failures are scored (stuck '
                 f'timeouts have no impact moment). Four feature sets: single-frame (current outputs), temporal '
                 f'(1-2 s windowed statistics), both, and a speed-only baseline.', BODY))
  story.append(p('Ranking quality', H2))
  rows = [['Features', 'Model', 'AUROC (all steps)', 'AUROC (moving only)', 'AUPRC']]
  m = cv.merge(mv[['features', 'model', 'auroc_moving']], on=['features', 'model'])
  for _, r in m.iterrows():
    rows.append([r.features, r.model, f'{r.auroc:.3f}', f'{r.auroc_moving:.3f}', f'{r.auprc:.3f}'])
  story.append(table(rows, [1.4 * inch, 0.8 * inch, 1.2 * inch, 1.3 * inch, 0.8 * inch]))
  story.append(p('All-steps AUROC of 0.85 looks strong, but speed alone gets 0.83. On moving steps the best model '
                 f'is {mv.auroc_moving.max():.2f} against {mv[mv.features == "speed_only"].auroc_moving.max():.2f} '
                 'for speed alone: the planner and uncertainty signals add only about 0.04-0.05.', BODY))
  story.append(p('Usefulness as an alarm', H2))
  story.append(p('A monitor is judged by how many failures it warns about early enough to act, at a false-alarm '
                 'rate a driver could tolerate. A "5% per-step false positive rate" sounds low but works out to '
                 'about 10 separate false alarms per minute of driving. The table interpolates each GBM\'s '
                 'operating curve at 1, 3 and 10 false-alarm onsets per minute.', BODY))
  rows = [['Features (GBM)', 'Warned >=1 s @ 1/min', '@ 3/min', '@ 10/min', 'Warned >=2 s @ 1/min', '@ 3/min',
           '@ 10/min']]
  for mm in models:
    rows.append([names[mm]] + [pct(det[mm][r]) for r in (1, 3, 10)] + [pct(det2[mm][r]) for r in (1, 3, 10)])
  story.append(table(rows, [1.55 * inch, 1.05 * inch, 0.65 * inch, 0.7 * inch, 1.05 * inch, 0.65 * inch, 0.7 * inch]))
  story.append(Spacer(1, 6))
  story.append(figure(fig / 'warning_vs_alarm_rate.png', 'Share of failures warned at least 1 s ahead, against '
                      'false-alarm onsets per minute.', max_h=3.0 * inch))
  story.append(p('Which situations can be warned about (combined GBM at the 5% per-step setting)', H2))
  rows = [['Situation', 'Failures', 'Warned >=1 s', 'Warned >=2 s', 'Median lead time']]
  for _, r in warn.sort_values('n', ascending=False).iterrows():
    rows.append([r.situation, int(r.n), pct(r.detected_ge_1s), pct(r.detected_ge_2s), f'{r.median_lead_s:.2f} s'])
  story.append(table(rows, [2.0 * inch, 0.7 * inch, 1.0 * inch, 1.0 * inch, 1.2 * inch]))
  story.append(p('This setting costs about 10 false alarms per minute, so these are upper bounds. Bypasses into the '
                 'opposite lane are easy to flag (the car is visibly in the wrong lane for several seconds). '
                 'Lane changes and pedestrians are the hardest: median lead time near 1 s, too late to recover.',
                 BODY))
  story.append(figure(fig / 'warning_by_situation.png', 'Share of failures warned at least 1 s and 2 s ahead, by '
                      'situation.', max_h=3.0 * inch))

  # ---------------- Implications
  story += [PageBreak(), p('8. What this means for the monitor', H1)]
  story += bullets([
      '<b>The failures are predictable in kind but not in timing from TF++\'s outputs alone.</b> We know where '
      'TF++ fails (unprotected turns, lane changes into traffic, bypasses into oncoming lanes), and it fails '
      'there repeatably, but its own control, planning and uncertainty outputs only change in the last 1-2 s.',
      '<b>TF++ is confidently wrong.</b> Speed-head entropy is lower, not higher, before failures, so '
      'uncertainty-based "commit or recover" triggers will miss most failures.',
      '<b>Add scene inputs.</b> TF++ already decodes bounding boxes of surrounding actors (detect_boxes=1 in '
      'config.py, decoded in sensor_agent). Distance, closing speed and time-to-collision to the nearest '
      'predicted box in the planned path are the natural next features. The privileged ground truth logged '
      'in this study can be used to check how good those predicted boxes are.',
      '<b>Add context inputs.</b> Junction approach, the current route command (turn / lane change) and '
      'whether the ego is in the opposite lane are cheap to compute and line up with the failure situations.',
      '<b>Evaluate honestly.</b> Report results on moving steps, against a speed-only baseline, and as warnings '
      'per failure at a fixed number of false alarms per minute. Step-level AUROC overstates usefulness.',
      '<b>Target data collection.</b> The 8 routes that fail on every seed (2084, 3936, 2050, 23658, 24092, '
      '17563, 1852, 1790) are a ready-made hard set for training and testing the monitor.',
  ])

  story.append(p('9. Caveats', H1))
  story += bullets([
      f'{n_pred} scored failures is a small sample; per-situation numbers rest on 1-36 cases and confidence '
      'intervals are wide.',
      'The situation labels come from simple rules, not manual review of video. Borderline cases (for example a '
      'lane change just after a junction) go to whichever rule fires first.',
      'All prediction models are offline classifiers on logged signals, not the final GRU monitor, and no '
      'intervention was tested in closed loop.',
      'Route 23670 crashed CARLA repeatedly; its all-suites seed-100 run never completed and is covered by the '
      'selected-routes runs instead.',
      'Some simulator non-determinism remains even at a fixed seed (2 of 19 routes changed outcome on rerun).',
  ])

  story.append(p('10. Files and how to reproduce', H1))
  rows = [['What', 'Where (under ~/CMPE249/Commit-Or-Recover)'],
          ['Raw run results', 'carla_garage/results/&lt;suite&gt;_seed&lt;N&gt;/'],
          ['Route runner (with stall watchdog)', 'carla_garage/tools/run_bench2drive_routes.py'],
          ['Dataset builder', 'analysis/build_dataset.py'],
          ['Failure analysis', 'analysis/analyze_failures.py'],
          ['Deep dive (situations, alarms, seeds)', 'analysis/deep_dive.py'],
          ['This PDF', 'analysis/make_report_pdf.py'],
          ['Tables, parquet, figures', 'analysis/data/combined/ (figures in figures/)']]
  story.append(table(rows, [2.4 * inch, 4.4 * inch]))
  story.append(Spacer(1, 6))
  story.append(p('Reproduce: <font face="Courier">python analysis/build_dataset.py</font>, then '
                 '<font face="Courier">python analysis/analyze_failures.py --data analysis/data/combined</font>, '
                 '<font face="Courier">python analysis/deep_dive.py --data analysis/data/combined --repeat '
                 'carla_garage/results/selected_seed100 carla_garage/results/all_seed100</font>, and '
                 '<font face="Courier">python analysis/make_report_pdf.py</font>.', SMALL))

  doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                          topMargin=0.7 * inch, bottomMargin=0.75 * inch, title='Commit or Recover: TF++ failure analysis',
                          author='CMPE249 Commit or Recover team')
  doc.build(story, onFirstPage=footer, onLaterPages=footer)
  print(out)


if __name__ == '__main__':
  main()
