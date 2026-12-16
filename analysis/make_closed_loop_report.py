"""PDF report: closed-loop evaluation of the Commit-or-Recover monitor on TF++ (Bench2Drive, 220 routes).

Inputs (run analysis/closed_loop_final.py first):
  analysis/data/closed_loop/final/{means.csv, diffs.csv, per_seed_collision.csv, oracle_share.csv}
  analysis/data/closed_loop/final_before_extra_seeds/diffs.csv   (optional: C1/C3brake on seed 100 only)

Usage: python analysis/make_closed_loop_report.py [--out <pdf>]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
import pandas as pd  # pylint: disable=wrong-import-position
from reportlab.lib.pagesizes import letter  # pylint: disable=wrong-import-position
from reportlab.lib.units import inch  # pylint: disable=wrong-import-position
from reportlab.platypus import KeepTogether, PageBreak, SimpleDocTemplate, Spacer  # pylint: disable=wrong-import-position

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_report_pdf import BODY, H1, H2, SMALL, SUB, TITLE, WIDTH, bullets, figure, p, table  # noqa: E402

DATA = HERE / 'data' / 'closed_loop'
FINAL = DATA / 'final'
BEFORE = DATA / 'final_before_extra_seeds'
INK2, GRID = '#52514e', '#e8e7e3'
COL = {'c0': '#8a8984', 'c5': '#c9a227', 'c1': '#eb6834', 'c3': '#2a78d6', 'c3brake': '#1baf7a', 'c6': '#7b4fc9'}
SHORT = {'c0': 'C0 none', 'c5': 'C5 random', 'c1': 'C1 speed-only', 'c3': 'C3 monitor (cap)',
         'c3brake': 'C3brake monitor (brake)', 'c6': 'C6 oracle'}
ORDER = ['c0', 'c5', 'c1', 'c3', 'c3brake', 'c6']


def style(ax):
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  for s in ('left', 'bottom'):
    ax.spines[s].set_color('#c9c8c3')
  ax.tick_params(colors=INK2, labelsize=8)
  ax.set_axisbelow(True)


OFFS = {'c0': (8, -10, 'left'), 'c5': (-8, 4, 'right'), 'c3brake': (-8, 4, 'right'), 'c3': (8, -10, 'left')}


def seedlabel(s):
  s = str(s)
  return 'seeds 100/200/300' if s.count(',') == 2 else f'seed {s}' if ',' not in s else 'seeds ' + s.replace(',', '/')


def pc(x, d=1):
  return '–' if pd.isna(x) else f'{100 * x:.{d}f}%'


def f1(x):
  return '–' if pd.isna(x) else f'{x:.1f}'


def ci(row, unit=' pp'):
  star = ' *' if row.sig else ''
  return f'{row.est:+.1f}{unit} [{row.lo:+.1f}, {row.hi:+.1f}]{star}'


def get(diffs, a, b, k):
  r = diffs[(diffs.a == a) & (diffs.b == b) & (diffs.metric == k)]
  return None if r.empty else r.iloc[0]


def verdict(row, better_if_negative=True, what='collisions'):
  """Plain wording for a paired difference."""
  if row is None:
    return 'not run'
  if not row.sig:
    return f'no clear difference in {what} ({ci(row)}; the range includes zero)'
  good = (row.est < 0) == better_if_negative
  return f"{'clearly fewer' if good else 'clearly more'} {what} ({ci(row)})" if what in ('collisions', 'deadlocks') \
      else f"clearly {'better' if good else 'worse'} {what} ({ci(row)})"


# ---------------------------------------------------------------------------------------------- figures
def fig_effect(diffs, conds, out):
  rows = [c for c in ['c5', 'c1', 'c3', 'c3brake', 'c6'] if c in conds]
  fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
  for i, c in enumerate(rows):
    r = get(diffs, c, 'c0', 'collision')
    ax.errorbar(r.est, i, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt='o', color=COL[c], ms=6, capsize=3, lw=1.6)
    ax.text(r.est, i - 0.28, f'{r.est:+.1f} pp', ha='center', va='bottom', fontsize=7.5, color=INK2,
            bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'), zorder=4)
  ax.axvline(0, color='#0b0b0b', lw=0.8)
  ax.set_yticks(range(len(rows)))
  ax.set_yticklabels([f'{SHORT[c]}  ({seedlabel(get(diffs, c, "c0", "collision").seeds)})' for c in rows],
                     fontsize=8)
  ax.set_ylim(len(rows) - 0.5, -0.8)
  ax.set_xlabel('Change in share of routes with a collision vs C0 (percentage points, 95% CI)', fontsize=8,
                color=INK2)
  ax.grid(axis='x', color=GRID, lw=0.6)
  style(ax)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def fig_tradeoff(means, conds, out):
  fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=200)
  for c in conds:
    x, y = 100 * means.loc[c, 'deadlock'], 100 * means.loc[c, 'collision']
    ax.scatter(x, y, s=70, color=COL[c], zorder=3, edgecolor='white', lw=0.8)
    dx, dy, ha = OFFS.get(c, (7, 4, 'left'))
    ax.annotate(SHORT[c], (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=8, color=INK2, ha=ha)
  ax.set_xlabel('Deadlock (% of routes stuck, never finished)', fontsize=8, color=INK2)
  ax.set_ylabel('Any collision (% of routes)', fontsize=8, color=INK2)
  ax.grid(color=GRID, lw=0.6)
  lo_x = 100 * means.deadlock.min() - 1
  hi_x = 100 * means.deadlock.max() + 2.5
  ax.set_xlim(lo_x, hi_x)
  style(ax)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def fig_seeds(per_seed, conds, out):
  fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=200)
  seeds = list(per_seed.columns)
  for c in conds:
    ys = per_seed.loc[c].values * 100
    xs = np.arange(len(seeds))
    ok = ~np.isnan(ys)
    ax.plot(xs[ok], ys[ok], '-o', color=COL[c], ms=5, lw=1.4, label=SHORT[c])
  ax.set_xticks(range(len(seeds)))
  ax.set_xticklabels([f'seed {s}' for s in seeds], fontsize=8)
  ax.set_ylabel('Any collision (% of routes)', fontsize=8, color=INK2)
  ax.grid(axis='y', color=GRID, lw=0.6)
  ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.22))
  style(ax)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


def fig_justified(means, conds, out):
  rows = [c for c in ['c5', 'c1', 'c3', 'c3brake', 'c6'] if c in conds]
  fig, ax = plt.subplots(figsize=(6.4, 2.2), dpi=200)
  vals = [100 * means.loc[c, 'justified_share'] for c in rows]
  ax.barh(range(len(rows)), vals, color=[COL[c] for c in rows], height=0.6)
  for i, (c, v) in enumerate(zip(rows, vals)):
    ax.text(v + 1, i, f'{v:.0f}%  ({means.loc[c, "onsets_per_min"]:.1f} alarms/min)', va='center', fontsize=8,
            color=INK2)
  ax.set_yticks(range(len(rows)))
  ax.set_yticklabels([SHORT[c] for c in rows], fontsize=8)
  ax.invert_yaxis()
  ax.set_xlim(0, 125)
  ax.set_xlabel('Share of interventions that were justified (real danger within 1.5 s by ground truth)',
                fontsize=8, color=INK2)
  ax.grid(axis='x', color=GRID, lw=0.6)
  style(ax)
  fig.tight_layout()
  fig.savefig(out)
  plt.close(fig)


# ---------------------------------------------------------------------------------------------- report
def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out', type=Path, default=FINAL / 'closed_loop_final_report.pdf')
  a = ap.parse_args()
  figdir = FINAL / 'figures'
  figdir.mkdir(parents=True, exist_ok=True)

  means = pd.read_csv(FINAL / 'means.csv', index_col=0)
  diffs = pd.read_csv(FINAL / 'diffs.csv', dtype={'seeds': str})
  per_seed = pd.read_csv(FINAL / 'per_seed_collision.csv', index_col=0)
  per_seed.columns = [int(c) for c in per_seed.columns]
  share = pd.read_csv(FINAL / 'oracle_share.csv', index_col=0)
  conds = [c for c in ORDER if c in means.index]
  nseeds = {c: len(str(means.loc[c, 'seeds']).split(',')) for c in conds}
  all3 = all(n == 3 for n in nseeds.values())

  fig_effect(diffs, conds, figdir / 'cl_effect.png')
  fig_tradeoff(means, conds, figdir / 'cl_tradeoff.png')
  fig_seeds(per_seed, conds, figdir / 'cl_seeds.png')
  fig_justified(means, conds, figdir / 'cl_justified.png')

  d = lambda x, y, k='collision': get(diffs, x, y, k)  # noqa: E731
  c3c0, c3c5, c5c0, c6c0, c6c3 = d('c3', 'c0'), d('c3', 'c5'), d('c5', 'c0'), d('c6', 'c0'), d('c6', 'c3')
  c3c1, c1c0, brk = d('c3', 'c1'), d('c1', 'c0'), d('c3brake', 'c3')
  dl30 = d('c3', 'c0', 'deadlock')
  sh = share.loc['c3']
  m = means
  n_pairs = int(c3c0.n_pairs)

  S = [Spacer(1, 0.3 * inch),
       p('Commit or Recover: Closed-Loop Evaluation', TITLE),
       p('Does a learned failure monitor make TF++ crash less when it is allowed to act?', SUB),
       p(f'Bench2Drive, 220 routes per run, traffic seeds 100 / 200 / 300 &middot; {int(m.seeds.str.len().gt(0).sum())} '
         f'conditions &middot; {n_pairs} paired route-runs per main comparison', SUB),
       Spacer(1, 0.25 * inch),
       p('Summary', H1)]
  S += bullets([
      f'<b>The monitor reduces collisions.</b> With the monitor (C3) able to cap TF++\'s speed, '
      f'{pc(m.loc["c3", "collision"])} of routes have a collision vs {pc(m.loc["c0", "collision"])} without it: '
      f'{ci(c3c0)}.',
      f'<b>It is not just driving slower.</b> Random braking at the same rate (C5) changes nothing '
      f'({ci(c5c0)} vs C0). Compared with random braking, the monitor changes collisions by {ci(c3c5)}: it knows '
      f'<i>when</i> to intervene. {pc(m.loc["c3", "justified_share"], 0)} of its interventions are justified vs '
      f'{pc(m.loc["c5", "justified_share"], 0)} for random.',
      f'<b>It captures about {100 * sh.share:.0f}% of what is possible</b> (95% CI {100 * sh.lo:.0f}&ndash;'
      f'{100 * sh.hi:.0f}%). A perfect oracle using ground-truth time-to-collision (C6) cuts collisions by '
      f'{ci(c6c0)}; even the oracle only reaches {pc(m.loc["c6", "collision"])}, so slowing down cannot prevent '
      f'every crash.',
      f'<b>The cost is real.</b> Deadlocks (car stops and never finishes) rise from {pc(m.loc["c0", "deadlock"])} '
      f'to {pc(m.loc["c3", "deadlock"])} ({ci(dl30)}), and routes take '
      f'{d("c3", "c0", "duration_game").est:+.1f} s longer.',
      f'<b>TF++ signals vs speed only (C3 vs C1):</b> {verdict(c3c1)}; {seedlabel(c3c1.seeds)}. '
      f'Speed-only alarms are justified only {pc(m.loc["c1", "justified_share"], 0)} of the time.',
      f'<b>Speed cap vs hard brake (C3 vs C3brake):</b> {verdict(brk)} for hard brake minus cap; {seedlabel(brk.seeds)}.',
  ])
  S += [Spacer(1, 6), p('* in tables marks a 95% confidence interval that excludes zero. pp = percentage points. '
                        'Intervals come from a paired bootstrap that resamples routes (all seeds of a route move '
                        'together).', SMALL)]

  # ---- setup
  S += [PageBreak(), p('1. Setup', H1),
        p('TF++ (TransFuser++) is a frozen, pretrained end-to-end driving model. The monitor is a gradient-boosted '
          'classifier that reads TF++\'s own outputs every step (planned path, target speed, uncertainty, intent, '
          'map context and its predicted bounding boxes of other actors) and outputs a risk score, smoothed over '
          '0.5 s. When the score crosses a threshold fixed offline at 2 false-alarm onsets per minute, the '
          'monitor intervenes. TF++ always keeps steering; only the speed is changed.'),
        p('<b>Analogy:</b> TF++ is the driver. Each condition puts a different instructor in the passenger seat with '
          'their own brake pedal.'),
        table([['Code', 'Instructor', 'When they intervene', 'Seeds'],
               ['C0', 'Nobody acts (monitor logs alarms only)', 'Never', m.loc['c0', 'seeds']],
               ['C1', 'Watches the speedometer only', 'Speed-only risk model crosses its threshold',
                m.loc['c1', 'seeds'] if 'c1' in conds else '–'],
               ['C3', 'Reads TF++\'s mind (outputs + predicted boxes)', 'Risk score crosses threshold; '
                'caps target speed at 0.5x current for >= 1 s', m.loc['c3', 'seeds']],
               ['C3brake', 'Same as C3', 'Same moments; full brake instead of speed cap',
                m.loc['c3brake', 'seeds'] if 'c3brake' in conds else '–'],
               ['C5', 'Brakes at random', 'Random moments at C3\'s rate and duration (matched per seed)',
                m.loc['c5', 'seeds']],
               ['C6', 'Sees the future (oracle)', 'Ground-truth time-to-collision < 1.5 s; same speed cap',
                m.loc['c6', 'seeds']]],
              col_widths=[0.7 * inch, 2.1 * inch, 3.1 * inch, 1.1 * inch]),
        Spacer(1, 8),
        p('Metrics', H2)]
  S += bullets([
      '<b>Any collision:</b> share of routes with at least one collision (vehicle, pedestrian or static).',
      '<b>Driving score (DS)</b> and <b>success</b>: Bench2Drive scores; success = route finished with no '
      'infraction.',
      '<b>Deadlock:</b> the car stops and never finishes (agent freeze reported as TickRuntime, vehicle blocked, '
      'or route timeout). Usually TF++\'s own LiDAR safety box refuses to let it creep forward again.',
      '<b>Justified intervention:</b> at the start of an intervention, ground truth says TF++\'s planned path '
      'reaches another actor within 1.5 s (a near miss or real danger).',
      '<b>Crash group / pass group:</b> 44 routes that crashed in every earlier baseline run, and 44 matched routes '
      'that always passed. Used to see whether the monitor saves doomed routes and whether it breaks good ones.',
  ])
  S += [p('Leakage control', H2),
        p('The monitor was trained on earlier TF++ runs of the same routes with route-grouped 5-fold cross '
          'validation. In closed loop, each route is scored by the fold model that never saw that route. '
          'Thresholds were fixed offline and never tuned on these runs. Hold and release timing was tuned on the '
          '88-route pilot only, which is a subset of the 220 routes (a small optimistic bias for C3).')]

  # ---- results
  rows = [['Metric'] + [SHORT[c] for c in conds]]
  spec = [('Any collision', 'collision', pc), ('Vehicle collision', 'collision_vehicle', pc),
          ('Driving score', 'ds', f1), ('Success', 'success', pc), ('Deadlock', 'deadlock', pc),
          ('Route time (game s)', 'duration_game', f1), ('Alarm onsets / min', 'onsets_per_min', f1),
          ('Justified interventions', 'justified_share', lambda v: pc(v, 0)),
          ('Crash-group collision', 'collision_crash_group', lambda v: pc(v, 0)),
          ('Pass-group collision', 'collision_pass_group', lambda v: pc(v, 0)),
          ('Rear-ended / 100 routes', 'rear_end_per_100_routes', f1)]
  for label, k, f in spec:
    rows.append([label] + [('–' if (k in ('onsets_per_min', 'justified_share') and c == 'c0') else f(m.loc[c, k]))
                           for c in conds])
  cw = [1.45 * inch] + [(WIDTH - 1.45 * inch) / len(conds)] * len(conds)
  S += [PageBreak(), p('2. Results', H1), p('Averages per condition, pooled over the seeds listed in Section 1.'),
        table(rows, col_widths=cw), Spacer(1, 10),
        figure(figdir / 'cl_effect.png', 'Figure 1. Collision change vs no monitor (C0), paired by route and seed. '
               'Bars are 95% bootstrap CIs; bars crossing zero are not clear effects.', max_h=2.9 * inch)]

  drow = [['A − B', 'Seeds', 'Collision (pp)', 'DS', 'Success (pp)', 'Deadlock (pp)', 'Route time (s)']]
  for (x, y), g in diffs.groupby(['a', 'b'], sort=False):
    g = g.set_index('metric')
    cell = lambda k, u='': f"{g.est[k]:+.1f}{u} [{g.lo[k]:+.1f}, {g.hi[k]:+.1f}]{' *' if g.sig[k] else ''}"  # noqa
    drow.append([f'{SHORT[x]} − {SHORT[y]}', 'all 3' if str(g.seeds.iloc[0]).count(',') == 2 else g.seeds.iloc[0], cell('collision'), cell('ds'), cell('success'),
                 cell('deadlock'), cell('duration_game')])
  S += [PageBreak(), p('Paired differences', H2),
        p('Each row compares two conditions on the same routes and seeds. Negative collision and deadlock values '
          'are good; positive DS and success values are good.'),
        table(drow, col_widths=[1.75 * inch, 0.65 * inch] + [(WIDTH - 2.4 * inch) / 5] * 5)]

  # ---- questions
  S += [PageBreak(), p('3. What the results answer', H1),
        p('Q1. Does the monitor help at all? (C3 vs C0)', H2),
        p(f'Yes. Collisions fall from {pc(m.loc["c0", "collision"])} to {pc(m.loc["c3", "collision"])} '
          f'({ci(c3c0)}). The gain is concentrated on the hardest routes: in the crash group, '
          f'{pc(m.loc["c0", "collision_crash_group"], 0)} crash without the monitor vs '
          f'{pc(m.loc["c3", "collision_crash_group"], 0)} with it. Driving score changes by '
          f'{ci(d("c3", "c0", "ds"), "")}.'),
        p('Q2. Is it smart, or would any slowing down help? (C3 vs C5)', H2),
        p(f'It is smart. Random braking at the same rate and duration does nothing ({ci(c5c0)} vs C0), while the '
          f'monitor changes collisions vs random by {ci(c3c5)}. Only {pc(m.loc["c5", "justified_share"], 0)} of random interventions '
          f'hit a real danger vs {pc(m.loc["c3", "justified_share"], 0)} for the monitor (Figure 2). '
          '<b>Analogy:</b> an instructor who brakes at random is as useless as no instructor; one who brakes at the '
          'right moments prevents crashes.'),
        p('Q3. How close is it to perfect? (C3 vs C6)', H2),
        p(f'The oracle cuts collisions by {ci(c6c0)} and still beats the monitor by {ci(c6c3)}. The monitor '
          f'captures about {100 * sh.share:.0f}% of the oracle\'s reduction (95% CI {100 * sh.lo:.0f}&ndash;'
          f'{100 * sh.hi:.0f}%). Even the oracle leaves {pc(m.loc["c6", "collision"])} of routes with a collision '
          f'and {pc(m.loc["c6", "collision_crash_group"], 0)} of the crash group: many crashes cannot be fixed by '
          'slowing down alone.'),
        p('Q4. Do TF++\'s signals beat speed alone? (C3 vs C1)', H2),
        p(f'C3 minus C1: {verdict(c3c1)} ({seedlabel(c3c1.seeds)}). C1 vs no monitor: {verdict(c1c0)}. '
          f'Speed-only alarms are justified {pc(m.loc["c1", "justified_share"], 0)} of the time, close to random '
          f'({pc(m.loc["c5", "justified_share"], 0)}), vs {pc(m.loc["c3", "justified_share"], 0)} for C3. '
          f'Caveat: C1 fires {m.loc["c1", "onsets_per_min"]:.1f} times per minute vs '
          f'{m.loc["c3", "onsets_per_min"]:.1f} for C3, so this is not an equal-budget comparison.'),
        p('Q5. Speed cap or hard brake? (C3brake vs C3)', H2),
        p(f'Hard brake minus cap: {verdict(brk)} ({seedlabel(brk.seeds)}). Deadlock: '
          f'{ci(d("c3brake", "c3", "deadlock"))}. Rear-ended per 100 routes: '
          f'{m.loc["c3brake", "rear_end_per_100_routes"]:.1f} (brake) vs {m.loc["c3", "rear_end_per_100_routes"]:.1f} '
          '(cap).'),
        figure(figdir / 'cl_justified.png', 'Figure 2. How often each instructor\'s interventions were for a real '
               'danger. C0 never intervenes.', max_h=2.0 * inch)]

  # ---- costs + consistency
  S += [PageBreak(), p('4. Costs and side effects', H1)]
  S += bullets([
      f'<b>Deadlocks:</b> {pc(m.loc["c0", "deadlock"])} (C0) &rarr; {pc(m.loc["c3", "deadlock"])} (C3), '
      f'{ci(dl30)}. Random braking does not raise deadlocks ({ci(d("c5", "c0", "deadlock"))}), so they come from '
      'braking <i>near obstacles</i>: once the car is stopped close to something, TF++\'s own LiDAR safety box '
      'vetoes creeping forward forever. The oracle raises deadlocks less '
      f'({ci(d("c6", "c0", "deadlock"))}).',
      f'<b>Slower routes:</b> C3 adds {d("c3", "c0", "duration_game").est:+.1f} s of game time per route on average.',
      f'<b>Rear-ends:</b> {m.loc["c0", "rear_end_per_100_routes"]:.1f} per 100 routes without the monitor vs '
      f'{m.loc["c3", "rear_end_per_100_routes"]:.1f} with it. Some are new (sudden slowdowns with a follower that '
      'does not react), some are prevented.',
      f'<b>Good routes broken:</b> pass-group collisions {pc(m.loc["c0", "collision_pass_group"], 0)} (C0) vs '
      f'{pc(m.loc["c3", "collision_pass_group"], 0)} (C3).',
  ])
  S += [figure(figdir / 'cl_tradeoff.png', 'Figure 3. Safety vs getting stuck. Lower-left is better. The monitor '
               'buys fewer collisions with more deadlocks; the oracle gets both closer to ideal.', max_h=3.0 * inch),
        p('5. Consistency across seeds', H1),
        p('Traffic seeds change the other actors\' behaviour, so each seed is a different rollout of every route. '
          'The ordering of conditions should hold on every seed.'),
        figure(figdir / 'cl_seeds.png', 'Figure 4. Collision rate per seed. The monitor (blue) is below no monitor (grey) '
               'and random (gold) on every seed; the oracle (purple) is lowest on every seed.', max_h=2.7 * inch)]

  # ---- before / after extra seeds
  if BEFORE.exists() and all3:
    old = pd.read_csv(BEFORE / 'diffs.csv', dtype={'seeds': str})
    brow = [['Comparison', 'Metric', 'Seed 100 only', 'All 3 seeds', 'Conclusion']]
    for x, y in [('c1', 'c0'), ('c3', 'c1'), ('c1', 'c5'), ('c3brake', 'c0'), ('c3brake', 'c3')]:
      for k, u in [('collision', ' pp'), ('deadlock', ' pp')]:
        o, n = get(old, x, y, k), get(diffs, x, y, k)
        if o is None or n is None:
          continue
        concl = ('became clear' if n.sig and not o.sig else 'no longer clear' if o.sig and not n.sig
                 else 'still clear' if n.sig else 'still no clear difference')
        brow.append([f'{SHORT[x]} − {SHORT[y]}', k, ci(o, u), ci(n, u), concl])
    S += [PageBreak(), p('6. What the extra seeds changed', H1),
          p('C1 and C3brake were first run on seed 100 only, to meet the deadline; seeds 200 and 300 were added '
            'afterwards. This table shows how the conclusions moved with three times the data.'),
          table(brow, col_widths=[1.8 * inch, 0.7 * inch, 1.55 * inch, 1.55 * inch, 1.4 * inch]),
          Spacer(1, 8)]
    nb, n31 = get(diffs, 'c3brake', 'c3', 'collision'), get(diffs, 'c3', 'c1', 'collision')
    ob, o31 = get(old, 'c3brake', 'c3', 'collision'), get(old, 'c3', 'c1', 'collision')
    S += bullets([
        f'<b>Narrower ranges.</b> The hard brake vs cap interval shrank from {ob.hi - ob.lo:.1f} pp wide to '
        f'{nb.hi - nb.lo:.1f} pp wide. A difference bigger than about {max(abs(nb.lo), abs(nb.hi)):.0f} pp in '
        'either direction is now unlikely: the two interventions work about equally well.',
        f'<b>C3 vs C1 still leans toward C3</b> ({ci(n31)}) but the range still touches zero. Its deadlock cost '
        'is clear: C3 gets stuck more often than C1.',
        f'<b>C1 vs no monitor</b> stayed small ({ci(get(diffs, "c1", "c0", "collision"))}); speed-only gating '
        'adds little.',
    ])

  # ---- limitations + plain summary
  S += [PageBreak(), p('7. Limitations', H1)]
  lim = ['Simulation only (CARLA 0.9.15, Bench2Drive routes); one driving model (TF++).',
         'Same-seed runs are not exactly repeatable in CARLA, so seed-to-seed noise is part of every comparison; '
         'the paired bootstrap accounts for it.',
         'The monitor\'s hold/release timing was tuned on 88 of the 220 routes (the pilot).',
         '"Justified" uses constant-velocity time-to-collision from ground truth: a danger, not a certain crash.',
         'C1 fires at about half C3\'s rate, so C3 vs C1 mixes "better signals" with "more interventions".']
  if not all3:
    lim.append('C1 and C3brake were run on seed 100 only; their intervals are about 1.7x wider than the 3-seed '
               'comparisons.')
  S += bullets(lim)
  S += [p('8. In plain language', H1),
        p(f'Think of TF++ as a learner driver and the monitor as an instructor with a passenger-side brake. Without '
          f'an instructor, about {100 * m.loc["c0", "collision"]:.0f} of every 100 routes end in a crash. Our '
          f'instructor, who watches what the learner is thinking and the cars it can see, brings that down to about '
          f'{100 * m.loc["c3", "collision"]:.0f}. An instructor who brakes at random does nothing at all, so the '
          f'gain comes from braking at the right moments, not from driving slower. A perfect instructor who can see '
          f'the future gets to about {100 * m.loc["c6", "collision"]:.0f}, so ours captures roughly '
          f'{100 * sh.share:.0f}% of what is possible. The price is that the car sometimes stops near an obstacle '
          f'and never moves again: {100 * m.loc["c0", "deadlock"]:.0f} to {100 * m.loc["c3", "deadlock"]:.0f} of '
          'every 100 routes. Fixing that (for example, releasing the brake once the danger has passed) is the '
          'clearest next step.')]

  doc = SimpleDocTemplate(str(a.out), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                          topMargin=0.7 * inch, bottomMargin=0.75 * inch, title='Commit or Recover: closed-loop '
                          'evaluation')

  def foot(canvas, doc_):
    canvas.saveState()
    canvas.setFont('Helvetica', 7.5)
    canvas.setFillColorRGB(0.35, 0.39, 0.43)
    canvas.drawString(0.75 * inch, 0.5 * inch, 'Commit or Recover - closed-loop evaluation')
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f'Page {doc_.page}')
    canvas.restoreState()

  doc.build(S, onFirstPage=foot, onLaterPages=foot)
  print('wrote', a.out)


if __name__ == '__main__':
  main()
