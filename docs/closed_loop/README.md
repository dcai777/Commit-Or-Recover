# Closed-loop evaluation: final outputs

Summary in [Finding 8 of the research log](../research_log.md#finding-8-in-closed-loop-the-monitor-cuts-collisions-by-5-points-and-not-just-by-slowing-down); how to reproduce in [analysis/README.md](../../analysis/README.md#closed-loop-evaluation-finding-8).

| File | Content |
|---|---|
| `closed_loop_final_report.pdf` | Full report: setup, results, five questions, costs, per-seed consistency, limitations |
| `summary.md` | All tables in Markdown |
| `means.csv` | Per-condition means pooled over seeds |
| `diffs.csv` | Paired differences with 95% route-bootstrap CIs |
| `per_seed_collision.csv` | Collision rate per condition and seed |
| `oracle_share.csv` | Share of the oracle's collision reduction captured |
| `figures/` | Figures used in the report |
| `videos/` | Six closed-loop videos with descriptions of each situation ([videos/README.md](videos/README.md)) |

Conditions: C0 no monitor, C1 speed-only monitor, C3 TF++ outputs + boxes monitor with speed cap, C3brake same with hard brake, C5 random braking at C3's rate, C6 ground-truth oracle. 220 routes × seeds 100/200/300 each.
