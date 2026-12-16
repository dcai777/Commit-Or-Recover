# Documentation

Final results are in the [paper](../paper/Plan_Against_Perception.pdf) and the [root README](../README.md). This folder holds the setup guide, the reports behind each step and the project's working documents.

## Setup and logging

| File | Content |
|---|---|
| [setup.md](setup.md) | CARLA 0.9.15, Python environment, TF++ checkpoints, running routes |
| [tfpp_sample_output_v2.md](tfpp_sample_output_v2.md) | TF++ log format (schema v2): every field with a sample record |
| [tfpp_sample_output_v1.md](tfpp_sample_output_v1.md) | First log format (v1), kept for reference |

## Reports

| File | Content |
|---|---|
| [tfpp_failure_analysis_v2.md](tfpp_failure_analysis_v2.md) | TF++ collision analysis: categories, detection and timing (also as [PDF](tfpp_failure_analysis.pdf)) |
| [drivetransformer_analysis.md](drivetransformer_analysis.md) | DriveTransformer: collision analysis and offline monitor, compared with TF++ |
| [closed_loop_plan.md](closed_loop_plan.md) | Design of the closed-loop evaluation |
| [closed_loop/](closed_loop/) | Closed-loop results: tables, figures, full report PDF and [videos](closed_loop/videos/README.md) |
| [research_log.md](research_log.md) | Chronological TF++ research log (Findings 1–8), with figures in [figures/](figures/) |
| [oracle_videos/](oracle_videos/) | Oracle speed-cap check: one crash avoided, one only postponed |

## Project documents

| File | Content |
|---|---|
| [Commit_or_Recover_Project_Proposal.pdf](Commit_or_Recover_Project_Proposal.pdf) | Original proposal |
| [literature_sota_survey_commit_or_recover.md](literature_sota_survey_commit_or_recover.md) | Literature survey |
| [novelty_risk_critique.md](novelty_risk_critique.md) | Novelty and feasibility critique of the proposal |
| [milestones.md](milestones.md) | Project milestones |
| `Commit or Recover - Presentation.pptx` | Mid-project presentation |

The proposal, survey, research log and presentation were written before the final analysis. Where their numbers differ from the paper, the paper is the final version.
