# Five tests on the same 16 trajectories

[Overview](../README.md) · [Protocol](../PROTOCOL.md) · [Interactive report](../docs/interactive.html) · [All scores](../results/followup/summary.csv)

The follow-up reuses the bounded panel from the noise study. The 16 paths each have a nominal and a mixed-error window. At 10 Hz, the usual five seconds span 51 timestamps. Each task uses only measurements available by the cutoff. The first four studies score the state at the cutoff. Forecasting scores positions beyond it.

## Accounting for the 432 new replies

| Study | Additional replies | Reuse |
|---|---:|---|
| Repeated estimation | 128 | Four new Medium replies per window plus the original |
| Error removal | 80 | Five changes for each of 16 mixed-error paths |
| Reasoning effort | 96 | Low, High and Xhigh for each window. Medium uses repeat 5 |
| History length | 96 | One, three and ten seconds. Five seconds uses the original reply |
| Forecast | 32 | Each reply gives three positions, for 96 scored predictions |

The [archive](../results/followup/astra.jsonl) has one line per successful new reply. The initial 32 Direct and 32 Hybrid replies are in [the bounded panel](../results/noise/bounded.jsonl). Failed attempts were excluded and retried. In the execution code the effort batch includes repeat 5 and the repeat batch schedules repeats 2–4. The table assigns repeat 5 to the repeat study once. The three prediction horizons share one response, so summing time or tokens across them would triple-count usage.

## 1. Repeatability

Across five Medium runs, combined position RMSE ranged from 43.22 to 55.42 m. With all other estimates fixed, the ranks were **1, 2, 5, 2 and 3**. With nominal noise alone, the ranks were 14, 13, 16, 14 and 16. With mixed errors, they were 1, 2, 5, 1 and 2. The largest distance between two estimated positions for one input was 133.30 m on path 06 with mixed errors.

Sampling one of the five replies independently per window gave 11,032 of 50,000 combinations below the fixed Transformer score (22.06%). That fraction describes the observed replies. It cannot predict a win rate on unseen paths. Averaging the five replies component by component gave 45.50 m and the coordinate median gave 46.62 m. Both require five replies.

[Run scores](../results/followup/repeat_rounds.csv) · [Spread by input](../results/followup/dispersion.csv) · [Resampling](../results/followup/repeat_resampling.csv) · [Ensembles](../results/followup/repeat_ensemble.csv)

## 2. Removing one error at a time

The [paired generator](variants.py) preserves the trajectory and underlying random draws. The full mixed profile gave 58.35 m on the first run. Restoring the final five measurements gave 44.02 m. Returning the noise scale to nominal gave 44.16 m. Removing scattered misses, the burst or drift gave 57.14, 57.24 and 60.98 m respectively. Each changed input was evaluated once. The changes can interact and cannot be summed.

[All five baselines](../results/followup/ablation_baselines.csv) · [Paired effects](../results/followup/paired_effects.csv)

## 3. Reasoning effort

| Setting | Position RMSE (m) | Velocity RMSE (m/s) | Median CLI time (s) |
|---|---:|---:|---:|
| Low | 46.00 | 20.41 | 17.1 |
| Medium | 48.97 | 24.23 | 25.1 |
| High | 38.73 | 16.14 | 58.6 |
| Xhigh | 38.69 | 17.41 | 97.4 |

One reply per window and setting. The 28.1 s Medium time in the first part of the video is run 1. The comparison above uses run 5. The plan randomized order, but the archive spans batches and retries. Xhigh finished closer than High on 15 of 32 inputs. Removing each path in turn gave eight position wins for High, seven for Xhigh and one for Medium. High had the lowest velocity RMSE in all 16 comparisons.

[Timing](../results/followup/timing.csv) · [Paired effort differences](../results/followup/effort_comparisons.csv) · [Path exclusions](../results/followup/leave_path_out.csv)

## 4. Observation history

| History | Nominal position (m) | Mixed position (m) | Pooled position (m) | Pooled velocity (m/s) |
|---|---:|---:|---:|---:|
| 1 s | 23.13 | 267.53 | 189.88 | 329.38 |
| 3 s | 12.44 | 69.39 | 49.85 | 27.58 |
| 5 s | 18.21 | 58.35 | 43.22 | 23.31 |
| 10 s | 15.73 | 44.83 | 33.60 | 13.05 |

All values are RMSE for Astra Direct. Each short window is a suffix of the five-second input. The ten-second input adds five seconds of earlier constant-velocity motion. In mixed noise the last second contains only three to six returns, the first three of which are outliers. The filters start at the first valid return. Neural weights stay frozen, with ten bins per window. This study and the ablation compare 17 methods, excluding the original Hybrid.

[Matched paths](../results/followup/history_matched.csv) · [Error distributions](../results/followup/window_diagnostics.csv)

## 5. Forecasting from the five-second cutoff

Astra Forecast directly returns coordinates for t = 6, 8 and 10 s in one Medium reply. Astra Direct + CV uses the first state estimate and computes position plus velocity times elapsed time. The 18 CPU references include constant-velocity projections of all 16 estimators plus native CA-EKF and CT-EKF propagation. The reference trajectories continue their acceleration laws, which can exceed the observation-period bound after t = 5 s.

| Position RMSE (m) | +1 s | +3 s | +5 s |
|---|---:|---:|---:|
| Direct forecast, 32 windows | 52.66 | 89.94 | 143.07 |
| Projected first state, 32 windows | 63.36 | 110.22 | 166.14 |
| Direct forecast, path 11 removed | 51.58 | 90.33 | 145.34 |
| Projected first state, path 11 removed | 49.70 | 85.56 | 133.63 |

The direct forecast was closer on 20, 17 and 19 of 32 inputs. Varying the projected starting state across all five runs left the pooled direct forecast ahead. Removing both profiles of path 11 reversed that ordering at all horizons. Resampling paths with their two profiles together gave a middle 95% range of −92.77 to +28.33 m for the five-second difference (direct minus projected). This check measures sensitivity to path composition. Each direct prediction was collected once.

[Paired comparisons](../results/followup/forecast_comparisons.csv) · [Five starting states](../results/followup/forecast_sensitivity.csv) · [All 48 path exclusions](../results/followup/forecast_leave_path_out.csv)

## Reproduce and inspect

Run `python replay.py --test --recompute-pc` at the repository root. The [runner](../replay.py) stages validated replies in a temporary directory, supplies the shared source modules and writes the interactive report, manifest and per-window errors under `out/followup/results/`. The [independent check](validate_panels.py) reconstructs 4,096 history and forecast rows, including all horizon assignments and constant-velocity projections. The [figure generator](../docs/plot_case.py) reads the replay output with `python docs/plot_case.py`.

The original particle filter and the sensor shared a seed. Assigning a separate PF seed changed its pooled position RMSE from 112.49 m to 114.48 m. All 15 Astra position ranks were unchanged. One nominal velocity rank changed. The main tables preserve the original scores for comparability. [PF sensitivity](../results/followup/pf_ranks.csv)
