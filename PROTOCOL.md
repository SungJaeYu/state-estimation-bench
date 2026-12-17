# Experiment protocol

[Overview](README.md) · [Follow-up design and results](followup/README.md) · [한국어](PROTOCOL.ko.md)

## Inputs and scoring

Each independent observation window contains timestamps in seconds, range in meters and bearing in radians clockwise from north. The conventional five-second window has 51 rows, including both endpoints. Missing measurements retain their timestamp and have two null values. The target time stays at 5 s even when the final returns are absent. In the history experiment, the start time varies.

The output state is east and north position in meters and east and north velocity in m/s. The coordinate convention is `x = range × sin(bearing)` and `y = range × cos(bearing)`. The range and angle are rounded to three and seven decimals. Astra receives the observation rows, the nominal standard deviations (10 m and 0.01 rad) and a task instruction. The simulation retains the reference path, motion label, noise profile and future states for scoring. Doppler and target IDs are absent.

For each endpoint, compute the Euclidean norm of the east and north errors. For an aggregate, square each norm, average across equally weighted windows and take the square root. Velocity uses the same calculation. P95 uses linear interpolation. Position win counts include ties. Combined RMSE pools the inputs before taking the square root. A single bad case can change it substantially.

The original [motion and radar simulator](targets.py) comes from [Radar Tracking Bench at c34ff9e](https://github.com/SungJaeYu/radar-tracking-bench/blob/c34ff9eceefd001c0e8d5ccc7db41a6971f40182/pc_sim/simulation/targets.py), blob `a9163cf7cb7cee6f59c357c8a3ed0f7251182aa8`. The benchmark uses one simulated target. [Case generation](scenarios.py) starts with detection probability one and no clutter, then applies controlled perturbations.

## Methods

| Family | Implementation |
|---|---|
| Simple baselines | Raw holds the last return. MA averages five detections. Both use finite differences for velocity. AlphaBeta uses gains 0.30 and 0.05. |
| Kalman filters | Polar-KF filters range and angle separately. CV-EKF, CA-EKF and CT-EKF model constant velocity, constant acceleration and coordinated turns. The UKF uses coordinated turns. |
| Mixtures | IMM-EKF and IMM-UKF mix CV, CA and CT states and covariances over time. Equal blend averages the three independent EKF endpoints. |
| PF | A Rao–Blackwellized particle filter uses 192 turn-rate particles and conditional Cartesian Kalman filters. |
| Gated CT | An exploratory CT-EKF added after inspecting initial errors. It rejects an observation when the normalized innovation squared exceeds −2 ln(0.001), about 13.82. |
| Robust-LS and neural corrections | Robust-LS fits a line with reduced weight for large residuals. A small LSTM and single-head Transformer each learn a correction to that fit using ten time bins. |
| Astra Direct | A fresh session returns four numbers for the final position and velocity. |
| Astra Hybrid | A separate session returns nonnegative CV, CA and CT weights. The CPU normalizes the weights when their sum is within 0.001 of one and combines the three EKF endpoints. |

The [filter bank](filters.py) processes measurements chronologically. Window-level estimators see the entire available history. The models share measurements but use different preprocessing.

The [training code](learned.py) generated 153,600 synthetic windows in 1,600 batches of 96, with randomized motion, noise and dropouts. Both networks use hidden width 20, Huber loss and Adam. The LSTM has 2,282 parameters and the Transformer 3,442. They share training examples and use the frozen [weights](models.npz) in every evaluation. Training and testing use separate generators with overlapping motion and error types. This design leaves generalization to real data open.

## Original benchmark

The [32 cases](results/cases.csv) use two starting directions per condition. Each selected window ends at the simulation time indicated below and uses a local clock from 0 to 5 s. Some stress cases reuse the same underlying trajectories and noise draws.

| Case | Motion or perturbation |
|---|---|
| C01–06 | Straight motion at 100, 200 and 300 m/s, ending at 15 s |
| C07–12 | Constant turns at 1, 2 and 4 degrees/s, ending at 24 s |
| C13–14 | Turn reversal at 30 s, scored at 33 s |
| C15–18 | Acceleration of 2 m/s² at 25 s and braking at −5 m/s² at 53 s |
| C19–20 | Turn-rate ramp from 0 to 4 degrees/s, ending at 19 s |
| C21–22 | Last ten returns removed from C11–12 |
| C23–26 | Add 180 m and 0.045 rad at 4.9 s or at all five times from 4.5 through 4.9 s |
| C27–28 | Interior timestamps jitter by up to 44 ms |
| C29–30 | Acceleration and changes in turn direction |
| C31–32 | Bearing crosses ±π south of the sensor |

[Direct and Hybrid](results/astra.jsonl) have 32 replies each. A separate [pilot](results/checks.jsonl) re-ran C03, C11, C21 and C25 at Low, Medium and High. The pilot stays outside the main ranking. Three early writes failed when storage filled up (both C28 roles and the Medium C03 check). The same requests were repeated. Only saved replies contribute to scores, time and token totals.

## Trajectory and noise grid

Both families use 16 patterns × 18 profiles × 16 seeds, or 4,608 CPU windows each. The [matched sample](results/noise/windows.csv) uses seed index zero. It includes the two Astra roles for each of 128 windows. The full CPU grid contains no imputed Astra scores.

- **Shapes.** [16 fixed trajectories](noise_cases.py) range from straight motion to a figure eight. Each seed varies the sensor draw. Each path has nominal and mixed observations and four rotating profiles. Each extra profile covers four paths. The stress shapes compress movement into five seconds and can reach roughly 750 m/s². They test numerical behavior.
- **Bounded acceleration.** [16 patterns](bounded_cases.py) vary initial position, speed, orientation and acceleration scale across seeds, giving 256 distinct paths. Initial ranges span 1.8–10 km and speeds 80–240 m/s. A 32-point Gauss–Legendre rule integrates the two acceleration components. Magnitude stays below 12 m/s² over the observed five seconds. Each of the 16 selected paths has nominal and mixed observations.

The bounded family was added after seeing acceleration extremes in the shape set. Distance distributions and coverage also differ. Compare methods within a panel. The [paired changes](results/noise/changes.csv) use only the same paths under profile 0. In CSV files, `m`, `p` and `s` are zero-based path, profile and seed indices.

| Profile | Change to the nominal measurement model |
|---|---|
| 0 | Independent Gaussian noise, SD 10 m and 0.01 rad |
| 1–3 | Both standard deviations ×0.3, ×2.5 or ×5 |
| 4–5 | Range or bearing standard deviation ×5 |
| 6 | AR(1) correlation 0.9, preserving marginal variance |
| 7 | Student t with three degrees of freedom, scaled to nominal variance |
| 8–9 | Range drift of 16 m/s or a 0.035 rad bearing offset |
| 10 | Quantization at 40 m and 0.025 rad |
| 11–12 | Outlier of 180 m and 0.045 rad at 4.9 s, or five from 4.5 to 4.9 s |
| 13–14 | 35% random misses after two samples, or no readings from 4.1 to 5.0 s |
| 15 | Opposite signed perturbations of 110 m and 0.035 rad every 0.5 s |
| 16 | Range and bearing errors correlated at 0.85 |
| 17 | 1.6× noise, 7 m/s drift, three outliers at 4.0–4.2 s (145 m and an opposite 0.05 rad), 15% random misses outside the first two and burst samples, then five missing returns |

Signed biases are reported by magnitude. The [gate diagnostic](results/noise/gate.csv) replays the six independent Gaussian conditions with nominal and known true noise levels. This exploratory comparison gives the filter additional knowledge and stays outside the ranking.

## Model execution and reproducibility

The archived experiment used GPT-6.3-Astra through Codex CLI. The [request code](astra.py) uses isolated working directories, disables shell, web search, apps, memories and subagents, and checks the returned JSON. CLI instructions can still be present. The archive contains numeric replies, input and prompt hashes, event categories, elapsed time and token counts. Replay checks the hashes against the regenerated observations and instructions. The CLI label records the requested model. Service internals are outside the measurement.

Elapsed time includes startup, network traffic, queueing and generation. Some calls ran concurrently. The default replay never submits requests. Scripts with an explicit `--live` option require a compatible signed-in CLI, send synthetic observations to the model service and may consume usage. Keep any fresh runs separate from the archived comparison.

```bash
python replay.py --test --recompute-pc
node tests/dashboard.cjs
node tests/noise_dashboard.cjs
node tests/followup.cjs
```

Node is optional. These checks exercise the report logic and SVG output. For the first panel, `python sensitivity.py` runs ten additional CPU seed sets. `python evaluate.py --no-astra --no-learned` scores numerical methods only. Run these commands from the repository root. The output folder is ignored by Git.

## Rebuilding the CPU grid

The regular replay reads the saved NumPy arrays. These optional commands regenerate all 9,216 CPU windows and score them against the same model replies.

```bash
python noise_grid.py --workers 4
python noise_grid.py --bounded --workers 4
python -c "import shutil; [shutil.copyfile('results/noise/'+f, 'out/'+f) for f in ('shape.jsonl','bounded.jsonl')]"
python noise_score.py --source out --output out/replay
python noise_gate.py --source out
```

Each archive stores `estimates[m,p,s,method,component]`, `truth[m,p,s,component]`, method names and input hashes. State components are east position, north position, east velocity and north velocity. Use `OPENBLAS_NUM_THREADS=1 python learned.py out/models.npz` on a POSIX shell to retrain the optional models. The original NumPy 2.3.5 weights have SHA-256 `89ad9929a731b9f89a33fd5a2236a45cbba52a1387eaeac4d7aef15758433d8a`. Different math libraries can change numerical results.
