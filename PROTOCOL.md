# Lockstep protocol

[Results](README.md) · [Track data](results/lockstep/tracks.csv) · [Korean](PROTOCOL.ko.md)

## Observation and synchronization

The runner uses the existing [bounded motion generator](bounded_cases.py) and [measurement model](noise_cases.py). For each of the 16 paths, use seed index 0 under profiles 0 and 17. Observations are replayed at 10 Hz. Nominal range and bearing noise have standard deviations of 10 m and 0.01 rad. The mixed profile scales both by 1.6, adds signed range drift of 7 m/s, drops samples at random, injects a three-scan burst and blanks the final five scans. This is a stress test with synthetic data. It provides no estimate of how frequently those failures occur.

1. At t = 0, initialize all methods at the measured Cartesian position with zero velocity. This scan is excluded from the score.
2. Release exactly one timestamp per track. A missed detection carries the current timestamp and two nulls. All methods receive the same observation prefix.
3. Run the existing 16 CPU estimators and request one state from GPT-6.3-Astra. Accept only finite east/north position and velocity. The CLI runs in a fresh isolated session with Low reasoning. Its explicit memory consists of its own previous estimate and all scans through the current one. The model receives no path ID, fault schedule, ground truth or CPU answers.
4. Score that timestamp against the current reference state. Advance the track only after a valid reply and CPU estimates are available. No future sample is consumed during retries. Separate tracks can run concurrently. There is no shared model conversation or cross-track synchronization.

A two-update connectivity check on the first nominal track supplied the initial two responses. That check chained the first answer into the second. The full runner verified both prompt hashes and replayed the two steps with the CPU bank before issuing the third request.

The runner uses [this prompt and barrier](lockstep.py). The CPU wrapper replays each prefix from the start, preserving the existing equations and seeds. The two frozen neural networks use missing rows on the left to retain 51 input slots, so early predictions involve less history than in training. The offline verifier compares all 512 CPU endpoints against the archived results within 0.00000051 per component.

## Scoring and checks

At each scored time compute the Euclidean distance between estimated and true position, and similarly for velocity. RMSE is the square root of the mean squared distance over eligible track-tick pairs. P95 is the 95th percentile of distances with linear interpolation. All measurements including misses are scored. The 1,600 updates represent 32 tracks, with 16 underlying motions. No independent-sample confidence claims are made. Each track has a single model realization. The two profiles share their underlying Gaussian draws.

The primary score uses t = 0.1 through 5.0 s inclusive. The first second covers steps 1–10 and the next four cover 11–50. The burst uses mixed steps 40–42, and the final gap uses mixed steps 46–50. The last-scan row keeps only step 50. Separate profiles never share model answers. The [CPU noise sweep](results/lockstep/cpu_noise.csv) repeats the same 50-step scoring on all 18 profiles for all 16 paths at the same seed index. The two shared profiles are cross-checks.

## Resource use and reproduction

The [archive](results/lockstep/astra.jsonl) records the accepted answer, CLI event kinds, wall time, usage and a SHA-256 digest of the JSON-encoded request string per step. The digest covers the previous estimate. Missing, repeated or incompatible records invalidate replay. The live runner logged 45 rejected attempts. Each retry requested the same tick and preserved the last valid state. Failed attempts are excluded from the following accounting. The 1,600 accepted calls report 17,390,931 input tokens, including 12,948,480 cached, and 136,955 output tokens, including 81,768 reasoning tokens. These counters do not measure plan debits. CPU runtime is excluded from the model timings.

```sh
python -m pip install -r requirements.txt
python lockstep_report.py
python lockstep_view.py out/lockstep out/replay.html
python lockstep_report.py --grid
python -m unittest discover -s tests
```

Only an explicit `python lockstep_report.py --live --out runs/new` starts model requests. This can consume substantial usage. It needs a signed-in Codex CLI with model access. To resume, use the same output folder. Cached requests are checked before reuse. For fresh runs use a new folder. The recorded experiment used up to 32 concurrent tracks. Concurrency, service availability and CLI startup affect wall time.

## Archived endpoint protocol

The remaining sections describe earlier studies, including a separate forecast task. Use `python replay.py` for those archived studies.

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
