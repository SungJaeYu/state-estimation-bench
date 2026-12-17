# State Estimation Bench

**Can a language model estimate motion from a sequence of noisy radar returns?** This benchmark gives GPT-6.3-Astra and 16 CPU baselines the same synthetic range and bearing measurements. It scores the last observed state and, in a separate experiment, three future positions.

[Watch the 56-second demo](docs/media/Astra-Radar-Retest.mp4) · [Download the interactive report](docs/interactive.html) · [Protocol](PROTOCOL.md) · [한국어](README.ko.md)

![Path 11 with mixed errors. At five seconds ahead, the direct forecast leads on all 16 paths, but the constant-velocity projection leads when path 11 is omitted.](docs/media/path-11.svg)

On path 11, the target swerves and returns to its original heading. With mixed measurement errors, projecting Astra’s first state estimate missed the five-second target by **584.73 m**. Asking Astra for the future position directly missed by **140.70 m**. Squaring those distances gives this one case considerable weight.

## What changed the ranking?

**The choice of path.** We tested 16 paths under two noise profiles. Astra’s direct forecast had the lowest pooled position RMSE of 20 methods at all three horizons. With nominal noise alone, a UKF followed by constant-velocity projection led at all three. Leaving out path 11 and both of its profiles also changed the pooled winner at every horizon. The primary scores below include all 32 inputs.

| Position RMSE in meters · selected methods | +1 s | +3 s | +5 s |
|---|---:|---:|---:|
| Astra forecast | **52.66** | **89.94** | **143.07** |
| Transformer + constant velocity | 61.14 | 104.18 | 160.27 |
| Astra state + constant velocity | 63.36 | 110.22 | 166.14 |

Each direct forecast came from one Medium reply containing all three positions. The projection uses the first Medium state estimate. The [paired comparisons](results/followup/forecast_comparisons.csv) and [leave-one-path-out results](results/followup/forecast_leave_path_out.csv) show how much the ranking depends on these paths.

**The choice of reply.** For current-state estimation, we replayed the same inputs five times. We held the other 17 outputs fixed for each input and changed only Astra Direct’s answer.

| Combined position score | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---:|---:|---:|---:|---:|
| Astra Direct RMSE (m) | 43.22 | 46.82 | 55.42 | 44.43 | 48.97 |
| Rank out of 18 | 1 | 2 | 5 | 2 | 3 |

The small Transformer scored 43.73 m. Only the first run beat it. [See all five runs](results/followup/repeat_rounds.csv) or [compare the four reasoning settings](docs/media/Astra-High-Xhigh.png).

## Try it offline

**No installation** — [Download the single HTML file](docs/interactive.html) using GitHub’s **Download raw file** button. Open it locally, select **Forecast**, then **+5 s**. The path view opens on path 11 under mixed errors. Switch to **Nominal** to inspect the same motion with different measurements.

**Reproduce the tables** — From a checkout, use Python 3.12 and the pinned NumPy version. After installation the replay runs offline using archived replies. It requires no model account, API key, hardware or new inference.

```bash
git clone https://github.com/SungJaeYu/state-estimation-bench.git
cd state-estimation-bench
python -m pip install -r requirements.txt
python replay.py
```

Run `python replay.py --test --recompute-pc` to recompute the 5,056 follow-up CPU records, check the particle filter seed and run the Python tests. Instructions for rebuilding the larger CPU grid are in the [protocol](PROTOCOL.md#rebuilding-the-cpu-grid).

| Study | What it measures | Results | Local dashboard |
|---|---|---|---|
| [Original benchmark](PROTOCOL.md#original-benchmark) | 32 windows with turns, gaps, spikes and bearing wrap | [18 methods](results/summary.csv) | `out/index.html` |
| [Trajectory and noise grid](PROTOCOL.md#trajectory-and-noise-grid) | 9,216 CPU windows, 128 matched Astra windows | [Matched scores](results/noise/summary.csv) | `out/noise/index.html` |
| [Five follow-up tests](followup/README.md) | Repeats, error removal, effort, history and forecasting | [432 new replies](results/followup/astra.jsonl) · [Scores](results/followup/summary.csv) | `out/followup/results/Astra-Radar-Results.html` |

## Scope

These are 2D simulations. A single endpoint score does not measure continuous tracking, hardware performance or real-time feasibility. The nominal sensor standard deviations are 10 m and 0.01 rad. The mixed profile adds stronger noise, range drift, outliers and missed returns. The full CPU grid and the smaller matched samples answer different questions.

The project grew out of [Radar Tracking Bench](https://github.com/SungJaeYu/radar-tracking-bench). This PC experiment reuses the simulation and separates estimator accuracy from timing on a microcontroller.

[Demo captions](docs/media/Astra-Radar-Retest.srt) · [16 trajectory shapes](results/noise/paths.png) · [History length](docs/media/Astra-Radar-History.png) · [Forecast chart](docs/media/Astra-Radar-Forecast.png)

## License

The [MIT License](LICENSE) covers the original source code and documentation written for this project. It excludes demo videos, raw experimental data and model outputs. Third-party libraries, models and other third-party materials remain subject to their respective licenses.
