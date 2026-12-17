# State Estimation Bench

**Can a language model track a moving point one radar scan at a time?** At every simulated 0.1 s tick, the runner waits for GPT-6.3-Astra and 16 CPU estimators, scores their current positions and velocities, then releases the next measurement. Five seconds is the length of a track.

[45-second narrated demo](docs/media/Lockstep.mp4) · [English subtitles](docs/media/Lockstep.srt) · [Interactive replay](docs/lockstep.html) · [Scores](results/lockstep/summary.csv) · [Method](PROTOCOL.md) · [한국어](README.ko.md)

## 32 tracks, 1,600 updates

**Scoring the last scan would have changed the winner.** Astra ranked first on the final scan of each track pooled together (36.99 m position RMSE). Across all 50 updates, the LSTM led at **46.81 m** and Astra ranked **5th of 17** at **50.70 m**.

**Velocity tells a different story.** With every method starting at zero velocity, Astra had the lowest overall velocity RMSE (70.16 m/s). Excluding the first second moved it to 6th (37.32 m/s), behind Robust-LS at 30.55 m/s. The first two noisy returns give the regression and neural estimators very little time to infer velocity. See the [interval scores](results/lockstep/summary.csv).

![Position error by time in nominal and mixed conditions](docs/media/lockstep.svg)

Each path is run once with nominal noise and once with mixed errors. The same underlying motion, starting point and random draws are used for each pair. Lower values are better.

| Estimator | Nominal (m) | Mixed (m) | All (m) | P95 (m) | Velocity RMSE (m/s) |
|---|---:|---:|---:|---:|---:|
| LSTM | 29.50 | 59.26 | 46.81 | 92.63 | 212.05 |
| Gated CT | 26.41 | 61.34 | 47.23 | 103.06 | 80.60 |
| Robust-LS | 29.37 | 60.39 | 47.49 | 95.63 | 211.93 |
| Transformer | 30.08 | 60.82 | 47.98 | 94.11 | 212.54 |
| **Astra** | 32.37 | 63.98 | 50.70 | 102.60 | 70.16 |
| CV-EKF | 26.78 | 68.45 | 51.97 | 107.93 | 77.08 |
| Equal blend | 26.46 | 76.30 | 57.11 | 123.48 | 79.75 |
| Polar-KF | 26.83 | 77.89 | 58.26 | 131.50 | 80.47 |
| PF | 26.35 | 78.36 | 58.46 | 114.98 | 78.93 |
| UKF | 26.14 | 79.53 | 59.20 | 130.02 | 81.98 |
| CT-EKF | 26.41 | 79.79 | 59.43 | 129.95 | 82.15 |
| IMM-UKF | 26.38 | 83.33 | 61.80 | 146.69 | 84.62 |
| CA-EKF | 26.75 | 83.68 | 62.12 | 144.22 | 83.15 |
| IMM-EKF | 26.45 | 84.01 | 62.28 | 144.08 | 84.83 |
| MA | 42.65 | 97.80 | 75.45 | 173.51 | 266.42 |
| AlphaBeta | 31.16 | 106.48 | 78.45 | 168.42 | 97.19 |
| Raw | 55.99 | 130.55 | 100.45 | 215.84 | 1104.22 |

## What happens during a missed return?

Astra had the lowest pooled position RMSE during both the three-scan burst and the five-scan gap. It ranked fifth over the full mixed tracks.

On mixed tracks, scans 40–42 inject a burst of outliers. Scans 46–50 have no measurement. The timestamp still advances by 0.1 s per completed update. The model gets a null return and estimates where the point is **now**. The table breaks down position RMSE over all 16 paths.

| Interval | Scored ticks | Astra (m) | CV-EKF (m) | Best method | Best (m) |
|---|---:|---:|---:|---|---:|
| First second | 320 | 63.73 | 49.79 | CV-EKF | 49.79 |
| After first second | 1280 | 46.88 | 52.51 | LSTM | 40.48 |
| Mixed burst | 48 | 47.88 | 94.56 | Astra | 47.88 |
| Mixed final gap | 80 | 46.57 | 115.82 | Astra | 46.57 |
| Final scan | 32 | 36.99 | 88.00 | Astra | 36.99 |

The burst and final gap rows use mixed tracks only. The other rows combine both profiles. These are descriptive results from one run per track with one seed index. Consecutive errors are correlated. Response time includes CLI and network overhead under parallel load. The median accepted call took **27.9 s** and the 95th percentile was **58.8 s**. The simulation clock pauses during that wait. The results establish no real-time capability.

## Replay offline

Download [lockstep.html](docs/lockstep.html) with **Download raw file** and open the saved file in a browser. Choose the same trajectory under both profiles. Scrub to 4.0 s to see the outlier burst, or step through the missed returns starting at 4.6 s.

To validate the recorded model inputs and recompute every CPU output, use Python 3.12 from the repository root.

```sh
python -m pip install -r requirements.txt
python lockstep_report.py
python -m unittest discover -s tests
```

The default run uses the [recorded responses](results/lockstep/astra.jsonl) and writes CSVs under `out/lockstep/`. The [timeline](results/lockstep/timeline.csv) contains the input and reference state. Join it to the [estimates](results/lockstep/states.csv) on `case` and `step`. See [per-track scores](results/lockstep/tracks.csv) and the [separate 18-profile CPU sweep](results/lockstep/cpu_noise.csv).

## Earlier experiments

The [endpoint and forecasting studies](ENDPOINTS.md) used independent windows, different prompts and other reasoning settings. Their scores, videos and rankings belong to those studies. They are excluded from the lockstep tables above.

## License

The [MIT License](LICENSE) covers the original source code and documentation written for this project. It excludes demo videos, raw experimental data and model outputs. Third-party libraries, models and other third-party materials remain subject to their respective licenses.
