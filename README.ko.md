# State Estimation Bench

[English](README.md) · [45초 영어 내레이션 데모](docs/media/Lockstep.mp4) · [영어 자막](docs/media/Lockstep.srt) · [시점별 재생](docs/lockstep.html) · [실험 방법](PROTOCOL.ko.md) · [전체 결과](results/lockstep/summary.csv)

## 0.1초마다 현재 위치와 속도 추정

각 궤적에서 첫 관측으로 초기화한 뒤, Astra와 16개 CPU 추정기가 모두 응답해야 다음 관측을 전달한다. 5초는 한 트랙의 길이다. 16개 궤적에 기본 잡음과 복합 오류를 적용해 32개 트랙에서 각각 50회, 총 1,600개 시점을 채점했다.

| 구간 | Astra 위치 RMSE (m) | Astra 순위 / 17 | 최저 오차 방법 | 최저 RMSE (m) |
|---|---:|---:|---|---:|
| 전체 | 50.70 | 5 | LSTM | 46.81 |
| 기본 잡음 | 32.37 | 15 | UKF | 26.14 |
| 복합 오류 | 63.98 | 5 | LSTM | 59.26 |
| 첫 1초 | 63.73 | 13 | CV-EKF | 49.79 |
| 1초 이후 | 46.88 | 5 | LSTM | 40.48 |
| 복합 오류 중 이상치 | 47.88 | 1 | Astra | 47.88 |
| 복합 오류 중 마지막 누락 | 46.57 | 1 | Astra | 46.57 |
| 마지막 시점만 | 36.99 | 1 | Astra | 36.99 |

마지막 시점만 합산하면 Astra가 위치 1위(36.99 m)지만 전체 구간에서는 5위다. 속도 RMSE는 전체 1위(70.16 m/s), 첫 1초를 제외하면 6위(37.32 m/s)였다. 초기 속도를 모두 0으로 두었으므로 초기 구간 포함 여부에 따라 순위가 달라진다.

![시간별 위치 오차](docs/media/lockstep.svg)

Astra는 매 시점에 그때까지의 관측과 자신의 직전 추정값을 받는다. 응답 시간 중앙값은 27.9초이며 대기 중에는 시뮬레이션 시간이 멈춘다. 10 Hz는 시뮬레이션의 관측 주기다. 실시간 동작은 검증하지 않았다.

브라우저 재생은 위 HTML 파일을 **Download raw file**로 받아 열면 된다. Python 3.12에서 `python -m pip install -r requirements.txt` 후 `python lockstep_report.py`로 저장된 응답을 추가 호출 없이 재현한다.

## 이전 독립 관측 구간 실험

아래 결과와 영상은 마지막 시점 추정과 별도 미래 예측을 다룬다. 위 연속 추적 집계와 구분한다.

[English](README.md) · [실험 방법](PROTOCOL.ko.md) · [후속 실험](followup/README.md) · [데모 영상](docs/media/Astra-Radar-Retest.mp4)

## 3차 실험 · 반복성, 오류 원인, 추론 수준, 관측 길이와 예측

2차 실험의 B군 32개 입력에 이어서 432개 응답을 추가 수집했다. [동일 입력 5회 비교](results/followup/repeat_rounds.csv)에서 Astra Direct의 합산 위치 순위는 **1 → 2 → 5 → 2 → 3위**였다. [추론 수준별 비교](results/followup/timing.csv)에서 High와 Xhigh의 위치 RMSE 차이는 0.044 m였고 응답 시간 중앙값은 각각 58.6초와 97.4초였다.

[미래 예측](results/followup/forecast_comparisons.csv)은 별도로 평가했다. 1·3·5초 뒤 직접 예측의 위치 RMSE는 52.66·89.94·143.07 m로 합산 20종 중 1위였다. 기본 잡음만 보면 UKF의 등속 외삽이 세 시점 모두 1위였다. [11번 경로를 제외](results/followup/forecast_leave_path_out.csv)하면 Astra의 첫 상태 추정값을 등속 외삽한 방법이 세 시점 모두 앞섰다. 주 결과는 11번을 포함한다.

Python 3.12에서 `python -m pip install -r requirements.txt` 후 `python replay.py`를 실행하면 저장된 결과로 세 실험을 재현한다. `out/followup/results/Astra-Radar-Results.html`을 열면 후속 실험의 개별 궤적을 볼 수 있다. 별도의 모델 호출은 없다.

**Astra가 5초간의 거리와 방위각 관측만으로 현재 위치와 속도를 얼마나 잘 추정할까?** PC에서 동일한 관측을 사용해 실험한다. Python과 NumPy만으로 저장된 결과를 재현할 수 있다.

[실험 설계와 재현](PROTOCOL.ko.md#2차-시험--궤적과-잡음) · [Astra 포함 비교표](results/noise/summary.csv) · [조건별 변화](results/noise/changes.csv) · [사례별 오차](results/noise/endpoints.csv) · [응답 시간](results/noise/cli.csv)

## 2차 실험 · 궤적 272개와 관측 오류 18종

2026-12-17에 기동과 잡음의 조합을 늘렸다. PC 추정기 16종으로 9,216개 관측열을 처리했다. 그중 128개를 골라 GPT-6.3-Astra에서 직접 추정과 가중치 선택을 각각 한 번씩 실행했다. 아래 비교는 **Astra를 포함해 18종 모두가 같은 입력을 본 경우**에 한한다. 1차 실험과 독립된 표다.

위치와 속도는 각각 RMSE다. 전체 18종 중 8종을 표시했다.

| 추정 방식 | A 위치 (m) | A 속도 (m/s) | B 위치 (m) | B 속도 (m/s) |
|---|---:|---:|---:|---:|
| Astra Direct | 45.67 | 63.28 | 43.22 | 23.31 |
| Astra Hybrid | 82.34 | 90.96 | 91.54 | 31.79 |
| AlphaBeta | 73.58 | 85.38 | 171.33 | 103.44 |
| IMM-UKF | 79.91 | 82.04 | 126.24 | 77.32 |
| CV-EKF | 92.73 | 110.23 | 88.00 | 28.67 |
| LSTM | 92.76 | 111.08 | 48.25 | 19.95 |
| Transformer | 96.90 | 111.63 | 43.73 | 18.64 |
| Gated CT | 842.46 | 198.71 | 53.12 | 23.77 |

- **A · 형태별 96건.** Astra Direct의 위치 RMSE가 45.67 m로 가장 작았다. 개별 사례에서는 96개 중 30개에서 가장 가까웠다. 기준 잡음 16건에서는 13.42 m, 복합 오류 16건에서는 65.23 m였다. 같은 4개 궤적에서 마지막 1초 관측만 없애면 8.18 m에서 98.95 m로 커졌다.
- **B · 가속도 제한 32건.** 기준 잡음에서는 LSTM이 13.12 m로 1위, Astra Direct가 18.21 m로 14위였다. 복합 오류에서는 Astra Direct가 58.35 m로 1위였다. 32건을 합치면 Astra 43.22 m와 Transformer 43.73 m의 차이는 0.51 m였다. [경로를 한 개씩 제외한 16회 재집계](results/noise/leave_one_out.csv) 중 3회는 Transformer가 앞섰다. B에서 속도 RMSE가 가장 낮은 것은 Transformer였다.

![16 trajectories with nominal noise, actual observations and Astra Direct estimates](results/noise/paths.png)

A의 같은 경로를 조건별로 반복했다. 8자·나선·지그재그는 짧은 시간에 급격한 변화를 주려는 수학적 경로다. B는 가속도 크기를 12 m/s² 이하로 제한하고 시작 위치와 속도를 바꿨다. 두 시험은 표본 수, 거리 분포와 오류 구성도 다르다. 각 셀에서 모델 응답은 한 번이므로 수치의 재현성은 별도로 확인해야 한다.

### PC 추정기 16종의 전체 시험

| 표본 | 위치 RMSE 최저 | 속도 RMSE 최저 |
|---|---:|---:|
| [형태별 4,608건](results/noise/grid_summary.csv) | α-β 필터 68.48 m | IMM-UKF 88.19 m/s |
| [가속도 제한 4,608건](results/noise/bounded_grid_summary.csv) | Transformer 72.94 m | Robust-LS 20.45 m/s |

가속도 제한군의 위치 RMSE는 Transformer 72.94 m, LSTM 73.31 m, Robust-LS 73.89 m로 비슷했다. 이상치가 5개 연속 들어간 조건에서는 Gated CT가 24.40 m로 가장 작았다. 반면 거리·각도 표준편차가 모두 명목값의 5배인 조건에서는 Gated CT가 관측 12,800개 중 11,224개를 거부했다. 256건 중 192건은 마지막 1초에 한 번도 보정하지 못했다. [같은 관측을 실제 잡음 표준편차로 재평가](results/noise/gate.csv)하면 이 조건의 위치 RMSE는 1,831.59 m에서 83.23 m로 줄었다. 이 진단은 주 순위에서 제외했다.

### 대화형 결과 보기

```bash
python -m pip install -r requirements.txt
python noise_score.py
```

생성된 `out/noise/index.html`을 브라우저로 열면 궤적과 관측을 재생하고, 추정 방식을 바꿔 최종 오차를 비교할 수 있다. PC 전체 조합 탭에서 추정기별로 16 × 18개 칸을 선택할 수 있다. [A 원응답](results/noise/shape.jsonl), [B 원응답](results/noise/bounded.jsonl), [표본과 가중치](results/noise/windows.csv), [A 전체 조합](results/noise/grid.csv), [B 전체 조합](results/noise/bounded_grid.csv)도 제공한다.

---

## 1차 실험 · 32개 관측열

**거리와 방위각을 5초간 관측하면 현재 위치와 속도를 얼마나 정확하게 알아낼 수 있을까?**

[실험 방법](PROTOCOL.ko.md) · [18종 비교표](results/summary.csv) · [사례별 추정값](results/endpoints.csv) · [Astra 응답](results/astra.jsonl) · [반복 실험](results/checks.csv)

[레이더 벤치](https://github.com/SungJaeYu/radar-tracking-bench)에서 쓰던 합성 기동과 센서를 PC에서 실행했다. 32개 관측열마다 같은 51개 시점을 제공하고 마지막 시점 하나를 채점했다. Astra는 Codex CLI에서 GPT-6.3-Astra를 호출했다. 나머지 계산에는 Python과 NumPy만 필요하다.

### 전체 2위와 기본 기동 13위

Astra Direct의 전체 위치 RMSE는 **17.84 m**였다. 기본 기동 20개에서는 입자 필터가 11.14 m, Astra가 15.10 m였다. 두 방법의 순위가 바뀐 가장 큰 이유는 연속 이상치 두 건이었다.

- C25와 C26에서 마지막 정상 관측 직전에 거리와 방위각이 5회 연속 튀었다. 입자 필터 오차는 128.02 m와 153.68 m, Astra는 26.65 m와 34.81 m였다. 이 두 건이 입자 필터 전체 위치 제곱오차의 88.3%를 차지했다.
- 두 건을 제외한 30개에서 Astra는 16.60 m로 6위, 입자 필터는 13.31 m로 2위였다. 원래 32개를 모두 포함한 점수를 주 결과로 유지했다.
- 같은 동향 선회에서 Astra 오차는 정상 관측 시 5.36 m(C11), 마지막 1초 누락 시 44.91 m(C21)였다. Gated CT는 각각 5.99 m와 20.84 m였다.

### 2026-12-17 예비 실험

위치 세 열은 RMSE(m), 속도는 전체 RMSE(m/s)다. 기본은 10개 기동 × 2방향, 추가는 누락·단일 이상치·연속 이상치·불규칙 시각·복합 기동·방위각 경계 각 2건이다.

| 방식 | 전체 위치 | 기본 위치 | 추가 위치 | 전체 속도 |
|---|---:|---:|---:|---:|
| Gated CT | 12.84 | 12.97 | 12.62 | 12.00 |
| **Astra Direct** | 17.84 | 15.10 | 21.65 | 18.51 |
| LSTM | 19.33 | 12.95 | 26.77 | 16.80 |
| Transformer | 24.17 | 12.79 | 35.85 | 18.93 |
| Robust-LS | 24.94 | 17.92 | 33.52 | 22.80 |
| UKF | 32.25 | 12.40 | 50.17 | 29.04 |
| CT-EKF | 32.38 | 12.97 | 50.15 | 29.38 |
| **Astra Hybrid** | 34.74 | 12.30 | 54.46 | 23.19 |
| Equal blend | 36.96 | 11.49 | 58.51 | 26.20 |
| PF | 37.63 | 11.14 | 59.75 | 19.11 |
| CV-EKF | 37.76 | 17.09 | 57.57 | 25.66 |
| Polar-KF | 46.40 | 12.44 | 74.06 | 35.90 |
| CA-EKF | 49.78 | 12.01 | 79.80 | 41.36 |
| IMM-EKF | 50.88 | 11.59 | 81.73 | 39.87 |
| IMM-UKF | 56.70 | 11.90 | 91.31 | 47.03 |
| AlphaBeta | 68.14 | 23.83 | 106.93 | 67.50 |
| Raw | 73.80 | 57.04 | 95.40 | 1136.05 |
| MA | 93.05 | 50.70 | 137.13 | 191.49 |

Gated CT는 수치 필터 결과를 확인한 뒤 이상치 차단의 효과를 보려고 추가했다. 이 탐색적 방법이 전체 1위를 차지했다. [다른 잡음으로 10회 반복](results/noise.csv)하면 320개에서 LSTM 22.69 m, Gated CT 23.02 m로 순위가 달라진다. 이 추가 시험에서는 Astra를 호출하지 않았다. 32개 창의 순위를 일반 성능으로 해석하기 어렵다.

### 직접 추정과 가중치 선택

Astra Direct는 위치·속도 네 값을 직접 출력했다. Hybrid는 새 세션에서 관측만 보고 등속·등가속·선회 EKF의 [가중치](results/weights.csv)를 한 번 정했다. 전체에서 동일 가중 평균 36.96 m가 Hybrid 34.74 m로 줄었지만 기본 기동에서는 11.49 m에서 12.30 m로 늘었다. 세 필터가 동시에 이상치 영향을 받으면 가중치를 바꿔도 보정에 한계가 있다.

주 실험에서 Direct와 Hybrid 각각 32개 응답을 채점했다. [호출 시간 중앙값](results/cli.csv)은 29.31초와 12.77초였다. 센서 주기와 독립된 오프라인 실험이며 실시간성은 평가하지 않았다. 프로세스 시작, 네트워크, 생성 시간을 포함한 값이다.

### 같은 입력을 다시 주면

[보조 실험](results/checks.csv)에는 C03·C11·C21·C25만 사용했다. 네 사례의 위치 RMSE가 low 29.32 m, medium 26.30 m, high 20.07 m였다. 동일한 medium 반복에서는 15.03 m가 나왔다. 특히 C21은 medium 두 응답이 위치 기준 22.83 m 떨어졌다. 추론 수준 효과와 출력 변동을 분리하려면 더 많은 반복이 필요하다.

### 1차 실험 실행

```bash
python -m pip install -r requirements.txt
python evaluate.py
python checks.py
python -m unittest discover -s tests -v
```

생성된 `out/index.html`을 열어 위치·속도, 표본 그룹, 비교 추정기를 바꿀 수 있다. Node가 있으면 `node tests/dashboard.cjs`로 화면의 계산값을 CSV와 대조할 수 있다. [실험 방법](PROTOCOL.ko.md)에 독립 학습, 잡음 반복, 모델 재호출 명령과 저장 오류 3건의 처리 내역을 기록했다. 기본 실행은 기존 응답을 사용한다.

## 라이선스

이 프로젝트에서 직접 작성한 소스 코드와 문서에는 [MIT 라이선스](LICENSE)를 적용합니다. 데모 영상, 실험 원본 데이터, 모델 출력은 적용 대상에서 제외합니다. 외부 라이브러리와 모델 등 제3자 자료에는 각각의 라이선스가 적용됩니다.
