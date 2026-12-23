# Physical AI Experiment Analysis

An end-to-end analysis of a robot-policy evaluation experiment:
simulated trial generation, exploratory analysis, and statistical
comparison of three policy variants (baseline imitation learning,
zero-shot VLA, and VLA with recovery behaviour) using confidence
intervals, an A/B-style two-proportion test, and a task/condition-
adjusted logistic regression with bootstrap intervals.

> **Data disclaimer:** every trial in this project is **simulated**.
> No real robot, simulator run, laboratory, employer, or client data
> is used. Policy, task, and condition effects are assumptions written
> into the generator (`src/generate_data.py`), so the numbers below
> demonstrate the analysis workflow — they are **not** measurements of
> any real robot or model and must not be cited as such.

## Why this project

I follow Physical AI research and publish learning notes about robot
learning. This project shows how I would analyse a policy evaluation
if the trial logs were mine to share: a balanced experimental design,
effect sizes with uncertainty instead of bare success rates,
failure-mode breakdowns, and the latency/intervention cost of a
higher success rate — all on transparent synthetic data.

## Experimental design (simulated)

Full factorial design, so policy comparisons are not confounded by
task or condition mix:

- **Policies:** `baseline_imitation`, `vla_zero_shot`, `vla_recovery`
- **Tasks:** pick-and-place, stack blocks, open drawer, pour water
- **Conditions:** nominal, object shift, clutter, lighting change
- **Trials:** 50 per cell x 48 cells = **2,400 trials** (800 per policy)

Success is drawn from a hand-written logistic function of task
difficulty, policy, condition, and two interactions (recovery helps
under object shift/clutter; zero-shot VLA is extra sensitive to
lighting). Failures get one of six failure modes; completion time,
control latency, human interventions, path length, and object
displacement are simulated alongside. See `DATA_DICTIONARY` in
`src/generate_data.py`.

**Primary comparison, fixed before analysis:** `vla_recovery` vs
`baseline_imitation` success rate, pooled over the balanced design.
`vla_zero_shot` vs baseline is secondary.

## Pipeline

```
src/generate_data.py   ->  data/trials.csv        (2,400 simulated trials)
src/eda.py             ->  outputs/*.png, outputs/eda_summary.md
src/analyze.py         ->  outputs/metrics.json, adjusted_odds_ratios.png
notebooks/01_eda.ipynb ->  executed EDA notebook (same helpers as src/)
tests/                 ->  pytest suite for generation, EDA, statistics
```

## Exploratory findings (simulated data, seed 42)

Full tables: [`outputs/eda_summary.md`](outputs/eda_summary.md)

Overall success rate **59.4%**. By policy (Wilson 95% CI):

| Policy | Trials | Success rate | Wilson 95% CI |
| --- | ---: | ---: | --- |
| Baseline imitation | 800 | 51.2% | [47.8%, 54.7%] |
| VLA zero-shot | 800 | 54.0% | [50.5%, 57.4%] |
| VLA + recovery | 800 | 73.0% | [69.8%, 76.0%] |

- Conditions hurt as designed: nominal **68.7%** vs object shift
  **53.2%**, clutter 58.8%, lighting change 57.0% (all policies pooled).
- Tasks differ in difficulty: pick-and-place **72.7%** vs pour water
  **48.8%**.
- Grasp misses are the largest failure mode for every policy
  (26–31% of failures); the recovery variant fails less often overall
  but its remaining failures have a similar mix.

![Success rate by policy](outputs/success_by_policy.png)

![Policy x condition heatmap](outputs/success_policy_condition_heatmap.png)

## Statistical comparison

From [`outputs/metrics.json`](outputs/metrics.json):

**Primary: VLA + recovery vs baseline imitation**

- Success 73.0% vs 51.2%; **difference +21.8 points**,
  95% CI [+17.1, +26.4] points
- Two-proportion z = 8.97, p = 3.0e-19; odds ratio 2.57;
  relative lift +42%
- Adjusted for task and condition (logistic regression, bootstrap
  95% CI): odds ratio **2.69 [2.18, 3.35]** — close to the unadjusted
  estimate, as expected under a balanced design

**Secondary: VLA zero-shot vs baseline imitation**

- Success 54.0% vs 51.2%; difference **+2.8 points**,
  95% CI [−2.1, +7.6] points, p = 0.27
- Adjusted odds ratio 1.12 [0.95, 1.39]
- Reading this honestly: the interval includes both "no effect" and
  "worth having", so this sample cannot settle the zero-shot question.
  It is not evidence of no effect.

Chi-square test of policy x success: chi2 = 93.1, df = 2,
p = 6.2e-21.

![Adjusted odds ratios](outputs/adjusted_odds_ratios.png)

## The cost side

Higher success is not free in this simulation:

| Policy | Median latency | Median completion (success) | Interventions/trial |
| --- | ---: | ---: | ---: |
| Baseline imitation | 84 ms | 23.7 s | 0.80 |
| VLA zero-shot | 139 ms | 22.6 s | 0.73 |
| VLA + recovery | 154 ms | 26.6 s | 0.45 |

The recovery variant trades +70 ms median latency and ~3 s longer
successful trials for far fewer human interventions (0.45 vs 0.80 per
trial). A real deployment decision would weigh those against the
success gain; reporting only the headline rate would hide the trade.

## Limitations

- **Simulated data.** Effect sizes, base rates, failure mixes, and
  latencies are assumptions, not measurements. Nothing here estimates
  how any real policy performs.
- **Independent trials assumed.** Real evaluations have correlated
  failures (same scene, same object, operator drift); the intervals
  here would be too narrow for such data. Cluster-robust or
  mixed-effects methods would be needed.
- **No multiplicity control** beyond fixing one primary comparison in
  advance; secondary and subgroup numbers are exploratory.
- **Binary success only.** Partial progress, safety events, and
  near-misses are not modelled; the failure-mode labels are invented.
- **No power analysis for a real study.** 800 trials/policy detects
  ~5-point differences; real robot time is expensive, so a real design
  would need to justify its sample size against trial cost.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.generate_data   # writes data/trials.csv
python -m src.eda             # writes charts + outputs/eda_summary.md
python -m src.analyze         # writes outputs/metrics.json + chart
python -m pytest -q           # 9 tests
```

Requires Python 3.10+. CI (GitHub Actions) runs the tests and the full
pipeline on Python 3.10 and 3.12.

## Project structure

```
.
├── .github/workflows/ci.yml
├── data/trials.csv             # generated simulated trials (seed 42)
├── notebooks/01_eda.ipynb      # executed EDA notebook
├── outputs/                    # charts, eda_summary.md, metrics.json
├── src/
│   ├── generate_data.py        # simulated trial generator + data dictionary
│   ├── eda.py                  # success rates, Wilson CIs, failure modes, charts
│   └── analyze.py              # two-proportion tests, adjusted logistic regression
├── tests/test_pipeline.py
├── requirements.txt
├── requirements-dev.txt
└── LICENSE                     # MIT
```
