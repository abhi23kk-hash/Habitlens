# HabitLens Synthetic Method-Validation Run

## Status and scope

This is a reproducible **software-validation exercise using generated data only**. It is not clinical validation, independent external validation, a real-user pilot, or evidence that HabitLens improves health. No user database or participant records were used.

The run uses seed `20261210`; the raw structured results are in [`validation/simulation_results.json`](validation/simulation_results.json), and the runner is [`validation/validate_simulations.py`](validation/validate_simulations.py).

## Results

| Check | Synthetic result | Interpretation |
|---|---:|---|
| Randomization-test type-I rate, 42-day IID null | 17/500 (3.4%; Wilson 95% interval 2.1–5.4%) | Consistent with the nominal 5% rate in this simulation. |
| Randomization-test type-I rate, 42-day AR(1) null | 18/500 (3.6%; 2.3–5.6%) | Also consistent with 5% under this randomized serial-null setup. |
| Carryover-only stress test | 30/500 (6.0%; 4.2–8.4%) flagged, with no same-day effect | The ordinary same-day comparison is not a carryover-adjusted causal estimator. |
| Power for a 0.6-SD effect, 42 days | 253/500 (50.6%; 46.2–55.0%) | Low for this simulated effect and design. |
| Power for a 0.6-SD effect, 56 days | 292/500 (58.4%; 54.0–62.6%) | Still below 80%. |
| Power for a 0.6-SD effect, 70 days | 336/500 (67.2%; 63.0–71.2%) | The app's current maximum experiment duration remains under 80% in this scenario. |
| Benjamini–Hochberg global-null check | 499/5,000 trials rejected (9.98%; 9.18–10.84%), target q=10% | Matches the target within Monte Carlo uncertainty for independent uniform null p-values. |
| Analytical 95% interval coverage | 95.0–95.8% across the six factors, 500 simulated 90-day series | Near nominal under the specified Gaussian model; this does not establish coverage on real diaries. |
| PCMCI single-edge recovery | 30/30 strong, known lagged edges recovered; 2 false selections among 3,330 null tests (6.25% of 32 selected edges) | A limited controlled graph check. Dependence-robust Benjamini–Yekutieli correction at q=10% is applied across the tested edge family; 30 series are not enough to establish a general error guarantee. |
| Block-bootstrap 95% interval coverage | 94.4–97.6% across 125 simulated series for block lengths 3, 5 and 7 | Close to nominal in this generator; uncertainty remains wide and real-series calibration is outstanding. |

Experiment simulations use 400 fixed-count schedule reshuffles per trial. The 0.6-SD alternative assumes independent Gaussian daily noise, no missing observations, no carryover and a constant effect; the separate carryover stress test adds a one-day lagged assignment effect but no same-day effect. Real adherence, missingness, carryover, changing effects and repeated experiment selection can reduce reliability. Do not treat these results as a power guarantee or use them to prescribe an experiment length.

## Reproduce

From the repository root, with the project environment installed:

```powershell
.\.venv\Scripts\python.exe validation\validate_simulations.py --output validation\simulation_results.json
```

The fixed seed and defaults make the report reproducible. Change the seed or trial counts only when the new settings are saved with the generated output.

## Still outstanding

- Validate on an independent, appropriately governed real longitudinal dataset before making real-world accuracy or calibration claims.
- Assess model misspecification, prior sensitivity and shorter-series coverage. The personal analysis uses an analytical empirical-Bayes approximation, not MCMC sampling or chain-convergence diagnostics.
- Test PCMCI across varied graph structures, confounding, missingness and series lengths; the single strong-edge scenario above is only a smoke test.
- Finalize a study protocol, outcomes, sample-size rationale, consent notice and stop criteria through the applicable review process.
- Run a real pilot only after approvals, participant recruitment, and secure hosting and data-handling arrangements are in place.
- Perform device/browser and offline-flow checks on the actual devices selected for a study.

Do not fill pilot templates with these synthetic results or describe them as participant outcomes.

## Additional local-analysis stress grid

The initial `validation/validate_local_analysis.cjs` run used 30 generated trials per scenario, 99 bootstrap resamples, and 199 experiment permutations. It included null IID/AR(1), small/medium/large positive and medium negative effects, correlated habits, a correlated context-null, shared trends, 10%/30% missing days, 10% partially missing records, and 50-/200-day samples. Its reported results below are retained as a pre-time-adjustment baseline; they are not results for the current model.

All rows below have 30 trials; interval coverage is nominal 95%. Target rejection in null scenarios is a false-positive rate; target rejection in effect scenarios is detection. “Any null discovery” is the proportion of trials with at least one rejected null habit among six pre-specified tests, not the BH FDR itself.

| Personal-analysis scenario | Interval coverage | Target rejected/detected | Any null discovery |
|---|---:|---:|---:|
| Null IID | 26/30 (86.7%) | 1/30 (3.3%) | 3/30 (10.0%) |
| Null AR(1) errors | 28/30 (93.3%) | 0/30 (0.0%) | 2/30 (6.7%) |
| Small positive | 26/30 (86.7%) | 14/30 (46.7%) | 3/30 (10.0%) |
| Medium positive | 26/30 (86.7%) | 30/30 (100%) | 6/30 (20.0%) |
| Large positive | 25/30 (83.3%) | 30/30 (100%) | 10/30 (33.3%) |
| Medium negative | 24/30 (80.0%) | 30/30 (100%) | 4/30 (13.3%) |
| Correlated activity and screen | 29/30 (96.7%) | 19/30 (63.3%) | 3/30 (10.0%) |
| Null with correlated illness context | 28/30 (93.3%) | 0/30 (0.0%) | 3/30 (10.0%) |
| Null with shared trend | 19/30 (63.3%) | 2/30 (6.7%) | 3/30 (10.0%) |
| 10% missing calendar days | 23/30 (76.7%) | 29/30 (96.7%) | 4/30 (13.3%) |
| 30% missing calendar days | 19/30 (63.3%) | 29/30 (96.7%) | 8/30 (26.7%) |
| 10% missing activity and mood | 24/30 (80.0%) | 30/30 (100%) | 4/30 (13.3%) |
| 50-day series | 26/30 (86.7%) | 24/30 (80.0%) | 3/30 (10.0%) |
| 200-day series | 29/30 (96.7%) | 30/30 (100%) | 7/30 (23.3%) |

| Experiment scenario | Interval coverage | False-positive/detection rate |
|---|---:|---:|
| 42-day null IID, complete | 27/30 (90.0%) | 2/30 false positives (6.7%) |
| 42-day effect 0.5 IID, complete | 28/30 (93.3%) | 29/30 detected (96.7%) |
| 42-day null with time trend | 30/30 (100%) | 0/30 false positives (0%) |
| 42-day null AR(1) | 28/30 (93.3%) | 2/30 false positives (6.7%) |
| 42-day carryover-only stress | 27/30 (90.0%) | 2/30 false positives (6.7%) |
| 42-day effect 0.5, 20% missing outcomes | 29/30 (96.7%) | 24/30 detected (80.0%) |
| 42-day effect with 50% ON adherence (ITT 0.25) | 27/30 (90.0%) | 12/30 detected (40.0%) |

The separate 18-test global null had at least one rejection in 3/30 trials (10.0%; Wilson 95% interval 3.5–25.6%); the medium-effect scenario detected the target in 30/30, with at least one null rejection in 9/30. These low trial counts have broad uncertainty (for example 30/30 has Wilson 95% interval 88.7–100%). BH controls false discovery rate under its assumptions, not familywise error in every scenario.

These experiment rows are a pre-time-adjustment baseline. Their 199 permutations and 201-point inverted-Fisher interval grid test a constant additive effect under fixed-count randomization; missing-outcome inference conditions on observed assignment counts. The current estimator now adjusts its statistic for linear calendar time, but not carryover, nonlinear trends, time-varying effects, or nonadherence. Updated time-adjusted simulations are reported separately below. The 50%-adherence baseline estimates an attenuated intention-to-treat effect of 0.25, not a per-protocol effect.

The apparent disagreement with the 500-trial block-bootstrap coverage row above reflects different generators, methods, and trial counts in the two validation programs. Neither run establishes real-world coverage. The most recent stress grid shows important failures; nominal coverage must not be claimed as fixed.

## Post-trend-adjustment local-analysis stress run

The reproducible output is [`validation/local_analysis_trend_results.json`](validation/local_analysis_trend_results.json). It uses seed `20261211`, 100 trials per personal-analysis scenario, 199 bootstrap resamples, 100 trials and 199 resamples for the 18-test global family, and 200 experiment trials with 399 randomization draws and a 201-point interval grid. Personal interval coverage is conditional on valid intervals. Wilson 95% intervals are included in the JSON output for all rates.

| Personal scenario | Coverage | FPR / detection after six-test BH | Any null-habit rejection |
|---|---:|---:|---:|
| Null IID | 91/100 (91%) | FPR 3/100 (3%) | 8/100 (8%) |
| Medium positive | 92/100 (92%) | Detection 100/100 (100%) | 22/100 (22%) |
| Medium negative | 89/100 (89%) | Detection 100/100 (100%) | 17/100 (17%) |
| Null with shared trend | 95/100 (95%) | FPR 2/100 (2%) | 8/100 (8%) |
| Medium positive with shared trend | 86/100 (86%) | Detection 99/100 (99%) | 24/100 (24%) |
| Null trend with 20% calendar gaps | 73/100 (73%) | FPR 3/100 (3%) | 14/100 (14%) |
| Medium positive with 10% calendar gaps | 89/100 (89%) | Detection 100/100 (100%) | 18/100 (18%) |
| Medium positive with 30% calendar gaps | 71/100 (71%) | Detection 100/100 (100%) | 29/100 (29%) |

| Global 18-test scenario | Target coverage | Any rejection / target detection | Any null-hypothesis rejection |
|---|---:|---:|---:|
| Global null | 93/100 (93%) | Any rejection 10/100 (10%); target FPR 2/100 (2%) | 10/100 (10%) |
| Medium activity effect | 90/100 (90%) | Target detection 100/100 (100%) | 18/100 (18%) |

| Experiment scenario | Interval coverage | False-positive / detection rate |
|---|---:|---:|
| 42-day null, IID, complete | 184/200 (92%) | FPR 13/200 (6.5%) |
| 42-day effect with linear trend | 184/200 (92%) | Detection 179/200 (89.5%) |
| 42-day null with time trend | 189/200 (94.5%) | FPR 11/200 (5.5%) |
| 42-day carryover-only stress | 182/200 (91%) | FPR 14/200 (7%) |
| 42-day effect, 20% missing outcomes | 186/198 valid intervals (93.9%) | Detection 171/200 (85.5%); intervals available for 198/200 |

The personal model is the standardized Ridge estimator with a linear calendar-time covariate and adjacent-date lagged rows. The reported bootstrap interval is a five-day moving-block bootstrap-t interval with Bartlett HAC studentization through lag four. The local six-test BH family is distinct from the 18-test production-wide correction. In the 18-test null, any rejection is 10/100 (Wilson 95% interval 5.5–17.4%); under the alternative, any null-hypothesis rejection is 18/100. These are exploratory rates, not a guarantee of familywise control.

The shared-trend null result is near nominal in this run, but the positive shared-trend interval coverage is still 86%. More importantly, coverage falls to 73% for the null trend with 20% calendar gaps and 71% for the positive effect with 30% gaps. Thus the time adjustment reduced the earlier shared-trend failure in this generator, but **the five-day interval is not calibrated across missing-calendar-day scenarios and remains under-covered**. Do not describe the interval method as fixed. The 100-trial rates still have meaningful Monte Carlo uncertainty; consult the Wilson intervals in the raw results. This selected run did not rerun every earlier grid cell (including small/large effects, correlated habits, missing factor/outcome values, or 50%-adherence experiments); those remain only in the explicitly labeled pre-adjustment baseline.

To reproduce the selected run in PowerShell:

```powershell
$env:HABITLENS_SIM_TRIALS = "100"
$env:HABITLENS_SIM_RESAMPLES = "199"
$env:HABITLENS_GLOBAL_RESAMPLES = "199"
$env:HABITLENS_EXPERIMENT_TRIALS = "200"
$env:HABITLENS_EXPERIMENT_RESAMPLES = "399"
$env:HABITLENS_SCENARIOS = "null iid|medium positive effect|medium negative effect|null with shared time trend|medium effect with shared time trend|null trend with 20% calendar gaps|10% missing calendar days|30% missing calendar days|global 18-test null|global 18-test medium activity effect|42-day null, iid, complete|42-day effect with linear trend|42-day null with time trend|42-day carryover-only stress|42-day 20% missing outcomes"
node validation\validate_local_analysis.cjs
```

## Paired block-length sensitivity

The raw, reproducible comparison is [`validation/block_length_sensitivity.json`](validation/block_length_sensitivity.json). It used seed `20261211`, the same generated trials for each block length, 200 trials per scenario, and 199 bootstrap resamples. Only the moving-block length changed; intervals were unavailable in one five-day-block positive trial.

| Block length | Null, 20% calendar gaps: coverage / FPR | Positive effect, 30% gaps: coverage / detection | Any null-habit rejection, respectively |
|---|---:|---:|---:|
| 3 days | 173/200 (86.5%; Wilson 81.1–90.6%) / 6/200 (3.0%) | 167/200 (83.5%; 77.7–88.0%) / 199/200 (99.5%) | 32/200 (16.0%) / 39/200 (19.5%) |
| 5 days (current default) | 162/200 (81.0%; 75.0–85.8%) / 7/200 (3.5%) | 125/199 (62.8%; 55.9–69.2%) / 199/200 (99.5%) | 25/200 (12.5%) / 45/199 (22.6%) |

Three-day blocks improved coverage in these selected paired scenarios, particularly at 30% gaps, but still missed nominal 95% substantially. We have **not** changed the production default based on two selected generators: shorter blocks may miss longer dependence, and this comparison does not establish calibration across the other effects, autocorrelation, sample sizes, or missingness mechanisms. The five-day method remains explicitly uncalibrated for gappy series; both block lengths produced under-coverage. The application warning reports the current five-day results, not predictions for an individual.
