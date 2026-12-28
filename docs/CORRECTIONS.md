# Corrections, 27 December 2026

These replace the September results for Chapters 5, 7 and 9, withdraw Chapter 8's
scenario results, and correct how Chapters 3 and 6 describe the score and its errors. The scripts named
here produce every number in the revised chapters.

## Table 5.1 (`06b_ch5_table51.py`)

The 2026 printing did not use the measures the book described, and it was run
without the survey weights Chapter 3 says were applied.

| | 2026 printing | Now |
|---|---|---|
| Emancipative values | postmaterialism index (Y002) | Welzel's index (RESEMAVAL) |
| Economic insecurity | reversed income (Q288) | dissatisfaction with household finances (Q50) |
| Institutional trust | seven institutions, including churches, army and police | government, parties, parliament (Q71-Q73) |
| Weights | none | WVS design weight |
| Controls | sex, age, education | plus income and urban residence |

Chapter 3 had also mislabelled questions: Q46 is happiness and Q47 is health,
not household income. No Wave 7 item matches the income-security and
income-adequacy items the text described, so Q50 is used alone.

| predictor (Model 1, N = 80,307, 64 countries) | printed | now | SE |
|---|---|---|---|
| emancipative values | -0.030 | -0.083 | 0.013 |
| education | -0.083 | -0.074 | 0.007 |
| age | -0.068 | -0.072 | 0.013 |
| male | -0.026 | -0.045 | 0.010 |
| institutional trust | +0.035 | +0.027 | 0.007 |
| economic insecurity | -0.006 | +0.004 (p = .34) | 0.004 |

**The insecurity result depends on the measure.** Going without a cash income
(Q54, +0.041), worry about losing a job (Q142, +0.027), and an index of going
without food, medicine or cash (+0.061) are all positive with p < .001. They
were run after the main result was known and are exploratory. All are in
`ch5_wave7_sensitivity.csv`.

`06b` also reproduces the 2026 printing's Model 1, as a check on the diagnosis.
Figures 5.1, 5.2 and 5.4 come from `06c_ch5_figures.py`.

## Chapter 7 (`08_ch7_forecasting.py`)

- Forecasts now use the lagged one-predictor hazard model (n = 220).
- The Elevated Insecurity and Institutional Erosion scenarios are withdrawn: no
  code produced them, and the hazard model has no insecurity term. Table 7.2 now
  shows demand half a standard deviation higher and lower.
- A hold-out test on Wave 7 is new: AUC 0.71 for AGP alone, 0.67 for democracy
  and income. The model predicted fewer onsets than occurred (13% vs. 24%).

## Chapter 9 (`10_ch9_robustness.py`)

- The chapter claimed controls for income, growth, polarization and trust that
  had not been run. They now have been, and the AGP coefficient survives them.
- The count is 45 distinct models (44 positive, 42 significant), not 31 tests
  that included repeats.
- **The "Western Europe" subsample was wrong.** It was selected by country codes
  200-395, which include Ethiopia, India, Iraq, Haiti and Iran. Correctly
  defined, it has 60 country-waves and 3 onsets, too few to test anything
  (-1.32, SE 1.33).
- Alternative AGP measures are standardized within wave. Their larger printed
  coefficients were an effect of scale.
- One placebo fails and is reported as failing: AGP also predicts
  democratization onset (0.39, p = .04; lagged 0.53, p = .03). The earlier code
  matched that outcome on the wrong country identifier.
- Withdrawn because nothing supports them: tests of inequality, unemployment,
  religion and Huntington's blocs, the populist vote-share correlation, and the
  instrumental-variable estimates.

## Chapter 3: what the score is (`04b_score_check.py`)

The book described an alignment-based factor score. The factor model returned no
usable loadings in any wave, so `04_agp_scores.py` used its fallback: the three
items, standardized over the wave's respondents and averaged with equal weights,
then standardized across the wave's countries. Two consequences are now stated in
the book:

- The score is relative. Average demand is zero in every wave, so a falling score
  means falling *relative to the other countries surveyed*.
- Wave 5 is unweighted, because 92 of its respondents have a survey weight of zero.

Chapter 6's result does not depend on either. The coefficient on the same-wave
score is 0.656 as published, 0.660 with Wave 5 weighted, 0.633 with one-factor
loadings, and 0.665 with the plain 1-4 item mean (`ch3_score_check_hazard.csv`).

## Table 6.1 (`07b_ch6_table61.py`)

The note said standard errors were clustered by country; the printed ones were not.
The coefficients are unchanged. AGP stays significant in all four models. The year
trend does not (M3: 0.068, SE 0.037, p = .065; M4: 0.070, SE 0.038, p = .064).

## Table 4.1 (`05b_ch4_table41.py`)

The printed table is right. The archive's copy averaged each item over everyone
who answered that item; it now uses respondents who answered all three, as the
book does, and matches the table in every cell. `ch5_wave7_mechanisms.csv`, an
early model the book does not report, is removed.

## Chapter 8 (`09_ch8_ebb.py`)

- **Withdrawn:** the ebb probabilities (0.58, 0.14, 0.07) and the Recovery
  Scenario. No code produced them, and they rested on the withdrawn Chapter 7
  scenarios.
- The chapter's incidence definition of an ebb cannot be applied with a score whose
  mean is zero in every wave. **H6 is now reported as not tested.**
- Table 8.1 now shows change between surveys on both scales, over 232 comparisons
  of the same country. On the relative score 40 percent fell and 30 percent rose; on
  the original answers 41 percent rose and 23 percent fell.
- `ch8_ebb_countries.csv`, `ch8_ebb_correlates.csv` and `ch8_ebb_trajectories.png`
  came from the earlier definition and are removed. They remain in the git history.

---

# Corrections, 3 September 2026

Two bugs in this pipeline produced results that reached the first printing of
*Demanding Strongmen*. Both were silent: nothing errored, nothing looked
obviously wrong, and the affected models fit and reported coefficients as
normal. This file records what happened, what changed, and which published
numbers were affected.

## 1. WVS-only variables were dropped when the files were merged

`02_build_analytic_file.py` concatenated the WVS and EVS frames on the
*intersection* of their columns:

```python
common_cols = list(set(wvs_df.columns) & set(evs_unique.columns))
```

Any variable present in only one source was discarded. `X047_WVS`, the WVS
income scale, is one of those. It never reached
`data/processed/ivs_individual.parquet`.

## 2. The standardiser returned 0 instead of NaN

`06_ch5_mechanisms.py` standardised predictors within country-wave with:

```python
lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
```

When a group had no variance — including when it had no data at all — this
returned a literal `0` rather than `NaN`. Because `0` is not missing,
`dropna()` could not remove those rows and the model fit on a constant.

## What the two bugs did together

With `X047_WVS` gone, the income lookup fell through to `X046`, which has data
in wave 2 only:

| variable | w1 | w2 | w3 | w4 | w5 | w6 | w7 |
|---|---|---|---|---|---|---|---|
| `X046` | 0 | 14,809 | 0 | 0 | 0 | 0 | **0** |
| `X047_WVS` | 5,696 | 22,481 | 67,467 | 53,321 | 76,788 | 86,311 | **94,259** |

So `insecurity` was a constant zero for every Wave 7 respondent. The same
happened to `edu`, which was built from `X025` — also empty in Wave 7, where
the usable item is `X025R` (96,149 respondents).

Chapter 5's economic-insecurity and education results were therefore estimated
on regressors that carried no information. The backlash interaction (H4) is a
product involving insecurity, so it was undefined as well.

A third, separate problem: `insecurity` is defined as `-1 * income`, so the two
are the same variable and cannot both appear as predictors in one model.

## Fixes applied

- `02_build_analytic_file.py` now keeps a named list of analysis variables even
  when they are not common to both sources, and reports their coverage.
- `06_ch5_mechanisms.py` standardiser returns `NaN`, not `0`.
- Education falls back `X025R` → `X025`; income candidates now include `X045`.
- `assert_usable()` raises if any model input is missing, empty, or constant.
  This would have caught both bugs on the first run.

## Corrected results

| file | what changed |
|---|---|
| `ch5_wave7_final.csv` | regenerated on `X047_WVS` and `X025R`; 79,479 respondents, 64 countries |
| `ch6_table61.csv` | new — the four-model ladder the book prints as Table 6.1, which no script previously produced |
| `ch8_transitions.csv` | new — wave-pair transition rates |

Chapter 5, Wave 7, OLS with country fixed effects and SEs clustered by country
(R² = 0.284):

| predictor | β | SE | p |
|---|---|---|---|
| education | −0.083 | 0.007 | <.001 |
| age | −0.068 | 0.012 | <.001 |
| institutional trust | +0.035 | 0.007 | <.001 |
| emancipative values | −0.030 | 0.009 | <.001 |
| male | −0.026 | 0.009 | .003 |
| economic insecurity | −0.006 | 0.006 | .34 |
| insecurity × emancipative | +0.002 | 0.002 | .35 |

## What this changes in the book

- **H2** — the insecurity arm has no individual-level support. It was
  previously reported as supported.
- **H3** — emancipative values remain significant and protective, but are *not*
  the dominant predictor. Education and age both carry larger coefficients.
- **H4** — still not supported, which is what the book already concluded.
- The trust result is unaffected: protective on the democracy item, positively
  associated with strong-leader and army-rule preferences.

## 3. Chapter 6 used the same-wave AGP score under a "lagged" label

`onset` is 1 when an ERT episode starts inside a wave's year window, and
`agp_score` is measured in that same window. The chapter's equation in 6.3,
Table 6.1's row label and H5 itself all require AGP to *precede* the onset it
predicts, so the reported model had a simultaneity problem its own framing
rules out.

`ch6_table61.csv` now reports the lagged specification (`agp_lag1`, the previous
wave's score). The finding holds:

| model | AGP (per SD) | SE | OR | AUC |
|---|---|---|---|---|
| M1 AGP only | +0.638 ** | 0.199 | 1.89 | 0.672 |
| M2 + polyarchy | +0.714 ** | 0.223 | 2.04 | 0.676 |
| M3 + year trend | +0.782 *** | 0.228 | 2.19 | 0.703 |
| M4 + region FE | +0.662 * | 0.260 | 1.94 | 0.739 |

n = 215 country-waves, 38 onsets, 81 countries, base rate 17.7 percent.
Requiring a prior-wave observation is what reduces the panel from 325.

The same-wave model is retained in the file as `M0_contemporaneous_check`:
n = 325, 48 events, β = 0.656, OR = 1.928 — closely comparable, which is why
the substantive claim is unaffected by the change.

`agp_score` and `agp_lag1` are both standardized, so every odds ratio here is
per standard deviation.

Chapter 4's country estimates in `ch4_wave7_country_agp.csv` were already
correct; it was the printed Table 4.1 that disagreed with them.
