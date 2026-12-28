# Demanding Strongmen: Replication Archive

Analysis code and results for:

> Molnar, D. R. (2026). *Demanding Strongmen: Values, Insecurity, and the Global Dynamics of Authoritarianism*. Shoreline Publishing Group.

---

## Overview

This repository contains the data pipeline, measurement, and analysis code supporting all empirical chapters of *Demanding Strongmen*. The book examines cross-national variation in mass preferences for authoritarian governance (AGP) and their relationship to autocratization episodes using survey data from the World Values Survey and European Values Study programs combined with V-Dem's Episodes of Regime Transformation (ERT) dataset.

## Repository Structure

```
demanding-strongmen-book/
├── code/                        # All analysis scripts (numbered by execution order)
│   ├── 00_convert_spss.py       # Convert raw SPSS files to Parquet
│   ├── 01_inspect_data.py       # Data inspection and quality checks
│   ├── 02_build_analytic_file.py  # Merge WVS + EVS + ERT; build analytic dataset
│   ├── 03_agp_alignment_prep.py # Optional: write Mplus input for the alignment CFA
│   ├── 04_agp_scores.py         # Construct country-wave AGP scores
│   ├── 04b_score_check.py       # Chapter 3: what the score is; Chapter 6 under other scorings
│   ├── 05_ch4_cross_national.py # Chapter 4: Cross-national AGP distribution
│   ├── 05b_ch4_table41.py       # Chapter 4: Table 4.1
│   ├── 06_ch5_mechanisms.py     # Chapter 5: pooled exploratory models (not reported in the book)
│   ├── 06b_ch5_table51.py       # Chapter 5: Table 5.1 and its sensitivity checks
│   ├── 06c_ch5_figures.py       # Chapter 5: Figures 5.1, 5.2, 5.4
│   ├── 07_ch6_hazard_models.py  # Chapter 6: AGP → autocratization hazard models
│   ├── 07b_ch6_table61.py       # Chapter 6: Table 6.1, clustered standard errors
│   ├── 08_ch7_forecasting.py    # Chapter 7: Ten-year onset forecasts and hold-out test
│   ├── 09_ch8_ebb.py            # Chapter 8: Change in demand between survey waves
│   └── 10_ch9_robustness.py     # Chapter 9: Robustness and rival explanations
├── data/
│   ├── raw/                     # Put the downloaded source data here (never committed)
│   │   ├── wvs_trend/           # WVS Integrated Trend File v4.1 (1981–2022)
│   │   ├── evs_trend/           # EVS Trend File v3.0.0 (1981–2021)
│   │   ├── wvs_wave7/           # WVS Wave 7 standalone file
│   │   ├── evs_wvs_joint/       # EVS/WVS Joint file v5.0
│   │   ├── vdem_cy/             # V-Dem country-year dataset v14
│   │   ├── vdem_ert/            # V-Dem ERT dataset v16
│   │   └── codebooks/           # Variable codebooks (CSV)
│   └── processed/               # Derived datasets, written by the scripts (never committed)
├── docs/                        # Supplementary documentation
│   ├── data_sources.md          # Where to download the data, and citations
│   └── mplus_alignment/         # Where script 03 writes its Mplus files
├── results/
│   ├── tables/                  # Publication-ready tables
│   └── figures/                 # Publication-ready figures
├── requirements.txt             # Python package dependencies
├── CITATION.cff                 # Machine-readable citation metadata
└── LICENSE                      # CC BY 4.0
```

## Get the Data

The survey and democracy data are free, but they come from the archives that publish them and are not copied here. **[docs/data_sources.md](docs/data_sources.md)** says which file to choose, where to save it, and how to cite it.

| Data | Version | Download |
|---|---|---|
| World Values Survey trend file, 1981–2022 | 4.1 | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/WVSEVStrend.jsp) |
| European Values Study trend file, 1981–2017 (ZA7503) | 3.0.0 | [GESIS](https://search.gesis.org/research_data/ZA7503) |
| World Values Survey Wave 7 | 6.0 | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp) |
| Joint EVS/WVS, 2017–2022 (Figure 4.2 only) | 5.0 | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/WVSEVSjoint2017.jsp) |
| V-Dem Country-Year: Full+Others | 14 | [V-Dem dataset archive](https://www.v-dem.net/data/dataset-archive/) |
| Episodes of Regime Transformation (ERT) | 16 | [V-Dem on GitHub](https://github.com/vdeminstitute/ERT/blob/v16/inst/ert.csv) |

The author welcomes replication, validation, and expansion of this study.

## Key Variables

**AGP Battery (WVS/EVS harmonized coding):**
- `E114` — Having a strong leader (no parliament/elections): 1=Very good … 4=Very bad
- `E116` — Having the army rule: 1=Very good … 4=Very bad
- `E117` — Having a democratic political system: 1=Very good … 4=Very bad *(reverse-coded for AGP)*

**Outcome Variable:**
- ERT `v2x_regime_amb_*` onset indicators — autocratization episode onset by country-year

## Reproducing the Analysis

### Requirements

```bash
git clone https://github.com/DrDMo/demanding-strongmen-book.git
cd demanding-strongmen-book
pip install -r requirements.txt
```

### Execution Order

Run scripts in numerical order. Scripts 00–02 turn the downloaded files into the analytic dataset, script 04 builds the country scores, and scripts 05–10 produce the chapter results in `results/`. Script 03 is optional: it writes input for Mplus (commercial software), and no result in the book depends on it.

```bash
python code/00_convert_spss.py
python code/01_inspect_data.py
python code/02_build_analytic_file.py
python code/04_agp_scores.py
python code/04b_score_check.py
python code/05_ch4_cross_national.py
python code/05b_ch4_table41.py
python code/06_ch5_mechanisms.py
python code/06b_ch5_table51.py
python code/06c_ch5_figures.py
python code/07_ch6_hazard_models.py
python code/07b_ch6_table61.py
python code/08_ch7_forecasting.py
python code/09_ch8_ebb.py
python code/10_ch9_robustness.py
```

Corrections to earlier printings are listed in `docs/CORRECTIONS.md`.

### Robustness table

The full table behind Chapter 9 is `results/tables/ch9_robustness_all.csv` (every specification, with AGP coefficient, standard error, p-value, and odds ratio), summarized by category in `results/tables/ch9_robustness_summary.csv`. Both are written by `code/10_ch9_robustness.py`.

## License

Code: [CC BY 4.0](LICENSE) — Darin R. Molnar

Data: Subject to the respective data archive terms of use. See `docs/data_sources.md`.

## Citation

```
@book{molnar_2026,
  author    = {Molnar, Darin R.},
  title     = {Demanding Strongmen: Values, Insecurity, and the Global Dynamics of Authoritarianism},
  year      = {2026},
  publisher = {Shoreline Publishing Group}
}
```
