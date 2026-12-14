# Forecasting Red Tide Risk Near Sarasota, Florida

**One-week-ahead harmful algal bloom (HAB) forecasting for Biointerphase · Break Through Tech AI Studio, Fall 2026**

We built a machine learning pipeline that predicts next week's *Karenia brevis* (red tide) severity on the Gulf coast from Anna Maria Island to Boca Grande. It combines eight public water, weather, and satellite sources into one weekly table and gives two outputs: a severity class and an early-warning alert.

---

## Table of Contents

- [Team Members](#team-members)
- [Project Highlights](#project-highlights)
- [Setup and Installation](#setup-and-installation)
- [Project Overview](#project-overview)
- [Data Exploration](#data-exploration)
- [Model Development](#model-development)
- [Code Highlights](#code-highlights)
- [Results and Key Findings](#results-and-key-findings)
- [Discussion and Reflection](#discussion-and-reflection)
- [Next Steps](#next-steps)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Team Members

| Name | GitHub | Contributions |
|---|---|---|
| Anish KC | [@mhosigiri](https://github.com/mhosigiri) | Data audit and cleaning pipeline (notebooks 01–03), regional and site-week model tables, feature engineering and final feature sets, TabFM model and TabFM + LightGBM ensemble (notebooks 08–09), README and team coordination |
| Laura Williams | [@laura-williams-1](https://github.com/laura-williams-1) | Model plan and recommendations, site-level Random Forest model and baseline comparison |
| Jerica Yuan | [@jericayuan](https://github.com/jericayuan) | Exploratory data analysis, missing-data review, model evaluation, environment requirements |
| Shreya Rajaram | [@ShreyaRajaram](https://github.com/ShreyaRajaram) | Project status tracking and milestone documentation ([PROJECT.md](docs/PROJECT.md)) |
| Mohammed Chowdhury | [@mohammedASC21](https://github.com/mohammedASC21) | EDA notebook and findings, feature engineering notebook, LightGBM development, CatBoost/XGBoost comparison, early-warning threshold backtests |

**Challenge Advisor:** Alyssa Long (Biointerphase) · **AI Studio Coach:** Eric Bayless

---

## Project Highlights

- **Merged 8 data sources into one forecasting table:** 595 regional weeks (2015 to May 2026, 486 with a next-week label) and a 21,718-row site-week table covering 136 sampling sites.
- **Selected CatBoost with a 0.35 alert threshold** as the early-warning model. In the 2020–2024 backtest it caught **6 of 13 bloom onsets** (persistence caught 0, tuned LightGBM caught 2) with **zero severe misses**.
- **No severe bloom was missed in the unseen 2025 test.** CatBoost flagged all 6 severe weeks, with 4 false alarms out of 45 low weeks.
- **Found that bloom history beats environmental data for one-week forecasts.** A 12-feature core of bloom history and season outperformed every temperature, chlorophyll, wind, nutrient, and rainfall add-on in 2024 validation (macro-F1 0.717 vs. 0.604–0.673).
- **Benchmarked six approaches under one time-aware evaluation:** persistence, Random Forest, LightGBM, CatBoost, Google's TabFM foundation model, and a TabFM + LightGBM blend.

---

## Setup and Installation

### Repository structure

```text
.
├── data/
│   ├── *.csv, *.nc              # Raw source files (stored with Git LFS)
│   ├── docs/data_dictionary.md  # Definition of every modelling column
│   └── final/                   # Model-ready tables and feature_sets.json
├── docs/
│   ├── figures/                 # Figures used in this README
│   └── *.md                     # EDA findings, model summaries, project status
├── notebooks/
│   ├── 01–05_*.ipynb            # Data audit, cleaning, model tables, EDA, features
│   ├── 06–09_*.ipynb            # LightGBM, boosting comparison, TabFM, ensemble
│   ├── random_forest.ipynb      # Site-level Random Forest
│   └── hab_tabfm.py             # Shared loading, backtest and metric code for 08–09
├── scripts/
│   └── make_readme_figures.py   # Rebuilds docs/figures from data/final
├── requirements.txt             # Data pipeline and EDA (notebooks 01–05)
└── requirements-tabfm.txt       # Modelling (notebooks 06–09)
```

### Step-by-step

1. **Install [Git LFS](https://git-lfs.com/)** (the raw CSV and JSON files are stored with it), then clone the repository:

   ```bash
   git lfs install
   git clone https://github.com/Break-Through-Tech/Biointerphase-1B-forecasting-harmful-algal-bloom-risk.git
   cd Biointerphase-1B-forecasting-harmful-algal-bloom-risk
   git lfs pull
   ```

2. **Create a Python 3.11 environment** and install the dependencies:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -r requirements-tabfm.txt xgboost seaborn
   ```

3. **Skip straight to modelling (recommended).** The model-ready tables are already in [`data/final/`](data/final/README.md), so you can open any modelling notebook directly:

   | Notebook | Table | Notes |
   |---|---|---|
   | [`random_forest.ipynb`](notebooks/random_forest.ipynb) | site-week | Random Forest vs. persistence, 2024 validation |
   | [`06_LightGBM_Boosting_Model.ipynb`](notebooks/06_LightGBM_Boosting_Model.ipynb) | regional | LightGBM tuning |
   | [`07_Boosting_Model_Comparison_Regional_HAB.ipynb`](notebooks/07_Boosting_Model_Comparison_Regional_HAB.ipynb) | regional | LightGBM, CatBoost, XGBoost, thresholds, 2025 test |
   | [`08_TabFM_Regional_HAB.ipynb`](notebooks/08_TabFM_Regional_HAB.ipynb) | regional | Run before 09; downloads the public TabFM checkpoint on first run |
   | [`09_TabFM_LightGBM_Ensemble.ipynb`](notebooks/09_TabFM_LightGBM_Ensemble.ipynb) | regional | Reads the TabFM forecasts saved by 08 |

4. **(Optional) Rebuild the tables from raw data.** Run notebooks `02` → `03` → `05` in order. Locally they read `data/` and write to `data/processed/` (ignored by git). In Google Colab, copy the raw files and `data/water_atlas_stations.csv` to `/content/drive/MyDrive/biointerphase_data/` first. Copy the new outputs to `data/final/` when done. Notebook `01` is the data audit and `04` is EDA on the September version of the table.

5. **(Optional) Rebuild the README figures:**

   ```bash
   python scripts/make_readme_figures.py
   ```

Notebooks 08 and 09 write their saved models and forecasts to `models/` (ignored by git) and finish by reloading those files to check they reproduce the backtest.

---

## Project Overview

### Objective and scope

Biointerphase asked for an early warning of *K. brevis* blooms near Sarasota. We framed it as a three-class, one-week-ahead forecast: given everything known in week *t*, predict the highest bloom class observed on the focus coast in week *t+1*.

| Class | Severity | Cells per liter | Why this cutoff |
|---|---|---|---|
| 0 | Low | below 5,000 | Background conditions |
| 1 | Elevated | 5,000–99,999 | Florida closes shellfish harvesting at 5,000 cells/L |
| 2 | Severe | 100,000 or more | Respiratory irritation, fish kills, visible on satellite |

**In scope:** a regional weekly forecast, a site-level comparison model, and a reproducible pipeline. **Out of scope:** forecasts beyond one week, and causal claims about environmental drivers.

The goals we agreed with our advisor were to (1) catch elevated and severe weeks, especially the start of a new bloom, (2) explain what drives the forecast, and (3) deliver a workflow others can rerun.

### Why it matters to the business

Red tide is costly for Southwest Florida. The 2017–2019 bloom caused an estimated **$184M** in regional tourism losses (UF/IFAS Economic Impact Analysis Program, 2021), and charter-fishing sales fell 61% at its 2018 peak (Alvarez et al., *J. Environ. Management*, 2024). Respiratory ER costs reach $0.5–4M per bloom in Sarasota County alone (Hoagland et al., *Environmental Health Perspectives*, 2009).

Water sampling tells managers what is happening now, not what is coming. A week of notice lets Biointerphase and its partners:

- **Prioritize field sampling** in weeks the model flags as rising risk.
- **Help shellfish managers** prepare closures before the 5,000 cells/L threshold is confirmed.
- **Give public health and tourism** businesses time to post advisories and adjust staffing.

Because a missed bloom costs far more than an extra sampling trip, we judged models first on missed severe blooms and caught onsets, and only second on overall accuracy.

---

## Data Exploration

### Datasets

All sources cover the Sarasota study box (latitude 26.5–28° N, longitude 83.5–81.8° W).

| Source | Provider | Raw size | What we used it for |
|---|---|---|---|
| HABSOS *K. brevis* cell counts | NOAA NCEI | 219,154 samples | The label and bloom history features |
| Satellite chlorophyll-a (DINEOF gap-filled, 2 km) | NOAA CoastWatch | 42 MB NetCDF, 2018–2026 | Chlorophyll level and seasonal anomaly |
| Water quality / nutrients | Sarasota Water Atlas | 514,087 rows, 159 stations | Nutrient and chlorophyll anomalies |
| Daily weather (Bradenton COOP) | NOAA NCEI | 4,018 days | Air temperature and rolling rainfall |
| KSRQ airport weather | NOAA | 41,286 hourly rows | Excluded (starts July 2022) |
| Offshore gridded wind (u-component) | ERDDAP gridded wind | 549,781 rows | East–west wind |
| Mote Marine bottom temperature | Mote Marine Laboratory | 31,730 rows | Excluded (29% training coverage) |
| Cyanotoxins | Water Quality Portal (EPA/USGS) | 98,884 rows | Context only; never part of the label |
| CHIRPS precipitation | UCSB CHC | 1.78M grid rows | Excluded (dates wrong after June 2016) |

The pipeline produces two tables in [`data/final/`](data/final/README.md):

| Table | Rows × columns | One row per | Labelled rows |
|---|---|---|---|
| `model_table_weekly_fe_reduced.parquet` | 595 × 104 | week (regional) | 486 |
| `site_week_table_fe.parquet` | 21,718 × 46 | sampling site and week | 16,037 |

Every column is defined in the [data dictionary](data/docs/data_dictionary.md).

### Preprocessing, cleaning, and assumptions

| Issue | Example | What we did |
|---|---|---|
| Impossible values | Water temperature of 1,503 °C, pH of 758 | Set to missing |
| Unit errors | Ammonia about 1,000× too high | Flagged and kept the plausible value |
| Below detection limit | "U" qualifier in nutrient results | Half the detection limit, plus a flag column |
| Off-target samples | Other states, depths down to 1,000 m | Kept Florida surface samples (≤ 2 m) inside the box |
| Conflicting duplicates | Same sample, different counts | Kept the highest count |

Key assumptions:

- **No sample is not "no bloom."** A week with no HABSOS sample the following week gets no label instead of a zero. Filling those weeks with zeros would invent hundreds of calm weeks.
- **No leakage.** Features use only week *t* or earlier; the label is week *t+1*. Splits follow the forecast year with no shuffling: train 2015–2023, validate 2024, test 2025, holdout 2026.
- **Nutrients** are sampled about monthly at bay and freshwater stations. We averaged station anomalies (vs. 2006–2021) within each group, carried them forward at most 5 weeks, and recorded their age in `nutr_age_weeks`.
- **The chlorophyll anomaly** baseline uses 2018–2021 only, so test years do not leak into it.
- **Redundant or sparse sources** were dropped. Mote water temperature tracks 4-week air temperature at r = 0.97 but exists in only 29% of training weeks, so air temperature stands in for it.

### Insights from EDA

**1. Sampling gaps, not calm water, explain the missing years.** HABSOS sampling nearly stopped in 2021–2023, leaving 104 of those 156 weeks without a label. This is why we treat unsampled weeks as unknown. It also means the training data under-represents those years.

![Labelled weeks per year by class, with unlabeled weeks hatched](docs/figures/fig1_labels_by_year.png)

**2. The classes are imbalanced.** Across all labelled weeks, 59% are low, 13% elevated, and 28% severe. A model that always predicts "low" would score 87% accuracy on 2025, so we report macro-F1, balanced accuracy, and onset recall instead of accuracy alone.

**3. Bloom state is very persistent.** In training, a low week was followed by a low week 86% of the time and a severe week by a severe week 89% of the time. A "same as last week" persistence baseline is therefore hard to beat on accuracy. The useful problem is the off-diagonal: the 11% of low weeks that turn elevated and the 3% that jump straight to severe.

![Transition matrix from this week's class to next week's class](docs/figures/fig3_persistence.png)

**4. Severe blooms are seasonal.** Severe weeks make up 50–71% of labelled weeks from October through January but only 5–23% from April through September. We encode season as sine and cosine of the week of year so December and January sit next to each other.

![Share of each class by calendar month](docs/figures/fig2_seasonality.png)

**5. Environmental signals exist but overlap with season.** In the September EDA ([full write-up](docs/EDA_Findings_and_Recommendations.md)), Mote water temperature (Spearman ρ = −0.54), air temperature (ρ ≈ −0.30) and coastal chlorophyll anomaly (ρ = +0.29) had the clearest relationships with next week's class. Cooler weeks come before blooms, but bloom season is also the cool season, so part of that signal is seasonality.

---

## Model Development

### Features

Notebook 05 engineered 117 columns, then cut them to a 12-feature core (`regional_core` in [`feature_sets.json`](data/final/feature_sets.json)) after redundancy checks and validation tests:

| Group | Features |
|---|---|
| Last observed bloom state | `last_class`, `last_log_cells`, `weeks_since_obs` |
| Recent change and duration | `last_class_prev`, `last_log_cells_chg1`, `class_max_4wk`, `weeks_since_bloom`, `pos_weeks_12wk`, `class_run_weeks` |
| Sampling effort and season | `n_habsos_samples`, `season_sin`, `season_cos` |

Environmental groups (temperature, chlorophyll, wind, nutrients, rainfall) are kept in `regional_candidates` and were tested one group at a time.

### Why these methods

| Method | Why we chose it |
|---|---|
| **Persistence baseline** | EDA showed strong week-to-week persistence, so any model has to beat "same as last week" to be worth using. |
| **Random Forest** | A robust bagged-tree baseline that handles missing values natively (scikit-learn ≥ 1.4). Used on the larger site-week table. |
| **LightGBM** | Gradient-boosted trees are a strong default for small tabular data. They handle missing values and non-linear thresholds, and support class weights for the imbalance. |
| **CatBoost** | Ordered boosting with balanced class weights tends to be stable on small datasets. Its probabilities were the best-ranked for onsets. |
| **XGBoost** | A third boosting library, to check that the result was not specific to one implementation. |
| **TabFM** | Google's pretrained tabular foundation model predicts from training rows given as context, without fitting new weights. We tested it because we have only 486 labelled weeks. |
| **TabFM + LightGBM blend** | Tests whether averaging two different model families improves early warning. |

### Training and evaluation approach

```text
Raw sources (8) ──► clean (02) ──► weekly + site-week tables (03) ──► features (05)
                                                                          │
                                         12 core features, label = class in week t+1
                                                                          │
            ┌───────────────────────────────┬─────────────────────────────┴─────┐
            ▼                               ▼                                   ▼
     Tuned LightGBM                 CatBoost (balanced)                   TabFM / blend
  severity class 0/1/2       risk = P(class 1) + P(class 2)        same outputs, compared
                               alert if risk ≥ 0.35                on the same folds
```

- **Time-aware splits only.** Models were tuned on 2015–2023 and validated on 2024. For more reliable threshold choices we also ran a **historical backtest over 2020–2024** (156 labelled weeks, 13 onsets): each year is forecast by a model trained only on earlier years, with a **4-week gap** before the first forecast week to avoid leakage from overlapping features.
- **Tuning.** LightGBM was tuned on 2024 validation; the final settings were 100 trees, learning rate 0.03, max depth 5, 15 leaves, and balanced class weights. CatBoost used 300 iterations, depth 5, learning rate 0.03, L2 regularization 5, and balanced class weights. We also tried a regularized LightGBM, custom class weights, and an ordinal two-threshold LightGBM. None beat the tuned model.
- **Early-warning threshold.** Instead of taking the most likely class, the alert fires when `P(elevated) + P(severe) ≥ 0.35`. The threshold was chosen from the 2020–2024 backtest trade-off between caught onsets and false alarms.
- **Final test.** With the design locked, models were refit on all 416 labelled weeks through 2024 and scored once on 2025. The 2026 holdout was not used.

**Metrics.** An *onset* is a week that turns elevated or severe after the last observed class was low. A *severe miss* is a severe week predicted as low. A *false alarm* is a low week flagged elevated or severe. We also report macro-F1, balanced accuracy, and onset average precision (how highly real onsets rank in the risk scores).

---

## Code Highlights

| File | What it does |
|---|---|
| [`notebooks/01_data_understanding.ipynb`](notebooks/01_data_understanding.ipynb) | Audits all eight sources for coverage, units, outliers, and duplicates, and compares three satellite chlorophyll products. |
| [`notebooks/02_data_processing.ipynb`](notebooks/02_data_processing.ipynb) | Applies the cleaning decisions from 01 to each source and saves it as Parquet. |
| [`notebooks/03_model_table.ipynb`](notebooks/03_model_table.ipynb) | Joins sources by week into the regional and site-week tables, builds the next-week labels, and assigns the split. |
| [`notebooks/05_feature_engineering.ipynb`](notebooks/05_feature_engineering.ipynb) | Builds bloom history, duration, seasonal, and temperature features, checks redundancy, and writes `feature_sets.json`. |
| [`notebooks/random_forest.ipynb`](notebooks/random_forest.ipynb) | Site-level Random Forest vs. persistence; `evaluate()` reports macro-F1, per-class recall, onset recall, and confusion matrices. |
| [`notebooks/06_LightGBM_Boosting_Model.ipynb`](notebooks/06_LightGBM_Boosting_Model.ipynb) | LightGBM baseline and hyperparameter tuning on 2024 validation. |
| [`notebooks/07_Boosting_Model_Comparison_Regional_HAB.ipynb`](notebooks/07_Boosting_Model_Comparison_Regional_HAB.ipynb) | Compares LightGBM variants, CatBoost, and XGBoost; tests environmental feature groups; runs threshold sweeps and the 2020–2024 backtest; scores 2025; saves the final models. |
| [`notebooks/08_TabFM_Regional_HAB.ipynb`](notebooks/08_TabFM_Regional_HAB.ipynb) | Runs TabFM on the same folds, sets alert cutoffs from earlier years, and saves its probabilities. |
| [`notebooks/09_TabFM_LightGBM_Ensemble.ipynb`](notebooks/09_TabFM_LightGBM_Ensemble.ipynb) | Blends TabFM and LightGBM probabilities 50/50 and evaluates the blend. |
| [`notebooks/hab_tabfm.py`](notebooks/hab_tabfm.py) | Shared code for 08 and 09. Key functions: `forecast_folds()` builds the year-by-year folds with the 4-week gap, `prior_year_cutoffs()` picks each year's alert cutoff using earlier years only, `risk_decision()` turns probabilities into alerts, and `evaluate()` computes every metric in this README. |
| [`scripts/make_readme_figures.py`](scripts/make_readme_figures.py) | Regenerates the five figures in `docs/figures/`. |

Detailed write-ups for each model are in [`docs/`](docs/): [boosting models](docs/Regional_HAB_Boosting_Model_Development_Summary.md), [LightGBM](docs/LightGBM_Model_Development_Summery.md), [Random Forest](docs/random_forest_summary.md), [TabFM](docs/TabFM_Model_Development_Summary.md), and the [TabFM + LightGBM ensemble](docs/TabFM_LightGBM_Ensemble_Development_Summary.md).

---

## Results and Key Findings

### 1. The 12-feature core beat every environmental add-on (2024 validation, LightGBM)

| Feature set | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **Core 12** | **0.865** | **0.737** | **0.717** |
| Core + rain | 0.827 | 0.691 | 0.673 |
| Core + wind | 0.808 | 0.710 | 0.670 |
| Core + nutrients | 0.827 | 0.661 | 0.648 |
| Core + chlorophyll | 0.769 | 0.665 | 0.638 |
| Core + temperature | 0.808 | 0.624 | 0.615 |
| Core + all major environmental | 0.788 | 0.615 | 0.604 |

### 2. Model comparison on 2024 validation

| Model | Onset recall (of 2) | Severe misses | False alarms | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Persistence baseline | 0.00 | 0 | 1 | 0.622 | 0.613 |
| **Tuned LightGBM** | **0.50** | **0** | 3 | **0.717** | **0.737** |
| CatBoost | 0.50 | 0 | 3 | 0.686 | 0.700 |
| Regularized LightGBM | 0.00 | 0 | 3 | 0.658 | 0.670 |
| Two-threshold LightGBM | 0.00 | 0 | 3 | 0.658 | 0.670 |
| XGBoost | 0.00 | 0 | 4 | 0.648 | 0.661 |

At the site level, the Random Forest caught **46 of 90** onsets in 2024 against 0 for site persistence, at the cost of twice the false alarms (133 vs. 64).

### 3. Early warning on the 2020–2024 backtest (156 weeks, 13 onsets)

| Model or alert policy | Onsets caught | Severe misses | False alarms | Macro-F1 | Onset AP |
|---|---:|---:|---:|---:|---:|
| Persistence baseline | 0/13 | 2 | 12 | 0.677 | — |
| Tuned LightGBM | 2/13 | 2 | 23 | 0.586 | 0.141 |
| **CatBoost, alert at 0.35** | **6/13** | **0** | 33 | **0.636** | **0.205** |
| TabFM, most likely class | 0/13 | 4 | 9 | 0.627 | 0.154 |
| TabFM, alert threshold | 6/13 | 0 | 33 | 0.617 | 0.154 |
| TabFM + LightGBM, alert threshold | 7/13 | 0 | 44 | 0.565 | 0.149 |

![Onsets caught vs. false alarms for each model on the 2020–2024 backtest](docs/figures/fig4_backtest_tradeoff.png)

Every model that catches more onsets pays for it in false alarms. CatBoost at 0.35 tripled LightGBM's onset recall (46% vs. 15%) with no severe misses. It also had the best macro-F1 and onset ranking among the alert policies, and 25% fewer false alarms than the blend (33 vs. 44). That is why we selected it as the operating early-warning model.

### 4. Final test on unseen 2025 data

| Model | Accuracy | Balanced accuracy | Macro-F1 | Severe misses | False alarms |
|---|---:|---:|---:|---:|---:|
| Persistence baseline | 0.962 | 0.659 | 0.637 | 0 | 1 |
| Tuned LightGBM | 0.904 | 0.589 | 0.600 | 0 | 3 |
| **CatBoost, alert at 0.35** | 0.904 | 0.637 | 0.626 | **0** | 4 |
| TabFM, most likely class | 0.962 | 0.659 | 0.637 | 0 | 1 |
| TabFM + LightGBM blend | 0.923 | 0.596 | 0.604 | 0 | 2 |

CatBoost confusion matrix, 2025 (rows are actual, columns predicted):

| | Pred low | Pred elevated | Pred severe |
|---|---:|---:|---:|
| **Low (45)** | 41 | 4 | 0 |
| **Elevated (1)** | 0 | 0 | 1 |
| **Severe (6)** | 0 | 0 | 6 |

2025 had **no onset weeks**, so it tests severity errors and false alarms, not early warning.

### 5. What drives the forecast

![LightGBM gain importance of the 12 core features](docs/figures/fig5_feature_importance.png)

The most recent observed cell count accounts for 60% of LightGBM's gain, followed by weeks since the last bloom (12%) and season (12% combined). In short, the forecast relies on where the bloom stands now, how long since the last one, and the time of year.

---

## Discussion and Reflection

**What worked**

- **Treating unsampled weeks as unknown.** Labelling them as zero would have added 109 fake calm weeks, 104 of them in 2021–2023, and distorted the base rate.
- **Thresholding probabilities instead of taking the most likely class.** It was the single biggest gain in early warning. CatBoost and TabFM both went from 0–2 caught onsets to 6, because rising risk shows up in the probabilities before it becomes the most likely class.
- **Backtesting across five years instead of tuning on one.** 2024 had only 2 onsets, and a threshold of 0.39 looked perfect on it. The 13-onset backtest showed that choice was fragile and gave us a more defensible 0.35.

**What did not work, and why**

- **Environmental features made the forecast worse.** Every group lowered 2024 macro-F1. Likely reasons: (1) at a one-week horizon, the current cell count already summarizes the conditions that caused it; (2) chlorophyll and wind data start in 2018 or later and are 43–60% missing in training, so models can learn "missing means an older year"; (3) regional averaging can hide local drivers; (4) the lags that matter biologically may be longer than one to four weeks. This does not mean the environment is unimportant, only that it adds no signal beyond bloom history for this target.
- **The elevated class is hard.** It is the rarest class (65 of 486 weeks) and often a brief step between low and severe, so models confuse it with its neighbours.
- **Persistence still wins on some metrics.** It has the highest backtest macro-F1 (0.677) and matched TabFM in 2025, a quiet year with steady conditions. Its weakness is that it can never warn about a new bloom, which is the main thing Biointerphase needs.

**Limitations to keep in mind.** The early-warning comparison rests on only 13 onsets, and CatBoost's 0.35 threshold was chosen on that same 2020–2024 window, so its backtest numbers are optimistic. 2025 contained no onsets. The label is the weekly regional maximum, which depends on how much sampling happened that week.

---

## Next Steps

1. **Deploy the early-warning layer** alongside current field monitoring and track its alerts against new samples in the 2026–2027 bloom season. New onsets are the only way to confirm the 0.35 threshold.
2. **Set the threshold by cost.** Work with Biointerphase to price a missed bloom against an extra sampling trip, then choose the cutoff that minimizes that cost.
3. **Extend the horizon** to two- to four-week outlooks, where environmental drivers such as temperature, wind, and chlorophyll are more likely to add value than at one week.
4. **Close the data gaps.** Request a fuller HABSOS extract for 2022–2023, add north–south wind (`vwnd`) to get alongshore wind, and map nutrient stations to the coast.
5. **Model sub-regions and lags.** Test site-level or sub-regional models and longer environmental lags, training each feature group only on the years it covers.
6. **Reuse the pipeline elsewhere** for other Gulf counties or other harmful algae species.

---

## License

This repository does not carry an open-source license. It was created for Break Through Tech AI Studio in partnership with Biointerphase, and all rights are reserved by the project team and partner. Contact the team before reusing the code. The raw datasets remain under the terms of their original providers (NOAA, Mote Marine Laboratory, Sarasota Water Atlas, and others).

---

## Acknowledgements

Thank you to our Challenge Advisor **Alyssa Long** at Biointerphase for the project, data, and guidance on operational thresholds, and to our AI Studio Coach **Eric Bayless** and the Break Through Tech team for their support throughout the program.
