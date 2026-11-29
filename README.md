# Road Accident Risk Analysis in Rwanda

**GROUP D · PUBLIC SAFETY**  
*Big Data Analytics | Adventist University of Central Africa (AUCA)*

**End-of-Semester Project**

| | |
|---|---|
| **Representative** | IREMBERE Olivier |
| **Team Size** | 13 Students |

> ## ⚠️ This project uses SYNTHETIC data
> Record-level Rwanda National Police data was not available in time. With our lecturer's approval, we generated a clearly labelled **simulated** dataset with a documented, seeded script. **No row describes a real crash, person, vehicle or location.** The patterns come from assumptions written into the generator, so the results show that our *method* works. They are **not** findings about real road risk in Rwanda. Every output (notebook, charts, dashboard, slides, report) says so.

![Executive brief of the Umuhanda dashboard](docs/images/dashboard_1_executive_brief.png)

---

## Research question and objectives
*What patterns are associated with road accidents, and can available data predict accident severity or risk?*

1. Investigate accident patterns by location, time and road conditions.
2. Clean and explore a road-safety dataset, with a cleaning log.
3. Develop and evaluate a severity prediction model.
4. Build an interactive dashboard communicating risk patterns, limitations and prevention insights.

**Prediction target:** `grievous_or_fatal` = 1 if a crash is *Serious/grievous* or *Fatal*, otherwise 0 (about 20% of crashes).

---

## Project structure

```text
road-accident-risk-rwanda/
├── dashboard/
│   └── road_risk_atlas_dashboard.html        <- the interactive dashboard (Umuhanda), one offline file
│
├── data/
│   ├── DATA_DICTIONARY.md                    <- columns, planted assumptions, data problems added on purpose
│   ├── raw/
│   │   └── rwanda_road_crashes_SYNTHETIC.csv <- raw synthetic data (3,030 rows, deliberately messy)
│   └── processed/
│       └── rwanda_crashes_cleaned.csv        <- cleaned data (2,979 rows), created by the notebook
│
├── docs/
│   ├── README.md                              <- what to place here (report PDF, slides)
│   └── images/                                <- dashboard screenshots used in this README
│
├── notebooks/
│   └── Group_D_Rwanda_Road_Safety_Synthetic.ipynb <- cleaning, EDA, tests, models, validation, dashboard build
│
├── results/                                   <- everything the notebook produces
│   ├── tables/
│   │   ├── cleaning_log.csv                   <- issue, rows affected, action, reason
│   │   ├── chi_square_results.csv             <- chi-square, Cramér's V, Holm-adjusted p-values
│   │   ├── model_results_test.csv             <- test-set metrics for every model and feature set
│   │   ├── bootstrap_ci.csv                   <- 95% bootstrap intervals for the best models
│   │   ├── threshold_tradeoff.csv             <- recall, precision, false alarms by alarm threshold
│   │   ├── odds_ratios.csv                   <- risk factors as odds ratios
│   │   └── planted_vs_estimated.csv           <- method validation against the planted effects
│   ├── figures/                               <- 10 EDA and model charts (PNG)
│   └── consistency_check_output.txt           <- output of check_consistency.py
│
├── src/                                       <- reusable scripts
│   ├── generate_synthetic_data.py             <- seeded generator (seed 2026); recreates data/raw exactly
│   ├── build_dashboard.py                     <- builds the dashboard HTML from the notebook results
│   └── check_consistency.py                   <- recomputes headline numbers to cross-check report, slides, dashboard
│
├── .gitignore                                 <- ignore rules for Git
├── README.md                                   <- you are here
└── requirements.txt                            <- Python dependencies
```

**Data flow:** `data/raw` → notebook cleaning → `data/processed` → EDA, tests and models → `results/` → `src/build_dashboard.py` → `dashboard/`.

---

## Quick start

```bash
git clone <your-repo-url>
cd road-accident-risk-rwanda
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Group_D_Rwanda_Road_Safety_Synthetic.ipynb
```

In the notebook, run the two set-up cells first, then **Run all** (about 5 to 10 minutes, mostly model tuning). Any single section can also be run on its own: each cell rebuilds what it needs if an earlier cell was skipped.

```bash
python src/generate_synthetic_data.py   # optional: recreates data/raw exactly (seed 2026)
python src/check_consistency.py         # prints the headline numbers (needs the notebook outputs)
```

**View the dashboard:** open `dashboard/road_risk_atlas_dashboard.html` in any browser (works offline). To share it online, enable **GitHub Pages** for the repository.
**Google Colab:** clone the repository (`!git clone <your-repo-url>`) and open the notebook from the `notebooks/` folder.

---

## Method in brief

1. **Data:** 3,030 simulated crashes (2022 to 2025) across five provinces, with district, sector, road, coordinates, weather, lighting, vehicle, driver and outcome fields (see `data/DATA_DICTIONARY.md`).
2. **Cleaning (3,030 → 2,979 rows):** duplicates, missing target, inconsistent labels, impossible ages, swapped coordinates, date features, "Unknown" categories; outcome counts excluded to prevent leakage.
3. **EDA:** class balance, time, weekday-by-hour, road, vehicle, driver, province, district and road rankings, simulated crash map.
4. **Statistics:** chi-square tests (Cramér's V) with Holm correction for 18 simultaneous tests.
5. **Models:** majority baseline, Logistic Regression, Logistic Regression + SMOTE, Random Forest, Gradient Boosting; stratified 80/20 split, 5-fold CV and grid search on training data only, class weights for imbalance.
6. **Two feature sets:** **A** uses all features; **B** hides `other_party` (who or what was hit) to show how much prediction depends on it.
7. **Uncertainty and validation:** 95% bootstrap intervals; the pipeline is tested against the effects planted in the generator (rank correlation 0.90).

## Headline results (simulated data; 596 unseen test crashes, 120 serious)

| Feature set (best model) | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Majority baseline | 0.00 | 0.00 | 0.00 | 0.50 |
| **A**: all features (Logistic Regression) | 0.68 [0.60–0.76] | 0.39 [0.32–0.46] | 0.49 [0.43–0.56] | 0.79 [0.75–0.83] |
| **B**: without "who was hit" (Gradient Boosting) | 0.54 [0.45–0.63] | 0.31 [0.25–0.37] | 0.39 [0.32–0.46] | 0.67 [0.62–0.73] |

Brackets are 95% bootstrap intervals. Differences between individual algorithms are within noise; the gap between sets A and B is not.

**Patterns in the simulated data:** 47% of crashes with a pedestrian as the other party were serious or fatal (vs 8% for cars); 42% vs 22% for riders without/with a helmet; 35% on dark nights vs 17% in daylight; 25% outside Kigali vs 17% in Kigali City.

---

## The dashboard: Umuhanda

| Priority matrix of roads | Cost-based threshold optimiser |
|---|---|
| ![Priority matrix](docs/images/dashboard_3_priority_matrix.png) | ![Cost optimiser](docs/images/dashboard_4_cost_optimiser.png) |

Six tabs: **Executive brief**, **Explore patterns**, **Hotspot priorities**, **Model and value**, **Impact planner** (what-if sliders for helmets, lighting, speed and alcohol enforcement) and **Method and limits**. A banner states on every screen that the data are synthetic.

![Impact planner](docs/images/dashboard_5_impact_planner.png)

---

## Limitations
- **Synthetic data:** all patterns, locations and trends come from our own assumptions; scores are partly circular because the generating rules are known.
- No traffic-volume (exposure) data: results are shares of crashes, not risk per trip or kilometre.
- Coordinates are sector centres plus random offsets; road names are illustrative.
- Alcohol and speeding are scene-assessed ("suspected"), so the model assesses severity; it is not a pre-crash forecast.
- Few serious crashes in the test set give wide uncertainty; the impact planner is an approximation, not a forecast.

## Ethics
No real person, number plate or crash site is used. The model and dashboard are educational decision-support exercises, not substitutes for public-safety judgement, and must not be used to blame groups of people. If real police data is obtained later, it must be de-identified and used only with written permission.

## Next step
Repeat the analysis on real, de-identified Rwanda National Police crash records. The notebook runs unchanged on a file with the same columns.

## References
- Patel A, Krebs E, Andrade L, Rulisa S, Vissoci JRN, Staton CA. *The epidemiology of road traffic injury hotspots in Kigali, Rwanda from police data.* BMC Public Health. 2016;16:697. doi:10.1186/s12889-016-3359-4
- World Health Organization. *Global Status Report on Road Safety.*
- Pedregosa et al., *Scikit-learn* (JMLR 2011); Chawla et al., *SMOTE* (JAIR 2002); Plotly Python and plotly.js.

## Team and license
.GROUP: D      

.Lecturer: ISHIMWE Prince 

.AUCA, Big Data Analytics

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 IREMBERE Olivier and Group D, AUCA.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
