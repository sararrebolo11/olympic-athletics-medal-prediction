# What Drives Olympic Victory in Athletics?

**Physical profile, experience and country as predictors of medal success**

This project investigates the factors associated with Olympic medal success in individual athletics events. It combines historical Olympic results and athlete biographical data with statistical analysis, machine learning and model explainability.

Developed as part of the Foundations of Data Science course, MSc in Data Science, Faculty of Sciences, University of Lisbon (2026/27).

## Research question

> Which athlete characteristics are most strongly associated with winning an Olympic medal in athletics?

The study examines whether previous Olympic experience and historical country performance provide additional predictive information beyond athletes' physical profiles.

## Dataset

Two Kaggle datasets were integrated:

- [Olympics History 1896–2024: Athletes and Results](https://www.kaggle.com/datasets/rahibvk/olympics-history-1896-2024-fullschema) — Olympic events, countries and medal outcomes.
- [Summer Olympics Medals (1896–2024)](https://www.kaggle.com/datasets/stefanydeoliveira/summer-olympics-medals-1896-2024) — athlete identifiers and biographical characteristics, including age, height and weight.

The final analytical dataset covers eight Summer Olympic editions (1988–2016). The 2020 and 2024 editions were excluded from modelling due to missing biographical information. Relays were excluded to focus on individual performance.

| Dataset characteristic | Value |
|---|---:|
| Athlete–Games–event-category observations | 14,731 |
| Unique athletes | 9,945 |
| Event categories | 9 |
| Medal-winning observations | 950 |
| Positive class prevalence | 6.45% |

Each observation represents an athlete in one Olympic edition and event category. The binary target indicates whether the athlete won at least one medal in that category and edition.

## Methodology

1. **Data preparation and integration:** cleaning, name normalisation, entity resolution, event grouping and feature engineering.
2. **Data profiling and exploratory analysis:** missing-value assessment, descriptive statistics and standardised effect sizes within event categories and sex.
3. **Feature engineering:** comparison of two feature sets:
   - **Set A — Physical profile:** sex, age, height, weight, BMI, event category and missingness indicator.
   - **Set B — Extended profile:** Set A plus previous Olympic appearances, previous medals and the country's athletics medal count in the two preceding Olympic editions.
4. **Classification:** comparison of Logistic Regression, Decision Tree, Random Forest and Gradient Boosting, alongside prevalence and previous-medals-only baselines.
5. **Validation:** five-fold stratified group cross-validation (grouped by athlete), expanding-window temporal validation for 2012 and 2016, and athlete-level bootstrap confidence intervals.
6. **Explainability:** logistic regression odds ratios with athlete-clustered standard errors, decision rules and SHAP feature importance.

Preprocessing is fitted within training folds to avoid test-data leakage. Historical features use information from previous Games only.

## Model performance

Mean cross-validation PR-AUC (average precision):

| Model | Set A | Set B |
|---|---:|---:|
| Logistic Regression | 0.090 | 0.214 |
| Decision Tree | 0.078 | 0.187 |
| Random Forest | 0.082 | 0.216 |
| Gradient Boosting | 0.088 | **0.227** |

The prevalence baseline is **0.064**. PR-AUC is the primary evaluation metric because medal-winning observations are rare.

Gradient Boosting with Set B also achieved a mean ROC-AUC of 0.781 and F1-score of 0.289. Its mean PR-AUC across folds was 0.227 ± 0.064 (standard deviation). The extended feature set improved performance in both temporal test years.

## Key findings

- Previous Olympic experience and historical country strength were more informative than physical characteristics alone.
- Physical characteristics showed discipline-specific associations: for example, medallists in sprints tended to be taller and heavier than non-medallists, whereas long-distance events showed different patterns.
- Adding experience and country features substantially improved all four classifiers.
- Logistic Regression achieved performance close to more complex ensemble models, demonstrating the value of interpretable approaches.
- Performance declined for previously unseen athletes, limiting the models' ability to identify new Olympic champions.

### Physical characteristics by event category

![Standardised effect sizes for physical characteristics](figures/effect_sizes.png)

### Model explainability

![SHAP summary plot for Gradient Boosting](figures/shap_summary.png)

SHAP and logistic regression both highlight previous Olympic success, experience, historical country strength and age as important predictors. These findings describe associations, not causal effects.

## Repository structure

```text
.
├── data/           # Original input datasets (if redistribution is permitted)
├── figures/        # Effect-size and SHAP visualisations
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_data_profiling.ipynb
│   └── 03_modeling.ipynb
├── report/         # Research report and optional LaTeX source
├── results/        # Evaluation tables and profiling reports
└── README.md
```

## How to run

Clone or download the repository. Download the original datasets from their linked sources if they are not included, and save them in `data/` as `olympics_dataset.csv` and `physical_profile.csv`.

Install Jupyter and the project dependencies in a dedicated Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install jupyter pandas numpy scikit-learn matplotlib statsmodels shap fg-data-profiling
```

The current notebooks use relative paths and expect all inputs in the working directory. To reproduce the original workflow without changing the organised repository, create a separate working directory and copy the inputs and notebooks into it:

```bash
mkdir -p .run
cp data/olympics_dataset.csv data/physical_profile.csv .run/
cp notebooks/*.ipynb .run/
cd .run
jupyter lab
```

Run the three notebooks in order:

1. `01_data_preparation.ipynb` — generates `athletics_model_table.csv`.
2. `02_data_profiling.ipynb` — generates HTML profiling reports.
3. `03_modeling.ipynb` — generates evaluation results, figures and temporary caches.

Generated files are stored in the working directory and its subdirectories. Cached outputs can be removed to recompute the models. The random seed is set to 42.

## Technologies

Python · Jupyter Notebook · pandas · NumPy · scikit-learn · statsmodels · Matplotlib · SHAP · fg-data-profiling

## Limitations and future work

- Height and weight are recorded as static athlete-level measurements.
- Personal bests, training history and other performance indicators are not available.
- The positive class is small, and only two editions are used for temporal testing.
- Model hyperparameters were fixed rather than systematically tuned.
- Country strength is a historical performance proxy, not a direct measure of funding or resources.

Future work could incorporate pre-Games personal bests, more recent athlete data and event-specific models. The results should not be used as causal evidence or as an athlete selection tool.

## Contributors

- Clara Forrellat
- Matilde Fortes
- Sara Rebolo
- Tomás Camacho

Academic group project - Foundations of Data Science, MSc in Data Science, Faculty of Sciences, University of Lisbon, 2026/27.