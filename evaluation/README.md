# evaluation: fidelity and utility

Each seeded synthetic run is scored once, and results are reported as mean ± std over the 5 seeds (paper Section 3.3, Appendix A.1).

```bash
python evaluation/eval_fidelity.py bayesian_network aim dpctgan   # default: every method with run CSVs
python evaluation/eval_utility.py  bayesian_network --runs 2      # first 2 seeds only
python evaluation/eval_utility.py  aim dpctgan --epsilon 10       # an ε-sweep arm of the SmartNoise generators
python evaluation/eval_utility.py  ctgan --tag seedfix            # a tagged arm -> results/tuning/
```

Outputs are `results/{fidelity,utility}_per_run.csv` and `results/{fidelity,utility}_summary.csv`. ε-sweep arms go to `results/smartnoise/` and tagged arms to `results/tuning/`. `fidelity_utility_analysis.ipynb` builds the figures in `results/figures/`.

## Fidelity (`eval_fidelity.py`, SDMetrics)

Synthetic data is compared against the **training** data, i.e. how well the generator reproduced the distribution it was fitted on.

| Column | Measures |
|---|---|
| `KSComplement` | marginal similarity of continuous columns |
| `TVComplement` | marginal similarity of categorical columns |
| `CorrelationSimilarity` | Pearson correlation of numerical column pairs |
| `ContingencySimilarity` | joint frequency tables of categorical column pairs |

## Utility (`eval_utility.py`)

- **TSTR:** XGBoost and logistic regression are trained on synthetic data and scored (AUC) on `data/adult_test.csv`, the 5,381 held-out records no generator has seen.
- **TRTR:** the same classifiers are trained on the real 21,523-row training set and scored on the same 5,381 records.
- **Retention** is `TSTR / TRTR`.
- Columns: `tstr_{xgboost,logistic_regression}_auc`, `trtr_…`, `retention_…`.
- Features are one-hot encoded on a layout fitted on the real data only, so each category maps to the same column in every run. One-hot rather than label encoding avoids inventing an order (e.g. for `occupation`). Logistic regression also gets a `StandardScaler`, because without it it does not converge.

An earlier utility measure based on Synthcity's `Metrics.evaluate` was dropped. It split the real training rows internally, so its "held-out" records had been seen by the generator. `archive/aim_tuning/` still uses it.
