# Notes

Working notes that don't belong to a single pipeline stage.

## Dataset preprocessing (`data_preprocessing.ipynb`)

The input is Adult Census (`data/adult.data` from UCI): no header, a space after each comma, and missing values written as `?`. `data/` is gitignored.

1. Drop rows with missing values.
2. Drop `fnlwgt` (census sampling weight) and `education` (redundant with `education_num`).
3. Deduplicate **after** dropping columns. `fnlwgt` made rows unique, so some identical rows only become duplicates once it is removed.
4. Make a stratified 80/20 split on `income` with `DATA_SPLIT_SEED`, giving 21,523 train and 5,381 test rows. Generators only see the train split. The notebook's last cell checks that the CSVs on disk are exactly this split.

This writes `data/adult_clean.csv`, `data/adult_train.csv` and `data/adult_test.csv` (13 attributes plus target).
- Continuous: `age, education_num, capital_gain, capital_loss, hours_per_week`
- Categorical: `workclass, marital_status, occupation, relationship, race, sex, native_country`
- Target: `income`

## Seeds (`seeds.py`)

All fixed seeds live in `seeds.py`. The data, TAPAS and run seeds are frozen: changing one would invalidate `data/`, the synthetic data, cached threat models and every committed result.

| Seed | Value | Controls |
|---|---|---|
| `DATA_SPLIT_SEED` | 42 | 80/20 train/test split |
| `TAPAS_BG_SEED` | 42 | 499-record TAPAS background sample |
| `TAPAS_TARGET_SEED` | 43 | target / alternate record selection |
| `TAPAS_GENERATOR_SEED_BASE` | 1000 | fit *i* of an audit runs at seed 1000 + *i* |
| `SCORE_SUBSET_SEED`, `SCORE_ATTACK_SEED` | 44, 45 | raw-score re-extraction in `archive/baseline_50_100/` only; not frozen |
| `RUN_SEEDS` | 100–104 | per-run generator and classifier seed for mean ± std |

The per-fit seed in an audit matters. Synthcity reseeds globally on every `fit()` and defaults to seed 0, so without a distinct seed per fit, every D+ (and every D−) synthetic dataset was identical. All privacy results from before 2026-08-23 were invalid for this reason and were deleted. A second, separate reset inside Synthcity's GAN training is what `--seed-fix` handles (paper Appendix A.5).

`set_all_seeds(seed)` seeds numpy and `random`, and seeds torch only if torch is already imported.

## Environment notes

**macOS OpenMP crash (torch + xgboost).** `libxgboost.dylib` uses Homebrew's libomp, while torch bundles its own. Once torch is imported, XGBoost crashes (`OMP: Error #179` or a segfault) as soon as it starts a thread pool. The pipeline avoids this by design: generation never imports xgboost and evaluation never imports torch. Anything that loads both still needs a fix, e.g. `benchmark_tapas/tuning/convergence_check.py`. Either point torch at Homebrew's libomp:

```bash
cd $CONDA_PREFIX/lib/python3.10/site-packages/torch/.dylibs
cp -p libomp.dylib libomp.dylib.bak
ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib libomp.dylib
```

or set `OMP_NUM_THREADS=1`. `pip install -U torch` restores torch's own copy, so the symlink has to be redone after any upgrade.

**Long jobs.** Use `conda activate`, not `conda run -n ...`, because `conda run` buffers stdout until the job ends.

## Future work

- **Privacy variance.** Fidelity and utility use 5 seeds, but each privacy audit is a single run. Groundhog and ShadowModelling also vary between re-runs on identical synthetic data (`archive/dp_ctgan_sep2_attack_rerun/`).
- **AIM at ε = 100** was not run (about 12 h of synthetic pool per arm).
- **AIM δ sensitivity.** AIM uses δ = 1e-9, which is stricter than the other DP generators. A rerun at a matched δ would separate the budget from the algorithm.
- **BN vs PrivBayes.** Whether the in-degree-1 Chow-Liu tree explains BN's utility gap is untested (`sdg/README.md`). Synthcity PrivBayes has no ε sweep after the seeding fix.

## Commit convention

`feat:` `fix:` `chore:` `docs:` `refactor:` `test:`
