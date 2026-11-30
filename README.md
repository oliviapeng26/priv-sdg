# Differential Privacy vs. Empirical Privacy: Benchmarking Tabular Synthetic Data Generators

**NeurIPS 2026 Workshop: Beyond Private Training: The New Landscape of AI Privacy (InfPriv 2026)** · [Paper on OpenReview](https://openreview.net/forum?id=JrcvSDh0zL)

Olivia Peng, Clément L. Canonne, Kanchana Thilakarathna (The University of Sydney)

Contact: Olivia Peng, open0051@uni.sydney.edu.au

We benchmark statistical and neural synthetic data generators, with and without differential privacy (BN vs. AIM, CTGAN vs. DP-CTGAN), on the Adult Census dataset for fidelity, utility, and privacy measured by membership inference attacks (TAPAS). Generator family appears to matter more than DP status: DP yields modest privacy gains at a utility cost for the statistical family, but no measurable privacy benefit for the neural family despite a substantial utility loss. Along the way we traced an ε_eff spike in Synthcity's DPGAN to its seed handling (paper Appendix A.5).

## Repository structure

```
seeds.py                    every fixed seed (data split, TAPAS background/target, run seeds)
data_preprocessing.ipynb    Adult cleaning and 80/20 split -> data/ (gitignored)
requirements.txt            main environment
sdg/                        1. generation
    generate_runs.py            Synthcity: BN, PrivBayes, CTGAN, DPGAN (5 seeds)
    generate_ctgan_seedfix.py   CTGAN with the per-fit seed fix (the CTGAN in the paper)
    generate_smartnoise.py      SmartNoise: AIM, DP-CTGAN
    generate_great.py, generate_dp2stage.py   LLM-based generators (Appendix C)
evaluation/                 2. fidelity and utility (Table 2)
    eval_fidelity.py  eval_utility.py  fidelity_utility_analysis.ipynb  results/
benchmark_tapas/            3. privacy: TAPAS membership inference audits (see its README)
    audits/                     one script per audit
    diagnostics/                Synthcity DPGAN and CTGAN seed investigation (Appendix A.5)
    tuning/                     n_iter convergence check, hyperparameter sensitivity (Appendix A.3)
    privacy_analysis.ipynb      privacy tables and figures
    results/                    sample_size_sweep/  eps_sweep/  tuning/  extras/  tables/  figures/
alt_eff_eps/                ε_eff recomputed with jax_privacy and privacy-estimates (Table 12)
archive/                    superseded experiments, kept for reference (see archive/README.md)
```

## Setup

Main environment (Python 3.10):

```bash
conda create -n priv-sdg python=3.10 -y
conda activate priv-sdg
pip install -r requirements.txt
pip install "pandas>=2.1,<3.0"                 # TAPAS downgrades pandas; re-pin after install
pip install --no-deps smartnoise-synth==1.0.8  # for AIM; see the note at the top of requirements.txt
```

`pip check` will report smartnoise-synth's unsatisfied `opacus<0.15` pin. This is expected: do not let pip downgrade Opacus, as Synthcity's DPGAN needs Opacus 1.x.

Two generators/tools need their own environment:

- **DP-CTGAN** (SmartNoise) needs the Opacus 0.x API, so it runs in a separate environment (we used opacus 0.14.0, torch 1.13.1, smartnoise-synth 1.0.8; see `benchmark_tapas/audits/README_dpctgan.md`).
- **alt_eff_eps** has its own `alt_eff_eps/requirements.txt` (separate venv, setup in that file).

**Data.** Download `adult.data` from the [UCI repository](https://archive.ics.uci.edu/dataset/2/adult) into `data/`, then run `data_preprocessing.ipynb` to write `data/adult_{clean,train,test}.csv`.

## Reproducing the results

Run from the repo root. The GAN generators run on a GPU (we used RTX 4090s); BN and AIM run on CPU. A privacy audit at 1000/2500 trains the generator 3,500 times, so it can take hours.

```bash
# 1. Generate synthetic data (5 seeds each)
python sdg/generate_runs.py bayesian_network
python sdg/generate_ctgan_seedfix.py
python sdg/generate_smartnoise.py aim dpctgan                # add --epsilon for the ε sweep

# 2. Fidelity and utility
python evaluation/eval_fidelity.py bayesian_network aim dpctgan
python evaluation/eval_utility.py  bayesian_network aim dpctgan
python evaluation/eval_fidelity.py ctgan --tag seedfix
python evaluation/eval_utility.py  ctgan --tag seedfix

# 3. Privacy audits (TAPAS)
python benchmark_tapas/audits/run_synthcity_sample_size_sweep.py --methods bayesian_network
python benchmark_tapas/audits/run_synthcity_sample_size_sweep.py --methods ctgan --seed-fix --tag seedfix
python benchmark_tapas/audits/run_aim_audit.py --num-train 1000 --num-test 2500
python benchmark_tapas/audits/run_dpctgan_audit.py           # DP-CTGAN environment
```

Then run `evaluation/fidelity_utility_analysis.ipynb` and `benchmark_tapas/privacy_analysis.ipynb` to rebuild the tables and figures.

| Paper | Where |
|---|---|
| Table 2 (fidelity, utility) | `evaluation/results/{fidelity,utility}_summary.csv` |
| Figure 1, Tables 13–14 (privacy at ε = 1, 1000/2500) | `benchmark_tapas/results/sample_size_sweep/` |
| Figure 2, Table 15 (ε sweep) | `benchmark_tapas/results/eps_sweep/` |
| Tables 6–9 (tuning, convergence) | `benchmark_tapas/results/tuning/`, `evaluation/results/tuning/` |
| Table 10 (sample-size sweep) | `benchmark_tapas/results/sample_size_sweep/` |
| Tables 11–12 (Synthcity DPGAN investigation) | `benchmark_tapas/results/eps_sweep/dpgan/`, `alt_eff_eps/results/` |

More detail: [sdg/README.md](sdg/README.md) (generator configuration), [evaluation/README.md](evaluation/README.md) (metrics), [benchmark_tapas/README.md](benchmark_tapas/README.md) (audit commands, caching, resume), [docs/notes.md](docs/notes.md) (preprocessing, seeds, environment fixes, future work).

**Seeding.** The paper's CTGAN is the seed-fixed rerun (`--seed-fix` / `--tag seedfix`, paper Appendix A.5). Those commands write to the `tuning/ctgan/seedfix/` folders; the CTGAN entries in `evaluation/results/` and `benchmark_tapas/results/sample_size_sweep/ctgan/` hold the same seed-fixed results. The pre-fix CTGAN results are in `archive/ctgan_pre_seedfix/`. AIM's noise comes from OpenDP's unseedable RNG, so AIM runs are not bit-reproducible.

## Citation

```bibtex
@inproceedings{
peng2026differential,
title={Differential Privacy vs. Empirical Privacy: Benchmarking Tabular Synthetic Data Generators},
author={Olivia Peng and Clement Louis Canonne and Kanchana Thilakarathna},
booktitle={Beyond Private Training: The New Landscape of AI Privacy},
year={2026},
url={https://openreview.net/forum?id=JrcvSDh0zL}
}
```
