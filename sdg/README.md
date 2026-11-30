# sdg: synthetic data generation

Every generator is fitted on `data/adult_train.csv` (21,523 rows) and samples the same number of rows, once per seed in `seeds.RUN_SEEDS` (100–104). Hyperparameters are library defaults unless listed below (paper Section 3.1, Appendix A.2).

| Script | Generators | Output |
|---|---|---|
| `generate_runs.py` | Synthcity: `bayesian_network`, `privbayes`, `ctgan`, `dpgan` | `synthetic_data/runs/{method}_seed{seed}.csv` |
| `generate_ctgan_seedfix.py` | CTGAN with the per-fit seed fix (the CTGAN in the paper) | `synthetic_data/tuning/ctgan/{tag}/seed{seed}.csv` |
| `generate_smartnoise.py` | SmartNoise: `aim`, `dpctgan` | `synthetic_data/smartnoise/{generator}/eps{eps}/seed{seed}.csv` |
| `generate_great.py`, `generate_dp2stage.py` | GReaT, DP-2Stage (paper Appendix C) | see each script's docstring |
| `aim.py` | AIM bin edges (`BIN_EDGES`), imported by the generation, audit and wrapper scripts | — |

```bash
python sdg/generate_runs.py bayesian_network ctgan     # name methods explicitly
python sdg/generate_runs.py privbayes --runs 2         # first 2 seeds only
python sdg/generate_ctgan_seedfix.py                   # --batch-size N --tag T for the tuning arms
python sdg/generate_smartnoise.py aim dpctgan --epsilon 10
```

Scripts are resumable: an existing run CSV is reused and the fit skipped (`--regenerate` forces a re-fit). Wall clock and peak memory per fit go to `evaluation/results/computational_cost.csv` (Synthcity) and `evaluation/results/smartnoise/generation_cost.csv` (SmartNoise). Generation never imports xgboost and the eval scripts never import torch, so the two OpenMP runtimes never meet in one process (see `docs/notes.md`).

## Generator notes

**CTGAN seed reset.** Synthcity's `CTGANPlugin._fit` builds `TabularGAN` without `random_state`, so the GAN reseeds to 0 before training and the run seed passed by `generate_runs.py` has no effect on training. `generate_ctgan_seedfix.py` forces the seed through (`benchmark_tapas/diagnostics/check_ctgan_seed.py` shows the check). DPGAN has the same reset (paper Appendix A.5).

**BN vs PrivBayes are not the same architecture in Synthcity**, so their difference is not purely the cost of DP:

| | `bayesian_network` | `privbayes` |
|---|---|---|
| continuous encoding | `TabularEncoder(max_clusters=10)` plus `encoder_noise_scale=0.1` jitter | `n_bins=100` uniform bins |
| structure learning | `tree_search` (Chow-Liu, in-degree 1) | greedy degree-K network, `K=0` → auto |

Measured on 2026-08-15 (5 BN seeds, 1 seed for the matched arm): giving BN 100 clusters and no jitter moves KSComplement from 0.727 to 0.972, but TSTR stays at 0.759. So the encoder explains BN's fidelity gap but not its utility gap to PrivBayes. The in-degree-1 tree is the remaining suspect; this is untested.

**AIM** (`snsynth.aim.AIMSynthesizer`, on `mbi` 1.1.0). It uses the reference implementation's defaults: `degree=2`, `max_cells=10000`, `max_model_size=80`, `rounds = 16 × n_cols`.
- *Discretisation.* AIM needs discrete data, so the five continuous columns are binned before fitting and decoded after. Bin edges are fixed constants from the public Adult codebook (paper Table 4), never estimated from data, so no budget is spent on preprocessing. `capital_gain` / `capital_loss` (90.7% / 94.8% exact zeros) get a zero bin plus 19 log-spaced bins. Decoding draws uniformly inside the bin and floors. Round-trip error with no DP noise: mean |Δ| = 1.3 years (age), 0.0 (education_num), 2.3 hours (hours_per_week).
- *δ.* AIM uses δ = 1e-9, matching the AIM paper, the reference implementation and SmartNoise's default. It cannot be pure DP, since it is accounted under zCDP. δ is not matched across generators: DP-CTGAN derives δ = 1/(n√n) internally, Synthcity's DPGAN uses δ = 1/n and PrivBayes is pure DP.
- *Seeding.* AIM's Gaussian noise comes from OpenDP's unseedable CSPRNG, so AIM runs are not bit-reproducible.

**DP-CTGAN** (`snsynth` DP-CTGAN) treats ε as a stopping rule: σ = 5 is fixed and training stops once the accountant reports the budget spent, or at 300 epochs (paper Table 5). It needs the Opacus 0.x API, so it runs in its own environment (see the main README).

## Devices

| Generator | Device |
|---|---|
| BN, PrivBayes, AIM | CPU |
| CTGAN, DPGAN, DP-CTGAN, GReaT, DP-2Stage | CUDA |

Peak memory is measured with `tracemalloc`, which sees Python-level allocations only. It misses torch CUDA buffers, JAX buffers and C-extension allocations, so it badly understates CTGAN/DPGAN/AIM memory. Wall clock is the trustworthy cross-method column (paper Table 17).

## GReaT sampling speed

GReaT is fine-tuned with gpt2, 10 epochs, batch size 32 and fp16. On the two-RTX-4090 workstation it needs `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`, because consumer cards lack P2P/IB. The table below is from `great_sanity_check.py` (500-row sample):

| LLM | sample `k` | fit | sample |
|---|---|---|---|
| distilgpt2 | 100 (be_great default) | 7.8 s | 581.4 s |
| distilgpt2 | 2000 | 7.7 s | 291.5 s |
| distilgpt2 | 2000 (rerun) | 8.0 s | 461.5 s |
| gpt2 | 2000 | 11.5 s | 14.2 s |

The default `k=100` (the generation batch size) left the GPU almost idle during sampling. gpt2 was both faster and far less variable than distilgpt2, and this was not a warm-cache effect.

## Known issues

- `aim.py` is partly legacy: only `BIN_EDGES` and its encode/decode helpers are used, and its `main` still writes `*_LEGACY.csv` outputs.
