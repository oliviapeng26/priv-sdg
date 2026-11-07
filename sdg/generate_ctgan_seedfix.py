#!/usr/bin/env python3
"""CTGAN generation with the per-fit seed fix: the "fixed" arm of a before/after check.

Question: do CTGAN's fidelity/utility change once the run seed actually reaches
training? CTGANPlugin._fit builds TabularGAN without random_state (synthcity
plugin_ctgan.py:239), so GAN.__init__ / MLP.__init__ reseed to 0 before training and the
seed passed by sdg/generate_runs.py only acts before that point
(benchmark_tapas/diagnostics/check_ctgan_seed.py, results/extras/ctgan_seed_check/).

This script is generate_runs.py's CTGAN path with ONE change: each fit + generate runs
inside forced_synthcity_seed(seed), so every enable_reproducible_results call in synthcity
uses `seed`, whatever the caller passed. Everything else is imported from generate_runs
(load_train_df, generate_synthcity, device_for, GAN_N_ITER, RUN_SEEDS), so the data, the
plugin kwargs (n_iter=50, plugin defaults), the seeds (100-104) and the device cannot
drift from the existing "unfixed" runs in synthetic_data/runs/ctgan_seed{100..104}.csv.

Output (new folder; nothing existing is read for writing or overwritten):
    synthetic_data/tuning/ctgan/seedfix/seed{seed}.csv
That is the layout evaluation/eval_fidelity.py and eval_utility.py read with
`--tag seedfix`, which scores into evaluation/results/tuning/.

DEVICE: the existing runs used cuda, so this refuses to run on cpu unless --allow-cpu
(a cpu run would not be comparable to them).

Batch-size arms (2026-11): --batch-size N --tag T is the seed-fixed twin of the unfixed
tuning arms (generate_runs.py --batch-size N --tag bsN): same plugin kwargs plus
batch_size=N, same seeds, same device, written to synthetic_data/tuning/ctgan/T/. A
batch size needs an explicit --tag, so it can never land in the default seedfix/ folder.
  python sdg/generate_ctgan_seedfix.py --batch-size 100 --tag bs100-seedfix
  python sdg/generate_ctgan_seedfix.py --batch-size 50 --tag bs50-seedfix

Run from the repo root on the GPU workstation:
  python sdg/generate_ctgan_seedfix.py                 # 5 seeds
  python sdg/generate_ctgan_seedfix.py --runs 1        # smoke test: seed 100 only
Resumable: an existing seed CSV is skipped (--regenerate to re-fit).

Side effect of importing generate_runs: its fit logging lines land in
sdg/generate_runs_log.txt. This script's own log is sdg/generate_ctgan_seedfix_log.txt.
"""

import argparse
import contextlib
import logging
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SDG_DIR = REPO_ROOT / "sdg"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SDG_DIR))

import generate_runs as gr                                        # noqa: E402
from seeds import RUN_SEEDS, NUM_RUNS, set_all_seeds              # noqa: E402

METHOD = "ctgan"
DEFAULT_TAG = "seedfix"       # the default arm: plugin defaults (batch size 200), seed fix on

log = logging.getLogger("generate_ctgan_seedfix")
log.setLevel(logging.INFO)
log.propagate = False
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
for _h in (logging.FileHandler(SDG_DIR / "generate_ctgan_seedfix_log.txt"),
           logging.StreamHandler()):
    _h.setFormatter(_fmt)
    log.addHandler(_h)


@contextlib.contextmanager
def forced_synthcity_seed(seed: int):
    """Inside the block, every call to synthcity's enable_reproducible_results seeds
    with `seed`, whatever seed the caller passed. Yields the names of the modules patched.

    COPY of benchmark_tapas/common.py::forced_synthcity_seed (the DPGAN seed fix), kept
    here because importing benchmark_tapas/common.py from sdg/ pulls in the TAPAS and
    xgboost code that generate_runs.py deliberately keeps out of the torch process.
    Keep the two in step. The function is found, not listed: the home module is patched,
    and so is every loaded synthcity module that imported it by name. Restoration is in
    `finally`, so an exception mid-fit cannot leave the override installed.
    """
    import synthcity.utils.reproducibility as repro
    original = repro.enable_reproducible_results

    def forced(*args, **kwargs):
        return original(seed)

    sites = []
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith("synthcity"):
            continue
        try:
            if getattr(mod, "enable_reproducible_results", None) is original:
                sites.append(mod)
        except Exception:
            continue
    for mod in sites:
        mod.enable_reproducible_results = forced
    try:
        yield [m.__name__ for m in sites]
    finally:
        for name, mod in list(sys.modules.items()):
            if mod is None or not name.startswith("synthcity"):
                continue
            try:
                if getattr(mod, "enable_reproducible_results", None) is forced:
                    mod.enable_reproducible_results = original
            except Exception:
                continue


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=NUM_RUNS,
                        help=f"how many of the {NUM_RUNS} run seeds to use (default: all)")
    parser.add_argument("--regenerate", action="store_true",
                        help="re-fit even when a seed CSV already exists")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="run on cpu (NOT comparable to the existing cuda runs)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="tuning arm: GAN batch size (default: the plugin's own, 200). "
                             "Needs an explicit --tag")
    parser.add_argument("--tag", default=DEFAULT_TAG,
                        help=f"names the arm; runs go to synthetic_data/tuning/ctgan/<tag>/ "
                             f"(default: {DEFAULT_TAG})")
    args = parser.parse_args()
    if args.batch_size is not None and args.tag == DEFAULT_TAG:
        parser.error(f"--batch-size needs an explicit --tag other than {DEFAULT_TAG!r}, "
                     f"so a tuning arm never lands in the default arm's folder")
    out_dir = gr.TUNING_SYNTH_ROOT / METHOD / args.tag

    device = gr.device_for(METHOD)
    if device != "cuda" and not args.allow_cpu:
        log.error(f"device is {device!r}, but the existing ctgan runs used cuda. "
                  f"Run on the GPU workstation, or pass --allow-cpu knowing the "
                  f"result is not comparable.")
        return 1

    run_seeds = RUN_SEEDS[:args.runs]
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"=== generate_ctgan_seedfix: seeds={run_seeds}, device={device}, "
             f"n_iter={gr.GAN_N_ITER}, batch_size={args.batch_size or 'plugin default'} "
             f"-> {out_dir.relative_to(REPO_ROOT)} ===")

    train_df = gr.load_train_df()
    log.info(f"Loaded training split: {train_df.shape}")

    # Warm-up (untimed, discarded): import every module the CTGAN fit touches BEFORE the
    # override is installed, so each "imported by name" site exists and gets patched.
    from synthcity.plugins import Plugins
    Plugins().get(gr.METHOD_SPEC[METHOD], device=device)
    import synthcity.plugins.core.plugin                          # noqa: F401
    import synthcity.plugins.core.models.gan                      # noqa: F401
    import synthcity.plugins.core.models.mlp                      # noqa: F401
    import synthcity.plugins.core.models.tabular_gan              # noqa: F401
    import synthcity.plugins.generic.plugin_ctgan                 # noqa: F401

    fitted = 0
    for run_idx, seed in enumerate(run_seeds):
        path = out_dir / f"seed{seed}.csv"
        log.info(f"  run {run_idx}/{len(run_seeds) - 1}, seed {seed}")
        if path.exists() and not args.regenerate:
            log.info(f"  cached at {path.relative_to(REPO_ROOT)}, skipping "
                     f"(--regenerate to re-fit)")
            continue
        try:
            set_all_seeds(seed)
            t0 = time.perf_counter()
            with forced_synthcity_seed(seed) as patched:
                synthetic = gr.generate_synthcity(METHOD, train_df, seed, device,
                                                  batch_size=args.batch_size)
            wall = round(time.perf_counter() - t0, 2)

            synthetic = synthetic[train_df.columns.tolist()]
            assert len(synthetic) == len(train_df), \
                f"seed {seed}: generated {len(synthetic)} rows, expected {len(train_df)}"
            assert not synthetic.isna().any().any(), f"seed {seed}: NaNs in output"
            synthetic.to_csv(path, index=False)
            fitted += 1
            log.info(f"  {len(synthetic)} rows | {wall}s | device={device} | "
                     f"override patched {len(patched)} module(s) "
                     f"-> {path.relative_to(REPO_ROOT)}")
        except Exception:
            log.error(f"  seed {seed} FAILED:\n{traceback.format_exc()}")

    log.info(f"=== Done: {fitted} run(s) generated in {out_dir.relative_to(REPO_ROOT)}/ ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
