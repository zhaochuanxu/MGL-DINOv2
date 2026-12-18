# Code inventory and static dependency analysis

This document records which files from the working project were copied into the
public repository, which were left out, and why.  The selection was made from a
static scan of imports, entry points and file-system access, followed by test
runs of every included analysis/figure script that does not require model
weights.

## 1. Included scripts

| Repository path | Origin | Role | Local imports | Needs |
|---|---|---|---|---|
| `src/config.py` | rewritten from `src/config.py` | project-root resolution and shared constants | - | - |
| `src/dataset.py` | `src/dataset.py` | dataset class, transforms, loaders | `config` | Minet v2 images (or `data/img256` cache) |
| `src/metrics.py` | `src/metrics.py` | accuracy, macro-F1, confusion matrix | - | numpy, sklearn |
| `src/models_mgl.py` | `src/models_mgl.py` | LoRA wrapper, MGL head, MGL-DINOv2 | - | timm, torch |
| `src/prepare_cache.py` | `src/prepare_cache.py` | optional 256-px JPEG cache | `config` | images |
| `src/train.py` | `src/train.py` | ResNet-50 / DINOv2 linear probe | `config`, `dataset`, `metrics` | images, GPU, pretrained backbones |
| `src/train_stage3.py` | `src/train_stage3.py` | baselines and E1-E3 ablations | `config`, `dataset`, `metrics`, `models_mgl` | images, GPU, pretrained backbones |
| `src/train_stage4.py` | `src/train_stage4.py` | MGL-DINOv2-Stable training (EMA + low-LR) | `config`, `dataset`, `metrics`, `models_mgl` | images, GPU (CPU smoke test via `--random-init`) |
| `src/train_stage4_linear_ablation.py` | `src/train_stage4_linear_ablation.py` | LoRA + linear head control, same Stable recipe | `config`, `dataset`, `metrics`, `models_mgl`, `train_stage4` | images, GPU, pretrained backbone |
| `src/train_control.py` | `src/train_control.py` | random-split leakage control and full fine-tune control | `config`, `dataset`, `metrics`, `models_mgl`, `train_stage4` | images, GPU, pretrained backbone |
| `src/eval.py` | `src/eval.py` | evaluation of `train.py` baselines | `config`, `dataset`, `metrics`, `train` | checkpoint |
| `src/eval_stage3.py` | `src/eval_stage3.py` | unified evaluation; writes `metrics_test.json` and `test_preds.npz` | `config`, `dataset`, `metrics`, `train_stage3` | checkpoint |
| `src/eval_timm_run.py` | `src/eval_timm_run.py` | evaluation of a timm run (DenseNet-201) | `config`, `dataset`, `metrics` | checkpoint |
| `src/export_baseline_preds.py` | `src/export_baseline_preds.py` | export predictions for earlier baseline runs | `config`, `dataset`, `metrics`, `train` | checkpoint/features |
| `audit/build_manifest.py` | `src/build_manifest.py` | pHash audit, cross-class removal, group split | `config` | images, `imagehash` |
| `audit/audit_sensitivity.py` | `src/audit_sensitivity.py` | pHash threshold sensitivity and DINOv2 cross-group similarity | `config` | images + pHash array; `--dino` also needs pretrained DINOv2 |
| `stats/aggregate_stage4.py` | `src/aggregate_stage4.py` | mean ± std tables for three seeds | `config` | released metrics/meta |
| `stats/cluster_bootstrap.py` | `src/cluster_bootstrap.py` | 306-group paired cluster bootstrap (2,000 resamples) | - | released predictions/manifests |
| `stats/stats_stage3.py` | `src/stats_stage3.py` | McNemar and paired bootstrap on stage-3 predictions | `config` | released predictions |
| `stats/eval_shortcut_occlusion.py` | `src/eval_shortcut_occlusion.py` | equal-area occlusion control | `config`, `dataset`, `metrics`, `models_mgl` | checkpoints, images |
| `stats/verify_results.py` | adapted from `release_package/scripts/verify_all_tables.py` | recomputes Tables 1-7 from released artifacts | - | released `data/`, `results/` |
| `figures/figures_stage4.py` | `src/figures_stage4.py` | attention maps, t-SNE, confusion matrices | `config`, `dataset`, `models_mgl`, `train_stage3` | metrics for Fig. 5; checkpoint/backbone for Figs. 3 and 6 |
| `figures/figures_stage8.py` | `src/figures_stage8.py` | main figures 1-6 and Fig. S1 | `config`, `dataset`, `train_stage3`, `figures_stage4` | released artifacts; images for Fig. 1; weights for Figs. 3 and 6 |
| `figures/draw_fig1_svg.py` | `src/draw_fig1_svg.py` | vector production variant of the architecture figure | - | a TrueType font (Arial/Liberation/DejaVu) |
| `examples/generate_dummy.py` | new | synthetic 70-image smoke-test corpus | - | numpy, Pillow |

`stats/verify_results.py` is the only script not taken from `src/`; it was
adapted from the earlier internal verification script that accompanied the
manuscript.  Its expected numbers (`PAPER`) were not changed.

## 2. Excluded source files

| Source file | Reason for exclusion |
|---|---|
| `src/selfcheck.py` | Interactive GPU/CUDA environment self-test with hard-coded cache directories and interpreter path; it produces no scientific artifact and duplicates checks now in `README.md` and `stats/verify_results.py`. |
| `src/control_report.py` | Early reporting helper that printed numbers from an older `experiments/` tree and the manuscript draft. Its numbers are covered by `results/metrics/`, `results/stats/` and `stats/verify_results.py`. |
| `src/summarize.py` | Early aggregation of two baseline runs into a drafting JSON/markdown fragment under the old directory layout; superseded by `results/all_metrics.csv` and `stats/aggregate_stage4.py`. |
| `src/summarize_stage3.py` | Internal drafting helper that re-instantiated timm models to print parameter counts and wrote `experiments/stage3_tables.md`; the final metrics, parameter counts and markdown tables are already in `results/`. |
| `src/wordcount.py` | Counts words in the LaTeX manuscript (`paper/latex/...`), which is not part of this code repository. |
| `src/run_controls.sh`, `src/run_stage3.sh`, `src/run_stage4.sh` | Machine-specific shell launchers containing absolute drives, a local conda interpreter and a mirror endpoint. Their effective commands are documented in `README.md` and `docs/USER_GUIDE.md`. |

Not copied from the working project: draft/manuscript sources, internal
working notes and audit reports, temporary debugging scripts, backups,
checkpoints/weights, Kaggle credentials, cached `img256` images, and IDE
configuration.  The full Minet v2 image corpus is not redistributed either;
see `README.md` for the download location and licence.

## 3. Portability changes (no numerical logic changed)

The following edits were made while copying files.  No loss function, optimizer,
learning rate, schedule, seed, architecture, augmentation, metric definition or
manuscript number was changed.

* `src/config.py` was rewritten to resolve the project root from
  `MGL_PROJECT_ROOT`, then `configs/release.yaml`, then the repository root.
  Paths now follow the public layout (`data/`, `runs/`, `results/`); no
  machine-specific absolute path remains.
* Machine-specific cache setup (`HF_HOME`, `HF_HUB_OFFLINE`, `HF_ENDPOINT`,
  `TORCH_HOME`) was removed from `train.py`, `eval_timm_run.py` and
  `export_baseline_preds.py`.  Caches therefore use the standard per-user
  locations and a fresh environment can download a backbone when needed.
* CUDA guards were added only where a CPU smoke test needs them:
  `torch.amp.autocast("cuda", enabled=...)` follows the actual device,
  `GradScaler` is disabled on CPU, and several evaluation scripts fall back to
  CPU when CUDA is unavailable.  `train_stage4.py` gained `--random-init` and a
  CPU warning path for the synthetic walk-through; the default still trains
  with pretrained DINOv2 and requires CUDA (and the VRAM gate) as before.
* Output directory names were remapped in analysis scripts:
  `experiments/data_audit` → `data/`, `experiments/ablation|baselines|controls|stage4`
  → `runs/...`, `experiments/stats` → `results/stats/`, and prediction files
  were renamed to `results/preds/<key>.npz`.  `stats/verify_results.py` accepts
  the release metric prefixes (`dinov2_linear`, `dinov2_full`).
* `figures/figures_stage4.py`: the confusion-matrix panel reads released
  `results/metrics/*.metrics.json` by default (same numbers as the original
  run directories) and accepts `--fig3-a`/`--fig3-b` for other metric files.
  The t-SNE perplexity is `min(30, n_test - 1)` so the synthetic 14-image test
  split also runs; for the 814-image test set it remains 30.  `--frozen-random`
  exists only for the CPU smoke test.  Sample selection for the attention
  figure fills missing categories only when a small test set cannot supply all
  six; on the full test set the original selection is unchanged.
* `figures/figures_stage8.py`: the training-curve panel falls back to the
  shipped `results/logs/*.train_log.csv` when run directories are absent; the
  supplementary confusion grid reads the shipped metric JSONs; a LaTeX escape
  warning in the annotation string was corrected without changing its output.
* `figures/draw_fig1_svg.py`: Arial paths were replaced by a font search
  (Arial, Liberation Sans, DejaVu Sans; override with `MGL_FONT_REGULAR` /
  `MGL_FONT_BOLD`).
* `src/dataset.py`: its `__main__` self-test reads `data/{train,val}.csv`
  instead of the old `data/processed/` path.
* `audit/build_manifest.py`: added `--expected-count` (default 5,642) so the
  same code can audit the 70-image synthetic corpus without changing the
  production assertion.

## 4. Fixed-seed and output consistency checks

* Released prediction arrays were copied without modification; for each of the
  15 runs the release file equals the source `test_preds.npz` (arrays
  `preds`, `targets`, `filepaths`) and its SHA-256 is recorded in
  `results/preds/index.csv`.
* `python stats/verify_results.py` recomputes the reported tables from these
  files and passes 221 checks (tolerance 0.0005).
* `stats/cluster_bootstrap.py --n-boot 2000` reproduces
  `results/stats/cluster_bootstrap.json` exactly (identical JSON values).
* `stats/aggregate_stage4.py` reproduces `results/stats/stage4_summary.json`
  exactly.
* `stats/stats_stage3.py` reproduces all counts, deltas and confidence
  intervals; `p_value` differs by at most ~3e-16 in this environment because a
  different SciPy build was used for the test run (same test statistic and same
  significance decisions).
* The synthetic walk-through was run end-to-end with `--seed 42`; its audit
  output, one-epoch training metadata, evaluation outputs and three figures are
  recorded in `docs/TUTORIAL.md`.
* A fresh GPU retraining run was not performed for this release, so bit-for-bit
  equality of newly trained weights was not tested.  The portability edits are
  path/CLI/device plumbing only and are listed above for inspection.
