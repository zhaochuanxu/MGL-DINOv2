# Script user guide

All commands are run from the repository root.  The project root defaults to
the repository; override it with `MGL_PROJECT_ROOT` (absolute, or relative to
the repository root) or by editing `configs/release.yaml`.  In PowerShell set
`$env:MGL_PROJECT_ROOT = "examples/dummy"`; in bash use
`MGL_PROJECT_ROOT=examples/dummy python ...`.

Paths in this guide are relative to the project root.  The default model
`pretrained=True` paths download timm backbones on first use unless a cache is
already populated.

## Data and environment

| Script | Inputs | Outputs / behaviour | Main options | Common errors |
|---|---|---|---|---|
| `audit/build_manifest.py` | Minet v2 layout under `data/raw/minet_v2/Minet 5640 Images/<class>/`; existing `data/phash_uint64.npy` is reused when its length matches | Converts `.gif` in place to `.png`; computes 8×8 pHash; removes whole cross-class near-duplicate components; writes `data/{train,val,test}.csv` (70/15/15 stratified group split, seed 42), `audit_summary.json`, `class_counts.csv`, `near_dup_groups.csv`, `cross_class_groups.csv`, `cross_class_duplicates.csv`, `phash_uint64.npy` | `--expected-count N` (default 5642); requires `imagehash`, Pillow, numpy, pandas | `AssertionError: expected N images` → wrong image tree or pass the real count; `FileNotFoundError .../<class>` → class directory missing; `ModuleNotFoundError: imagehash` → install requirements. **Overwrites `data/*.csv`**; run on a copy to preserve the shipped split. |
| `audit/audit_sensitivity.py` | `data/phash_uint64.npy` and raw images under `data/raw/...` | `--phash`: writes `data/phash_threshold_sensitivity.{csv,json}` and prints component counts at Hamming thresholds 0/2/4/6. `--dino`: extracts frozen DINOv2 CLS features from the chosen split and writes `data/dino_cross_group_similarity_<split>.json` | `--phash`, `--dino`, `--split test|val|train|full`, `--batch 32` | `FileNotFoundError` missing hashes/images; `RuntimeError`/network error on first DINOv2 download; long runtime for `--split full`. |
| `src/prepare_cache.py` | `data/{train,val,test}.csv` and raw images | Writes optional resized JPEG cache to `data/img256/<same relative path>.jpg` using up to four threads; prints new/skipped count and cache size | no CLI options | `FileNotFoundError` if images were not extracted under the exact relative paths; low disk space; cache is not redistributed. |
| `src/dataset.py` (run as `python src/dataset.py`) | one training and one validation batch from `data/{train,val}.csv` | Prints batch shape/dtype, labels and dataset sizes; useful smoke test | no CLI options | `FileNotFoundError` when images are absent and no `img256` cache exists; `ModuleNotFoundError: albumentations` → install requirements. |
| `src/config.py` | `configs/release.yaml` or `MGL_PROJECT_ROOT` | Resolves `PROJECT_ROOT`, creates `data/`, `runs/`, `runs/baselines/` on import. Imports have these directory-creation side effects. | environment variable `MGL_PROJECT_ROOT` | Unexpected paths → check the variable and `configs/release.yaml`; a relative value is resolved relative to the repository. |
| `stats/verify_results.py` | `data/*.csv`, `data/audit_summary.json`, `data/phash_threshold_sensitivity.csv`, `results/preds/*.npz`, `results/metrics/*.json`, `results/stats/*.json` | Recomputes Tables 1–7 from predictions; prints 221 OK checks and `[PASS]`, exits 2 and prints `[MISMATCH WARNING]` on any deviation > 0.0005 | `--root <repo>` (default: repository) | Missing/misnamed files; `KeyError` if a prediction file was replaced; SciPy is optional (pure-Python fallback for McNemar). |

## Training and evaluation

| Script | Inputs | Outputs / behaviour | Main options | Common errors |
|---|---|---|---|---|
| `src/train.py` | split CSVs + images; pretrained timm backbone | Trains ResNet-50 or frozen DINOv2 linear probe; saves `runs/baselines/<run-name>/{metrics_test.json,train_meta.json,best.pt}` and logs | `--model resnet50|dinov2_vitb14_linear` (required), `--epochs 25`, `--lr`, `--linear-probe`, `--seed`, `--run-name`, `--workers 4`, `--min-free-gb 6` | `[ABORT] CUDA not available` (exit 2); `[PAUSED] free VRAM ...` (exit 3) → free GPU or lower threshold; backbone download failure. |
| `src/train_stage3.py` | split CSVs + images | Full fine-tunes ConvNeXt-Tiny, Swin-Tiny, DenseNet-201 and ablations E1/E2/E3; outputs under `runs/baselines/<run-name>` or `runs/ablation/<run-name>` | `--model convnext_tiny|swin_tiny|densenet201|E1_dinov2_lora|E2_dinov2_lora_mgl|E3_mgl_dinov2_full` (required), `--epochs`, `--batch-size`, `--workers 0`, `--patience 7`, `--seed`, `--run-name`, `--min-free-gb` | CUDA gates as above; missing images; `--run-name` must match the names expected by `aggregate_stage4.py` for multi-seed tables (e.g. `convnext_tiny_s100`). |
| `src/train_stage4.py` | split CSVs + images; pretrained DINOv2 ViT-B/14 | Trains MGL-DINOv2-Stable (LoRA + EMA, label smoothing); writes `runs/stage4/<run-name>/{best.pt,train_meta.json,train_log.csv}` | `--seed 42`, `--run-name mgl_stable_s42`, `--epochs 25`, `--patience 8`, `--batch-size 32`, `--workers 0`, `--min-free-gb 6`, `--random-init` | CUDA gate (exit 2/3); on OOM it retries with batch size 16 when the current batch is >16, otherwise raises; `--random-init` gives a synthetic/CPU smoke model only. |
| `src/train_stage4_linear_ablation.py` | split CSVs + images | Trains LoRA + linear head for seeds 42/100/2024; writes `runs/stage4_linear_ablation/summary.json` and prints aggregate accuracy/macro-F1 | no CLI options; configuration is imported from `train_stage4.CFG` | Needs a GPU for practical runtime; downloads pretrained DINOv2; no per-image predictions are saved by design. |
| `src/train_control.py` | split CSVs + images; `--split-only` needs only `data/` | `--task random_split`: builds/uses random split and trains the Stable recipe; `--task full_ft`: full DINOv2 fine-tuning; writes `runs/controls/<run-name>/...` | `--task random_split|full_ft` (required), `--split-only`, `--seed`, `--epochs`, `--batch-size`, `--backbone-lr`, `--head-lr`, `--run-name`, `--min-free-gb 8` | `[ABORT] CUDA not available` for training; `--split-only` prints leakage statistics and exits before training. |
| `src/eval.py` | `runs/baselines/<run-name>/best.pt`, split CSV, images | Writes `metrics_test.json` and `confusion_matrix_test.png` into the run directory | `--run-name` (required), `--split test`, `--batch-size 32`, `--workers 4` | Missing checkpoint; `key`/state-dict load error if the run was trained with a different baseline implementation; missing images. |
| `src/eval_stage3.py` | `best.pt` under a run directory, `data/<split>.csv`, images | Writes `metrics_<out>.json`, `<out>_preds.npz`, `confusion_matrix_<out>.png` inside the run directory | `--run-dir` (required, relative to project root or absolute), `--split test`, `--csv`, `--out-name`, `--batch-size 32`, `--workers 0`, `--tag` | `FileNotFoundError` for checkpoint or CSV; `--run-dir runs/stage4/<name>` is resolved relative to the project root; checkpoint architecture must match `build_model`. |
| `src/eval_timm_run.py` | `runs/baselines/<run-name>/{best.pt,train_meta.json}`, images | Writes `metrics_test.json` and `test_preds.npz`; asserts recomputed metrics match existing metrics JSON when present | `--run-name` (required), `--split test`, `--batch-size`, `--workers 0` | Assertion error if predictions disagree with the saved metrics; missing baseline directory; timm model name unavailable. |
| `src/export_baseline_preds.py` | `runs/baselines/<run-name>/best.pt`; for the linear probe also `features.pt`; images | Re-runs the baseline inference path and writes `test_preds.npz` after asserting agreement with `metrics_test.json` | `--run-name resnet50|dinov2_vitb14_linear`, `--split test`, `--batch-size`, `--workers 0` | Missing feature cache for the linear probe; assertion mismatch; missing checkpoint. |

## Statistics and controls

| Script | Inputs | Outputs / behaviour | Main options | Common errors |
|---|---|---|---|---|
| `stats/aggregate_stage4.py` | `results/metrics/*.metrics.json` and `*.meta.json` for the six stage-4/ConvNeXt runs | Writes `results/stats/stage4_summary.json` and `results/stats/stage4_tables.md` (mean ± std, per-class mean ± std) | no CLI options | `FileNotFoundError`/`KeyError` if multi-seed metric prefixes are missing; the shipped `results/metrics` has all required files. |
| `stats/cluster_bootstrap.py` | `data/test.csv` and `results/preds/*.npz` | Paired group-level bootstrap (default 2,000 draws, seed 42); writes `results/stats/cluster_bootstrap.json` and prints pair CIs | `--n-boot 2000`, `--seed 42`, `--out PATH` | Missing group IDs or prediction keys; non-deterministic output only if `--seed` changes; slow if `--n-boot` is large. |
| `stats/stats_stage3.py` | `results/preds/*.npz` | McNemar tests and paired bootstrap intervals among ConvNeXt/Swin/E1/E2/E3; writes `results/stats/stage3_significance.json` | no CLI options | Missing prediction file; SciPy/scikit-learn missing; p-value last digits may differ with a different SciPy build. |
| `stats/eval_shortcut_occlusion.py` | `data/test.csv`, images, and the three stage-4 checkpoints at `runs/stage4/mgl_stable_s{42,100,2024}/best.pt` | Equal-area 20% occlusion experiments (fixed regions + 20 random rectangles per seed); writes `results/stats/occlusion_all_seeds.{json,csv}` and one montage PNG | `--seeds 42 100 2024`, `--out-dir results/stats`, `--batch-size`, `--workers 0` | `FileNotFoundError` when checkpoints are absent (weights are on request); OpenCV import missing; GPU memory; needs images in `data/raw/...`. |

## Figures

All figure scripts accept `--help`.  Output directory defaults to
`figures/output/`.

| Script | Inputs | Outputs / behaviour | Main options | Common errors |
|---|---|---|---|---|
| `figures/figures_stage4.py` | `data/test.csv` + images; shipped `results/metrics/*.json` for Fig. 5; checkpoint for attention/t-SNE | Writes `fig1_attention_maps.png`, `fig2_tsne_comparison.png`, `fig3_confusion_comparison.png`, `figure_notes.json` | `--ckpt PATH`; `--skip fig1,fig2,fig3`; `--fig3-a/--fig3-b` run dir or metrics JSON; `--fig3-a-name/--fig3-b-name` labels; `--frozen-random` (smoke test only) | Missing checkpoint for fig1/fig2; t-SNE needs enough test samples (the released 814 works; synthetic 14 works with adjusted perplexity); missing images; network error downloading frozen DINOv2 unless `--frozen-random` is used for a synthetic checkpoint. |
| `figures/figures_stage8.py` | audit tables/images (fig2), architecture constants (fig1), `results/logs` (fig3), `results/metrics` (fig6/S1), checkpoint + images + frozen backbone (fig4/fig5) | Writes `fig1_architecture.png`, `fig2_data_audit.png`, `fig3_training_curves.png`, `fig4_attention_maps.png`, `fig5_tsne_comparison.png`, `fig6_confusion_comparison.png`, `fig_s1_all_confusions.png` | `--only fig1,fig2,fig3,fig4,fig5,fig6,s1`; `--ckpt PATH` | `fig2` needs real Minet v2 images and completed audit tables; `fig4`/`fig5` need a checkpoint and (fig5) a frozen DINOv2 download; t-SNE with a tiny custom test split will raise a perplexity error; missing metrics/logs. |
| `figures/draw_fig1_svg.py` | standard library + Pillow; TrueType fonts | Writes an SVG architecture diagram (`--svg`, default `figures/output/fig1_architecture.svg`); `--check` audits label widths/overlaps and exits 1 on violation | `--svg PATH`, `--check` | No TrueType font found → text-width estimation fallback; invalid `--svg` directory permissions. |
| `examples/generate_dummy.py` | no input data | Writes 70 synthetic JPEGs (7 classes × 10) to `examples/dummy/data/raw/minet_v2/Minet 5640 Images/<class>/` | `--out`, `--per-class 10`, `--seed 42`, `--size 224` | Requires numpy and Pillow; existing files are overwritten. |
| `src/config.py`, `examples/generate_dummy.py` in the smoke flow | see `examples/TUTORIAL.md` | Audit (70 images), 1-epoch CPU training (`--random-init`), evaluation, figure generation | `--expected-count 70`; `--epochs 1 --batch-size 16 --workers 0 --min-free-gb 0 --random-init --run-name dummy` | `--batch-size`/`--epochs` are smoke-test values only; do not compare the resulting metrics with the manuscript. |

## Exit codes and general troubleshooting

* `train.py`, `train_stage3.py`, `train_control.py` and `train_stage4.py`
  exit with code 2 when CUDA is unavailable and code 3 when free VRAM is below
  `--min-free-gb`.  The CPU fallback is implemented only in the evaluation and
  figure scripts; use the synthetic walk-through for CPU smoke tests.
* `stats/verify_results.py` returns 2 on any verification mismatch; `figures/draw_fig1_svg.py --check` returns 1 on an SVG audit violation.
* `ModuleNotFoundError` for `imagehash`, `albumentations`, `timm`, `seaborn`,
  `cv2` or `safetensors` indicates an incomplete `pip install -r requirements.txt`.
* If images were downloaded to a different tree, set `MGL_PROJECT_ROOT` to a
  directory whose `data/raw/minet_v2/Minet 5640 Images/<class>/` layout matches
  the paths in the CSV files.  `data/` can be copied or symlinked there.
