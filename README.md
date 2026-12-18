# MGL-DINOv2

Code and derived artefacts for the manuscript *MGL-DINOv2* (Computers &
Geosciences, under review), which audits near-duplicate leakage in Minet v2 and
benchmarks a parameter-efficient adaptation of a frozen DINOv2 ViT-B/14 for
seven-class mineral recognition.

This repository contains the data-audit scripts, the group-disjoint split and
derived tables, training/evaluation code, the 15 released `test_preds.npz`
files, the result tables, and figure-generation scripts.  It does not contain
the Minet v2 photographs or model checkpoints.

* Companion derived data-only package: `mgl-dinov2-data` (directory prepared
  alongside this repository; see also `docs/DATA_PACKAGE.md`)
* Companion manuscript: under review
* Licence: MIT (code and derived tables); Minet v2 images remain under CC BY 4.0

## Repository layout

```
mgl-dinov2/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── configs/
│   ├── release.yaml             # project-root configuration
│   └── runs/                    # per-run training metadata (15 JSON files)
├── src/                         # data, models, training and evaluation
├── audit/                       # pHash audit and sensitivity checks
├── stats/                       # verification, aggregation and significance scripts
├── figures/                     # publication-figure scripts
├── data/                        # split manifests and audit tables (no images)
├── results/
│   ├── preds/                   # 15 test_preds.npz + index.csv (SHA-256)
│   ├── metrics/                 # per-run metrics and metadata
│   ├── stats/                   # bootstrap, significance, occlusion, ablation summaries
│   ├── logs/                    # per-run training curves (train_log.csv)
│   ├── all_metrics.csv
│   └── RESULTS_SUMMARY.md
├── docs/
│   ├── USER_GUIDE.md            # script-by-script input/output/options/errors
│   ├── CODE_INVENTORY.md        # inclusion/exclusion list and dependency analysis
│   └── DATA_PACKAGE.md          # relationship to the derived data package
└── examples/
    ├── generate_dummy.py        # creates 70 synthetic images
    ├── TUTORIAL.md              # CPU walk-through: audit → train 1 epoch → eval → figures
    └── dummy/                   # synthetic images (smoke test only)
```

## Installation

The reported experiments used Python 3.10.20.  `requirements.txt` pins the
original package versions; `pip` may resolve equivalent patch builds for newer
Python versions.  Create a virtual environment and install:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a CPU-only machine, install the CPU wheel of the pinned Torch versions
first, then install the remaining requirements:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The original GPU environment used `torch 2.11.0+cu128`
(`torchvision 0.26.0+cu128`).  For GPU use, install the matching CUDA wheel
from <https://download.pytorch.org/whl/> before `pip install -r requirements.txt`.
No GPU is needed for `stats/verify_results.py` or the synthetic walk-through.

### Reported computational environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12 GB VRAM |
| CPU | Intel Core i3-10100 |
| RAM | 15.81 GB |
| OS | Windows 11 |
| Python | 3.10.20 |
| Torch / torchvision | 2.11.0+cu128 / 0.26.0 |
| timm | 1.0.31 |
| numpy / pandas / scipy / scikit-learn | 2.2.6 / 2.3.3 / 1.15.3 / 1.7.2 |
| imagehash / Pillow | 4.3.2 / 12.0.0 |
| matplotlib / seaborn / albumentations | 3.10.8 / 0.13.2 / 2.0.8 |

Most fine-tuning runs took about 10–20 min on this workstation at batch size
32.  The recorded wall-clock times in `configs/runs/*.json` range from 59 s
(frozen DINOv2 linear probe) to 27.6 min (25-epoch random-split control).
Re-running on different hardware will change timings and may produce
floating-point differences; the released predictions are the reference
artefacts.

## Data

Minet v2 is distributed on Kaggle under CC BY 4.0:

<https://www.kaggle.com/datasets/youcefattallah97/minerals-identification-classification>

Download and unpack it so that the seven class directories are under
`data/raw/minet_v2/`:

```
data/raw/minet_v2/
└── Minet 5640 Images/
    ├── biotite/
    ├── bornite/
    ├── chrysocolla/
    ├── malachite/
    ├── muscovite/
    ├── pyrite/
    └── quartz/
```

The manifests in `data/` use paths relative to the project root, e.g.
`data/raw/minet_v2/Minet 5640 Images/biotite/C1_01_00.jpeg`.  The original
images are not redistributed here; `data/` contains only derived CSV/JSON/NPY
tables and the split manifests.  The companion derived data-only package
(`mgl-dinov2-data`) contains the same manifests, pHash groups, audit tables
and MD5 checks.

## Quick verification (no images or weights required)

```bash
python stats/verify_results.py
```

This reads only `data/` and `results/` and recomputes Tables 1–7 from the
released prediction files.  The released run performs 221 checks with tolerance
0.0005 and reports `[PASS]`; no mismatch warnings are expected.

## Reproducing the tables

Run from the repository root.  Commands that train require Minet v2 images in
`data/raw/minet_v2/` and a CUDA GPU; they write to `runs/` and never overwrite
the released files in `results/`.

| Manuscript item | Command / artefact |
|---|---|
| Table 1 (composition) and Table 2 (audit statistics) | `python stats/verify_results.py` checks the shipped split/audit tables.  To rebuild the audit from raw images: see next subsection. |
| Table 3 (test comparison) and Table 4 (per-class F1) | `python stats/verify_results.py` (recomputes from `results/preds/*.npz`) |
| Table 5 (multi-seed mean ± std) and Table 6 (per-class mean ± std) | `python stats/verify_results.py`; `python stats/aggregate_stage4.py` regenerates `results/stats/stage4_summary.json` |
| Table 7 (paired tests and cluster bootstrap) | `python stats/verify_results.py`; `python stats/cluster_bootstrap.py --n-boot 2000` regenerates `results/stats/cluster_bootstrap.json`; `python stats/stats_stage3.py` regenerates the stage-3 McNemar/bootstrap file |
| Leakage control (group vs random split) | `python stats/verify_results.py`; retrain with `python src/train_control.py --task random_split` and `python src/train_control.py --task full_ft` |

### Rebuilding the audit from raw images

`audit/build_manifest.py` recomputes perceptual hashes, removes whole
cross-class duplicate components, and writes `data/{train,val,test}.csv` plus
the audit tables.  It overwrites files in `data/`; work on a copy if the
released manifests must stay unchanged.

```bash
# Needs Minet v2 images under data/raw/minet_v2/
python audit/build_manifest.py
python audit/audit_sensitivity.py --phash
python audit/audit_sensitivity.py --dino --split test   # downloads frozen DINOv2 if not cached
python src/prepare_cache.py                              # optional 256-px JPEG cache
```

## Reproducing the training runs

Each training script writes its run directory under `runs/`.  The released
metadata in `configs/runs/<run_name>.json` records the hyper-parameters and
wall-clock time of each published run.

```bash
# ResNet-50 and frozen DINOv2 linear probe
python src/train.py --model resnet50 --epochs 25 --lr 1e-4
python src/train.py --model dinov2_vitb14_linear --epochs 20 --lr 1e-3 --linear-probe

# ConvNeXt-Tiny, Swin-Tiny, DenseNet-201, E1/E2/E3
python src/train_stage3.py --model convnext_tiny
python src/train_stage3.py --model swin_tiny
python src/train_stage3.py --model densenet201
python src/train_stage3.py --model E1_dinov2_lora
python src/train_stage3.py --model E2_dinov2_lora_mgl
python src/train_stage3.py --model E3_mgl_dinov2_full

# MGL-DINOv2-Stable (three seeds) and the multi-seed ConvNeXt-Tiny runs
python src/train_stage4.py --seed 42 --run-name mgl_stable_s42
python src/train_stage4.py --seed 100 --run-name mgl_stable_s100
python src/train_stage4.py --seed 2024 --run-name mgl_stable_s2024
python src/train_stage3.py --model convnext_tiny --seed 100 --run-name convnext_tiny_s100
python src/train_stage3.py --model convnext_tiny --seed 2024 --run-name convnext_tiny_s2024

# Stage-8 controls and LoRA + linear-head ablation
python src/train_control.py --task random_split
python src/train_control.py --task full_ft
python src/train_stage4_linear_ablation.py
```

Evaluation and prediction export:

```bash
python src/eval_stage3.py --run-dir runs/stage4/mgl_stable_s42 --split test
python src/eval.py --run-name resnet50
python src/eval.py --run-name dinov2_vitb14_linear
python src/eval_timm_run.py --run-name densenet201
python src/export_baseline_preds.py --run-name resnet50
python src/export_baseline_preds.py --run-name dinov2_vitb14_linear
```

## Reproducing the figures

Outputs are written to `figures/output/` (ignored by Git).  Figures that need
model weights require the checkpoint; weights are available from the
corresponding author on request.  Figures 1, 2, 4, 5 and S1 can be regenerated
from the released data, logs and metrics without weights.

| Manuscript figure | Output file | Command | Prerequisite |
|---|---|---|---|
| Fig. 1 leakage audit | `fig2_data_audit.png` | `python figures/figures_stage8.py --only fig2` | Minet v2 images + audit outputs in `data/` |
| Fig. 2 architecture | `fig1_architecture.png` | `python figures/figures_stage8.py --only fig1` | none |
| Fig. 2 vector variant | `fig1_architecture.svg` | `python figures/draw_fig1_svg.py` | a TrueType font (auto-detected; override with `MGL_FONT_REGULAR` / `MGL_FONT_BOLD`) |
| Fig. 3 attention maps | `fig4_attention_maps.png` | `python figures/figures_stage8.py --only fig4 --ckpt runs/stage4/mgl_stable_s42/best.pt` | checkpoint + Minet v2 images |
| Fig. 4 training curves | `fig3_training_curves.png` | `python figures/figures_stage8.py --only fig3` | none (uses `results/logs/`) |
| Fig. 5 confusion matrices | `fig6_confusion_comparison.png` | `python figures/figures_stage8.py --only fig6` | none (uses `results/metrics/`) |
| Fig. 6 t-SNE comparison | `fig5_tsne_comparison.png` | `python figures/figures_stage8.py --only fig5 --ckpt runs/stage4/mgl_stable_s42/best.pt` | checkpoint + Minet v2 images + frozen DINOv2 backbone |
| Fig. S1 all confusions | `fig_s1_all_confusions.png` | `python figures/figures_stage8.py --only s1` | none (uses `results/metrics/`) |

`python figures/figures_stage4.py --skip fig1,fig2` redraws the confusion
panels directly from the shipped metrics; `--skip fig2,fig3` redraws the
attention figure for a supplied checkpoint.  Use `figures/output/` as the
provenance copy of the generated figures; the submitted vector/PNG files are
those referenced in the manuscript.

## Synthetic CPU walk-through

A 70-image synthetic corpus is provided under `examples/dummy/` for checking
the complete pipeline on a CPU in a few minutes.  It is not mineral data and
its scores are not scientifically meaningful.  See `examples/TUTORIAL.md`:

```bash
python examples/generate_dummy.py          # already shipped; regenerates the 70 images
MGL_PROJECT_ROOT=examples/dummy python audit/build_manifest.py --expected-count 70
MGL_PROJECT_ROOT=examples/dummy python src/train_stage4.py --epochs 1 --batch-size 16 \
    --workers 0 --min-free-gb 0 --random-init --run-name dummy
MGL_PROJECT_ROOT=examples/dummy python src/eval_stage3.py --run-dir runs/stage4/dummy
MGL_PROJECT_ROOT=examples/dummy python figures/figures_stage4.py \
    --ckpt "$PWD/examples/dummy/runs/stage4/dummy/best.pt" --frozen-random \
    --fig3-a "$PWD/examples/dummy/runs/stage4/dummy/metrics_test.json" \
    --fig3-b "$PWD/examples/dummy/runs/stage4/dummy/metrics_test.json"
```

On Windows, set `MGL_PROJECT_ROOT=examples\dummy` and use `.venv\Scripts\python.exe`;
an absolute checkpoint path is the simplest cross-shell choice.

## Known limitations

* **Model weights are not public.**  They are available from the
  corresponding author on request, consistent with the manuscript's Code
  availability statement.  The training/evaluation scripts and checkpoint
  SHA-256 hashes (`results/checkpoints_sha256.csv`) are provided, but Figs. 3
  and 6 require the checkpoint to re-run inference.  `eval_shortcut_occlusion.py`
  also expects the three stage-4 checkpoints.
* **LoRA + linear-head control has aggregate metrics only.**  Its three-seed
  results (accuracy and macro-F1) are in
  `results/stats/linear_ablation_summary.json`; no per-image predictions were
  saved, so it cannot be included in McNemar tests or per-image comparisons.
* **t-SNE scatter coordinates (Fig. 6 in the submitted manuscript; `fig:tsne`,
  plotted as `fig5_tsne_comparison.png`) are from the original run.**  Only
  titles, labels and palette were adjusted in the later redraw.  Re-running
  `figures/figures_stage8.py --only fig5` performs a new t-SNE and may not
  reproduce the exact point coordinates bit-for-bit.
* **ResNet-50 and DINOv2-Linear parameter counts are not in the original
  metadata.**  Their accuracy/F1 values are recomputed and verified, but
  `total_params`/`trainable_params` for these two rows are blank in
  `results/all_metrics.csv` and are not re-derived by `stats/verify_results.py`.
  The values remain as tabulated in the manuscript.
* **Minet v2 images are not redistributed.**  Figure 1 and the attention/t-SNE
  panels need the original photographs downloaded from Kaggle.  The audit
  tables in `data/` were built from the original corpus; the data package does
  not re-host images or cached image folders.  Some archived audit JSON files
  (`md5_cross_class_summary.json`, `md5_full_corpus_audit.json`) retain
  project-relative references (e.g. `experiments/...`, `paper_audit/...`) to
  source files and montage PNGs that are not part of the release; they are
  provenance metadata only.
* **Checkpoint hashes use the original project-relative paths.**
  `results/checkpoints_sha256.csv` lists `experiments/.../best.pt` because the
  hashes were taken before the directory layout was reorganised; the
  corresponding release run names are in `results/preds/index.csv` and
  `configs/runs/`.
* **Original run `p`-values in `stage3_significance.json`** were computed with
  SciPy 1.15.3.  Re-running `stats/stats_stage3.py` with another SciPy build
  can differ in the last few floating-point digits; test statistics, counts and
  significance decisions are unchanged.
* **The synthetic corpus is only a smoke test.**  `--random-init` in
  `train_stage4.py` and `--frozen-random` in `figures_stage4.py` are provided
  for CPU runs without downloading DINOv2 weights; they must not be used for
  reported results.
* **Single working station and single dataset.**  Timings refer to the RTX
  3060 workstation described above; no multi-GPU or multi-node timings were
  measured.

## Citation

Until the manuscript is published, cite the manuscript and this release.  Fill
the placeholders in `CITATION.cff` and cite:

```text
MGL-DINOv2: leakage-audited mineral recognition on
Minet v2 (Version 1.0.0) [Computer software]. [REPOSITORY URL]
```

The companion derived data-only package (`mgl-dinov2-data`) should be cited
together with this repository and the manuscript.  Minet v2 itself must be
cited to its Kaggle record and is licensed CC BY 4.0.
