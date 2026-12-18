# Results summary

`python stats/verify_results.py` recomputes Tables 1–7 of the submitted
manuscript from the files in this repository (no images or model weights
needed).  It runs 221 checks with tolerance 0.0005 and reports `[PASS]`.

| Item | Status |
|---|---|
| Checks run | 221 |
| Tolerance | 0.0005 |
| Mismatch warnings | 0 (in the test run) |
| Group leakage across splits | 0 groups |
| Recomputed from | 15 `results/preds/*.npz`, `data/*.csv`, `results/metrics/*.json`, `results/stats/*.json` |

## Table 1/2 – dataset audit

| Split | Images |
|---|---:|
| train | 3789 |
| val | 816 |
| test | 814 |
| **Total** | **5419** |

pHash (64-bit, Hamming ≤ 4): 11,799 near-duplicate pairs; 2,056 components
retained (777 multi-image, 4,140 images = 76.4%); 25 cross-label components
(223 images) removed.

## Table 3 – nine single-seed models (seed 42, 814-image test set)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Best epoch |
|---|---:|---:|---:|---:|
| ResNet-50 | 0.7371 | 0.7063 | 0.7376 | 7 |
| DINOv2 ViT-B/14 (linear) | 0.7383 | 0.7002 | 0.7341 | 17 |
| DINOv2 ViT-B/14 (full FT) | 0.7961 | 0.7814 | 0.8065 | 6 |
| ConvNeXt-Tiny | 0.7678 | 0.7578 | 0.7669 | 13 |
| Swin-Tiny | 0.7654 | 0.7463 | 0.7646 | 8 |
| DenseNet-201 | 0.7555 | 0.7284 | 0.7659 | 11 |
| E1: LoRA + linear | 0.7813 | 0.7416 | 0.7890 | 2 |
| E2: LoRA + MGL | 0.7826 | 0.7535 | 0.7899 | 3 |
| E3: + logit-adjusted CE | 0.7776 | 0.7486 | 0.7847 | 2 |

Parameter counts for the seven models that recorded them, and all accuracy/F1
values and epochs, are recomputed by `verify_results.py`.  ResNet-50 and
DINOv2-Linear original metadata lack `total_params`/`trainable_params`; their
parameter counts are not re-derived.

## Table 4 – per-class F1 (seed 42)

| Model | Biotite | Bornite | Chrysocolla | Malachite | Muscovite | Pyrite | Quartz |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0.7402 | 0.6080 | 0.8519 | 0.8138 | 0.4423 | 0.8274 | 0.6606 |
| DINOv2 ViT-B/14 (linear) | 0.7885 | 0.6829 | 0.5714 | 0.7815 | 0.5455 | 0.8300 | 0.7020 |
| DINOv2 ViT-B/14 (full FT) | 0.8000 | 0.8943 | 0.8193 | 0.9028 | 0.4503 | 0.9216 | 0.6817 |
| ConvNeXt-Tiny | 0.7729 | 0.7805 | 0.8503 | 0.8361 | 0.5833 | 0.8323 | 0.6490 |
| Swin-Tiny | 0.8261 | 0.7152 | 0.7429 | 0.8296 | 0.6170 | 0.8134 | 0.6799 |
| DenseNet-201 | 0.8271 | 0.5988 | 0.7901 | 0.8214 | 0.5082 | 0.8000 | 0.7532 |
| E1: LoRA + linear | 0.7285 | 0.6723 | 0.7799 | 0.9226 | 0.4219 | 0.8734 | 0.7925 |
| E2: LoRA + MGL | 0.7790 | 0.7156 | 0.7407 | 0.8561 | 0.5224 | 0.8903 | 0.7701 |
| E3: + logit-adjusted CE | 0.6953 | 0.7353 | 0.8293 | 0.8754 | 0.4380 | 0.9097 | 0.7571 |

## Table 5 – three seeds, mean ± std

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| ConvNeXt-Tiny | 0.7563 ± 0.0209 | 0.7415 ± 0.0227 | 0.7609 ± 0.0177 |
| MGL-DINOv2-Stable | 0.8161 ± 0.0185 | 0.7895 ± 0.0256 | 0.8175 ± 0.0156 |
| Paired Δ (ours − ConvNeXt) | +0.0598 ± 0.0386 | +0.0480 ± 0.0481 | +0.0566 ± 0.0333 |

## Table 6 – per-class F1, three-seed mean ± std

| Model | Biotite | Bornite | Chrysocolla | Malachite | Muscovite | Pyrite | Quartz |
|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 0.767±0.042 | 0.749±0.029 | 0.818±0.037 | 0.849±0.046 | 0.516±0.068 | 0.838±0.010 | 0.654±0.051 |
| MGL-DINOv2-Stable | 0.813±0.020 | 0.781±0.016 | 0.808±0.062 | 0.875±0.009 | 0.573±0.115 | 0.873±0.028 | 0.804±0.037 |

## Table 7 – paired tests vs ConvNeXt-Tiny (per seed)

| Seed | McNemar W/L | p (exact) | ΔAccuracy | ΔMacro-F1 | 95% CI ΔMacro-F1 (306 groups) |
|---:|---:|---:|---:|---:|---|
| 42 | 93/55 | 0.0022 | +0.0467 | +0.0175 | [−0.0533, +0.0900] |
| 100 | 80/56 | 0.0482 | +0.0295 | +0.0230 | [−0.0404, +0.0847] |
| 2024 | 128/44 | <1e-4 | +0.1032 | +0.1035 | [+0.0286, +0.1728] |

The 2,000-resample cluster bootstrap was rerun independently with
`stats/cluster_bootstrap.py`; its output matched `stats/cluster_bootstrap.json`
exactly.

## Leakage control

| Split | Accuracy | Macro-F1 |
|---|---:|---:|
| Group (audited) | 0.8145 | 0.7753 |
| Random (leaky) | 0.9447 | 0.9234 |
| **Delta** | **+0.1302** | **+0.1481** |

The random split places a near-duplicate of 603/814 = 74.1% of test images in
training.

## Files and scope notes

* `all_metrics.csv`: one row per model/seed with aggregate and per-class
  metrics; parameter-count columns are blank for ResNet-50 and DINOv2-Linear.
* `checkpoints_sha256.csv`: hashes of the 16 unpublished `.pt` files recorded
  under the original project-relative paths (weights themselves are not
  distributed).
* `preds/index.csv`: release filename, source run name, test size (814) and
  SHA-256 of each `test_preds.npz`.
* No raw Kaggle images and no 256-px JPEG cache are present in this repository.
