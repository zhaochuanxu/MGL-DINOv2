"""Cluster (group-level) paired bootstrap for the leak-audited test set.

The original intervals in the manuscript resampled the 814 test *images*
independently.  Images that descend from the same physical specimen share a
`group_id`, so that resampling scheme understates the variance: it treats 814
correlated images as 814 independent observations.  This script redoes the
same paired bootstrap with the **group** as the sampling unit -- whole
components are drawn with replacement, which is the standard cluster
bootstrap for clustered data (Field & Welsh, 2007).

Usage
-----
python stats/cluster_bootstrap.py --n-boot 2000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "test.csv"
PREDS = ROOT / "results" / "preds"

RUNS = {
    "MGL s42": PREDS / "mgl_stable_s42.npz",
    "MGL s100": PREDS / "mgl_stable_s100.npz",
    "MGL s2024": PREDS / "mgl_stable_s2024.npz",
    "ConvNeXt s42": PREDS / "convnext_tiny_s42.npz",
    "ConvNeXt s100": PREDS / "convnext_tiny_s100.npz",
    "ConvNeXt s2024": PREDS / "convnext_tiny_s2024.npz",
    "DINOv2 full s42": PREDS / "dinov2_full_s42.npz",
    "E1": PREDS / "E1_s42.npz",
    "E2": PREDS / "E2_s42.npz",
    "E3": PREDS / "E3_s42.npz",
    "DenseNet-201": PREDS / "densenet201_s42.npz",
}

PAIRS = [
    ("MGL s42", "ConvNeXt s42"),
    ("MGL s100", "ConvNeXt s100"),
    ("MGL s2024", "ConvNeXt s2024"),
    ("MGL s42", "DINOv2 full s42"),
    ("E2", "E1"),
    ("E3", "E2"),
    ("E2", "ConvNeXt s42"),
    ("E2", "DenseNet-201"),
]

K = 7


def macro_f1(targets: np.ndarray, preds: np.ndarray, k: int = K) -> float:
    """Macro-F1 with numpy only (no sklearn in this process)."""
    f1s = []
    for c in range(k):
        tp = int(np.sum((preds == c) & (targets == c)))
        fp = int(np.sum((preds == c) & (targets != c)))
        fn = int(np.sum((preds != c) & (targets == c)))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def accuracy(targets: np.ndarray, preds: np.ndarray) -> float:
    return float(np.mean(targets == preds))


def load_run(path: Path, groups_by_fp: dict[str, int]):
    z = np.load(path, allow_pickle=True)
    fps = [str(p) for p in z["filepaths"]]
    missing = [f for f in fps if f not in groups_by_fp]
    if missing:
        raise SystemExit(f"{len(missing)} test files of {path.name} lack a group id")
    gid = np.array([groups_by_fp[f] for f in fps], dtype=np.int64)
    return z["preds"].astype(np.int64), z["targets"].astype(np.int64), gid, fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results" / "stats" / "cluster_bootstrap.json"))
    args = ap.parse_args()

    df = pd.read_csv(TEST_CSV)
    groups_by_fp = dict(zip(df["filepath"].astype(str), df["group_id"].astype(int)))
    n_img = len(df)
    uniq = np.sort(df["group_id"].unique())
    n_grp = len(uniq)
    sizes = df.groupby("group_id").size()
    print(f"[data] test images={n_img}  unique group_id={n_grp}  "
          f"mean group size={sizes.mean():.2f}  max={sizes.max()}")

    # ---- group -> image index ------------------------------------------------
    gmap = {g: i for i, g in enumerate(uniq)}
    loaded = {}
    for name, path in RUNS.items():
        preds, targets, gid, fps = load_run(path, groups_by_fp)
        loaded[name] = (preds, targets, np.array([gmap[g] for g in gid]), fps)

    ref_fps = loaded["MGL s42"][3]
    for name, (_, _, _, fps) in loaded.items():
        if fps != ref_fps:
            raise SystemExit(f"{name} is not aligned with the reference ordering")

    idx_by_group = [np.where(loaded["MGL s42"][2] == i)[0] for i in range(n_grp)]

    rng = np.random.default_rng(args.seed)
    draws = [rng.integers(0, n_grp, size=n_grp) for _ in range(args.n_boot)]

    results = []
    for a, b in PAIRS:
        pa, ta, _, _ = loaded[a]
        pb, _, _, _ = loaded[b]
        if not np.array_equal(ta, loaded[b][1]):
            raise SystemExit(f"target mismatch between {a} and {b}")
        d_acc = accuracy(ta, pa) - accuracy(ta, pb)
        d_f1 = macro_f1(ta, pa) - macro_f1(ta, pb)

        boot = np.empty(args.n_boot, dtype=np.float64)
        boot_acc = np.empty(args.n_boot, dtype=np.float64)
        for i, draw in enumerate(draws):
            idx = np.concatenate([idx_by_group[g] for g in draw])
            t, xa, xb = ta[idx], pa[idx], pb[idx]
            boot[i] = macro_f1(t, xa) - macro_f1(t, xb)
            boot_acc[i] = accuracy(t, xa) - accuracy(t, xb)

        lo, hi = np.percentile(boot, [2.5, 97.5])
        lo_a, hi_a = np.percentile(boot_acc, [2.5, 97.5])
        rec = {
            "model_a": a,
            "model_b": b,
            "delta_macro_f1": round(float(d_f1), 4),
            "ci95_cluster_macro_f1": [round(float(lo), 4), round(float(hi), 4)],
            "delta_accuracy": round(float(d_acc), 4),
            "ci95_cluster_accuracy": [round(float(lo_a), 4), round(float(hi_a), 4)],
            "ci_width_macro_f1": round(float(hi - lo), 4),
            "excludes_zero": bool(lo > 0 or hi < 0),
            "n_boot": args.n_boot,
            "n_groups": int(n_grp),
            "seed": args.seed,
        }
        results.append(rec)
        print(f"[pair] {a} - {b}: dF1={d_f1:+.4f} "
              f"CI[{lo:+.4f}, {hi:+.4f}] w={hi-lo:.4f} "
              f"| dAcc={d_acc:+.4f} CI[{lo_a:+.4f}, {hi_a:+.4f}]")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sampling_unit": "group_id",
        "n_test_images": int(n_img),
        "n_groups": int(n_grp),
        "mean_group_size": round(float(sizes.mean()), 3),
        "max_group_size": int(sizes.max()),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "pairs": results,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
