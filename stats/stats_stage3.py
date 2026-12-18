"""Significance tests on the saved test predictions (n=814).

Consumes the ``test_preds.npz`` files written by eval_stage3.py:
  * McNemar test           - is the accuracy gap larger than paired noise?
  * paired bootstrap CI    - 95% CI for the macro-F1 difference

No retraining, no GPU. sklearn/scipy are fine here (evaluation process).
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLASSES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "results" / "preds"
OUT = ROOT / "results" / "stats" / "stage3_significance.json"
PATHS = {
    "convnext_tiny": PREDS / "convnext_tiny_s42.npz",
    "swin_tiny": PREDS / "swin_tiny_s42.npz",
    "E1_dinov2_lora": PREDS / "E1_s42.npz",
    "E2_dinov2_lora_mgl": PREDS / "E2_s42.npz",
    "E3_mgl_dinov2_full": PREDS / "E3_s42.npz",
}
PAIRS = [
    ("E1_dinov2_lora", "E2_dinov2_lora_mgl"),
    ("E2_dinov2_lora_mgl", "E3_mgl_dinov2_full"),
    ("E1_dinov2_lora", "E3_mgl_dinov2_full"),
    ("convnext_tiny", "E2_dinov2_lora_mgl"),
    ("convnext_tiny", "E3_mgl_dinov2_full"),
]


def mcnemar(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = binomtest(min(b, c), n, 0.5).pvalue
    return b, c, float(min(1.0, p))


def bootstrap_macro_f1_diff(y, pa, pb, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ya = y[idx]
        if len(np.unique(ya)) < 2:
            diffs[i] = 0.0
            continue
        fa = f1_score(ya, pa[idx], average="macro", zero_division=0)
        fb = f1_score(ya, pb[idx], average="macro", zero_division=0)
        diffs[i] = fa - fb                      # A minus B
    return np.percentile(diffs, [2.5, 97.5]), float(diffs.mean()), float(diffs.std())


def main():
    data = {}
    for name, p in PATHS.items():
        if not p.exists():
            print(f"[skip] {name}: {p} missing")
            continue
        z = np.load(p, allow_pickle=True)
        data[name] = {"preds": z["preds"], "targets": z["targets"], "probs": z["probs"]}

    ref = next(iter(data.values()))["targets"]
    for name, d in data.items():
        assert np.array_equal(d["targets"], ref), f"{name}: test order mismatch"
    print(f"[ok] {len(data)} runs aligned on the same {len(ref)} test samples\n")

    out = []
    print("=== McNemar (accuracy, paired) + bootstrap 95% CI of macro-F1 delta ===")
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        y = data[a]["targets"]
        pa, pb = data[a]["preds"], data[b]["preds"]
        n01, n10, p = mcnemar(y, pa, pb)
        (lo, hi), mean, sd = bootstrap_macro_f1_diff(y, pa, pb)
        fa = f1_score(y, pa, average="macro", zero_division=0)
        fb = f1_score(y, pb, average="macro", zero_division=0)
        verdict = "significant" if p < 0.05 else "not significant"
        print(f"\n{a}  vs  {b}")
        print(f"  macro-F1  {fa:.4f} vs {fb:.4f}   delta={fa-fb:+.4f}   "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  (sd={sd:.4f})")
        print(f"  McNemar   b={n01} c={n10}  p={p:.4f}  -> {verdict}")
        out.append({"a": a, "b": b, "macro_f1_a": fa, "macro_f1_b": fb,
                    "delta": fa - fb, "ci_low": float(lo), "ci_high": float(hi),
                    "b": n01, "c": n10, "p_value": p, "significant": bool(p < 0.05)})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[saved] {OUT}")

    # per-class F1 standard error, to show muscovite is intrinsically unstable
    print("\n=== per-class F1 with 95% bootstrap CI (E3) ===")
    d = data.get("E3_mgl_dinov2_full")
    if d:
        y, pr = d["targets"], d["preds"]
        rng = np.random.default_rng(0)
        n = len(y)
        boots = {c: [] for c in range(len(CLASSES))}
        for _ in range(1000):
            idx = rng.integers(0, n, n)
            ya = y[idx]
            if len(np.unique(ya)) < 2:
                continue
            f = f1_score(ya, pr[idx], average=None, labels=list(range(len(CLASSES))),
                         zero_division=0)
            for c in range(len(CLASSES)):
                boots[c].append(f[c])
        for c, name in enumerate(CLASSES):
            arr = np.array(boots[c])
            pt = f1_score(y, pr, average=None, labels=list(range(len(CLASSES))),
                          zero_division=0)[c]
            print(f"  {name:12s} F1={pt:.4f}  95% CI [{np.percentile(arr,2.5):.3f}, "
                  f"{np.percentile(arr,97.5):.3f}]")


if __name__ == "__main__":
    main()
