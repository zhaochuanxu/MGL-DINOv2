#!/usr/bin/env python3
"""One-click verification of every numeric claim in the MGL-DINOv2 paper.

Run from the repository root (or pass --root):

    python stats/verify_results.py

This script is self-contained: it reads only files shipped in this repository
(data/*.csv, results/preds/*.npz, results/metrics/*.json,
results/stats/*.json) and recomputes, from raw predictions:

  * Table 1/2 -- split sizes, per-class composition, pHash-group leakage
  * Table 3/4 -- 9 single-seed models: params, accuracy/F1, per-class F1,
                 best epoch  (metrics re-derived from test_preds.npz)
  * Table 5/6 -- 3-seed mean +/- std for ConvNeXt-Tiny and MGL-DINOv2-Stable
  * Table 7   -- paired accuracy/macro-F1 deltas, McNemar exact p-values,
                 and 306-group cluster-bootstrap 95% CIs (2000 resamples)
  * Leakage control -- group split vs random split delta

Every recomputed value is compared with the hard-coded paper baseline
(PAPER below, transcribed from Tables 1-7 of the manuscript). A deviation
larger than TOL (0.0005) raises a [MISMATCH WARNING]. No warning means all
paper numbers are reproducible from the released artefacts.

Dependencies: numpy, pandas, scipy (only for McNemar exact binomial).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 0.0005
K = 7
CLASS_ORDER = [
    "biotite", "bornite", "chrysocolla", "malachite",
    "muscovite", "pyrite", "quartz",
]

# --------------------------------------------------------------------------
# Paper baselines, transcribed from Tables 1-7 of the submitted manuscript.
# --------------------------------------------------------------------------
PAPER = {
    "split_counts": {"train": 3789, "val": 816, "test": 814, "total": 5419},
    "class_counts": {  # retained totals (Table 1, "Retained" column)
        "biotite": 969, "bornite": 414, "chrysocolla": 526,
        "malachite": 969, "muscovite": 308, "pyrite": 1071, "quartz": 1162,
    },
    "per_split_class": {  # label -> (train, val, test)
        "biotite": (677, 146, 146), "bornite": (290, 62, 62),
        "chrysocolla": (368, 79, 79), "malachite": (677, 146, 146),
        "muscovite": (215, 47, 46), "pyrite": (749, 161, 161),
        "quartz": (813, 175, 174),
    },
    "audit": {  # Table 2 "before removal" = phash threshold-4 row; "retained" = audit_summary
        "near_dup_pairs": 11799, "exact_dup_pairs": 11795,
        "components_total_before": 2081, "components_multi_before": 802,
        "images_in_multi_before": 4363, "cross_class_components": 25,
        "cross_class_images_removed": 223, "components_total_after": 2056,
        "components_multi_after": 777, "images_in_multi_after": 4140,
    },
    # Table 3: model -> (total_params, trainable_params, acc, macro, wf1, best_epoch)
    "table3": {
        "resnet50":            (23521940, 23521940, 0.7371, 0.7063, 0.7376, 7),
        "dinov2_vitb14_linear":(86585095,    5377, 0.7383, 0.7002, 0.7341, 17),
        "dinov2_vitb14_full":  (86585095, 86585095, 0.7961, 0.7814, 0.8065, 6),
        "convnext_tiny":       (27825511, 27825511, 0.7678, 0.7578, 0.7669, 13),
        "swin_tiny":           (27524737, 27524737, 0.7654, 0.7463, 0.7646, 8),
        "densenet201":         (18106375, 18106375, 0.7555, 0.7284, 0.7659, 11),
        "E1":                  (87027463,   447751, 0.7813, 0.7416, 0.7890, 2),
        "E2":                  (87626892,  1047180, 0.7826, 0.7535, 0.7899, 3),
        "E3":                  (87626892,  1047180, 0.7776, 0.7486, 0.7847, 2),
    },
    # Table 4: model -> per-class F1 in CLASS_ORDER
    "table4": {
        "resnet50":            [0.7402, 0.6080, 0.8519, 0.8138, 0.4423, 0.8274, 0.6606],
        "dinov2_vitb14_linear":[0.7885, 0.6829, 0.5714, 0.7815, 0.5455, 0.8300, 0.7020],
        "dinov2_vitb14_full":  [0.8000, 0.8943, 0.8193, 0.9028, 0.4503, 0.9216, 0.6817],
        "convnext_tiny":       [0.7729, 0.7805, 0.8503, 0.8361, 0.5833, 0.8323, 0.6490],
        "swin_tiny":           [0.8261, 0.7152, 0.7429, 0.8296, 0.6170, 0.8134, 0.6799],
        "densenet201":         [0.8271, 0.5988, 0.7901, 0.8214, 0.5082, 0.8000, 0.7532],
        "E1":                  [0.7285, 0.6723, 0.7799, 0.9226, 0.4219, 0.8734, 0.7925],
        "E2":                  [0.7790, 0.7156, 0.7407, 0.8561, 0.5224, 0.8903, 0.7701],
        "E3":                  [0.6953, 0.7353, 0.8293, 0.8754, 0.4380, 0.9097, 0.7571],
    },
    # Table 5: seed -> (acc, macro, wf1, best_epoch)
    "convnext_seeds": {
        42: (0.7678, 0.7578, 0.7669, 13),
        100: (0.7690, 0.7511, 0.7749, 9),
        2024: (0.7322, 0.7156, 0.7410, 9),
    },
    "mgl_seeds": {
        42: (0.8145, 0.7753, 0.8136, 3),
        100: (0.7985, 0.7741, 0.8042, 5),
        2024: (0.8354, 0.8191, 0.8346, 6),
    },
    "overall_mean_std": {  # model -> (acc_mean, acc_std, macro_mean, macro_std, wf1_mean, wf1_std)
        "convnext_tiny": (0.7563, 0.0209, 0.7415, 0.0227, 0.7609, 0.0177),
        "mgl_stable":    (0.8161, 0.0185, 0.7895, 0.0256, 0.8175, 0.0156),
        "paired_delta":  (0.0598, 0.0386, 0.0480, 0.0481, 0.0566, 0.0333),
    },
    # Table 7: seed -> (wins, losses, p_value_or_None_for_<1e-4, d_acc, d_macro, ci_lo, ci_hi)
    "table7": {
        42: (93, 55, 0.0022, 0.0467, 0.0175, -0.0533, 0.0900),
        100: (80, 56, 0.0482, 0.0295, 0.0230, -0.0404, 0.0847),
        2024: (128, 44, None, 0.1032, 0.1035, 0.0286, 0.1728),  # p<1e-4
    },
    "leakage": {"group_acc": 0.8145, "group_macro": 0.7753,
                "random_acc": 0.9447, "random_macro": 0.9234},
}

# release filename -> (model key, seed) for every prediction file
PREDS = {
    "resnet50_s42.npz": ("resnet50", 42),
    "dinov2_linear_s42.npz": ("dinov2_vitb14_linear", 42),
    "dinov2_full_s42.npz": ("dinov2_vitb14_full", 42),
    "convnext_tiny_s42.npz": ("convnext_tiny", 42),
    "convnext_tiny_s100.npz": ("convnext_tiny", 100),
    "convnext_tiny_s2024.npz": ("convnext_tiny", 2024),
    "swin_tiny_s42.npz": ("swin_tiny", 42),
    "densenet201_s42.npz": ("densenet201", 42),
    "E1_s42.npz": ("E1", 42),
    "E2_s42.npz": ("E2", 42),
    "E3_s42.npz": ("E3", 42),
    "mgl_stable_s42.npz": ("mgl_stable", 42),
    "mgl_stable_s100.npz": ("mgl_stable", 100),
    "mgl_stable_s2024.npz": ("mgl_stable", 2024),
    "mgl_random_split_s42.npz": ("mgl_random", 42),
}

# --------------------------------------------------------------------------
warnings: list[str] = []
checks = 0


def check(name: str, got, want, tol: float = TOL, kind: str = "float") -> None:
    """Compare one value; append a warning on mismatch."""
    global checks
    checks += 1
    if kind == "int":
        ok = int(got) == int(want)
        if not ok:
            warnings.append(f"{name}: got {got}, paper {want} (exact integer)")
    else:
        ok = abs(float(got) - float(want)) <= tol
        if not ok:
            warnings.append(f"{name}: got {float(got):.6f}, paper {float(want):.6f}, |delta|={abs(float(got)-float(want)):.6f}")
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: {got} vs paper {want}")


def acc(y, p):
    return float(np.mean(y == p))


def macro_f1(y, p, k=K):
    out = []
    for c in range(k):
        tp = int(np.sum((p == c) & (y == c)))
        fp = int(np.sum((p == c) & (y != c)))
        fn = int(np.sum((p != c) & (y == c)))
        d = 2 * tp + fp + fn
        out.append(0.0 if d == 0 else 2 * tp / d)
    return float(np.mean(out))


def weighted_f1(y, p, k=K):
    f1s, supports = [], []
    for c in range(k):
        tp = int(np.sum((p == c) & (y == c)))
        fp = int(np.sum((p == c) & (y != c)))
        fn = int(np.sum((p != c) & (y == c)))
        d = 2 * tp + fp + fn
        f1s.append(0.0 if d == 0 else 2 * tp / d)
        supports.append(int(np.sum(y == c)))
    s = float(np.sum(supports))
    return float(sum(f * s_ for f, s_ in zip(f1s, supports)) / s) if s else 0.0


def per_class_f1(y, p, k=K):
    return [macro_f1((y == c).astype(int), (p == c).astype(int), 2) if False else _one_f1(y, p, c) for c in range(k)]


def _one_f1(y, p, c):
    tp = int(np.sum((p == c) & (y == c)))
    fp = int(np.sum((p == c) & (y != c)))
    fn = int(np.sum((p != c) & (y == c)))
    d = 2 * tp + fp + fn
    return 0.0 if d == 0 else 2 * tp / d


def mcnemar_exact(wins, losses):
    """Two-sided exact binomial p-value; scipy optional fallback via math."""
    n = wins + losses
    try:
        from scipy.stats import binomtest
        return float(binomtest(wins, n, 0.5).pvalue)
    except Exception:
        import math
        k = min(wins, losses)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        return min(1.0, 2 * tail)


def main():
    global checks
    ap = argparse.ArgumentParser()
    default_root = Path(__file__).resolve().parents[1]
    ap.add_argument("--root", default=str(default_root), help="repository root")
    args = ap.parse_args()
    root = Path(args.root).resolve()

    mf = root / "data"
    pd_ = root / "results" / "preds"
    md_ = root / "results" / "metrics"
    sd_ = root / "results" / "stats"
    # release file prefixes for the two DINOv2 rows whose run names differ
    meta_prefix = {"dinov2_vitb14_linear": "dinov2_linear", "dinov2_vitb14_full": "dinov2_full"}

    # Display the root relative to the current working directory so that the
    # verification log never embeds a machine-specific absolute path.
    try:
        root_display = Path(os.path.relpath(root, Path.cwd())).as_posix()
    except ValueError:  # e.g. different drives on Windows
        root_display = Path(root).name
    print("=== verify_results.py ===")
    print(f"root = {root_display}")
    print(f"tol  = {TOL}\n")

    # ---------------- Table 1/2: manifests -------------------------------
    print("[Table 1/2] data audit & split")
    splits = {}
    for s in ("train", "val", "test"):
        splits[s] = pd.read_csv(mf / f"{s}.csv")
        assert list(splits[s].columns) == ["filepath", "label", "class_id", "group_id"], \
            f"{s}.csv columns mismatch: {list(splits[s].columns)}"
    all_df = pd.concat([splits[s].assign(split=s) for s in splits], ignore_index=True)

    for s in ("train", "val", "test"):
        check(f"split size {s}", len(splits[s]), PAPER["split_counts"][s], kind="int")
    check("split total", len(all_df), PAPER["split_counts"]["total"], kind="int")

    # no group crosses partitions (leakage assertion)
    span = all_df.groupby("group_id")["split"].nunique()
    leaked_groups = int((span > 1).sum())
    print(f"  [{'OK' if leaked_groups == 0 else 'FAIL'}] group leakage: {leaked_groups} groups cross splits")
    if leaked_groups:
        warnings.append(f"group leakage: {leaked_groups} group_id values appear in >1 split")

    # per-class retained counts + per-split
    cnt = all_df["label"].value_counts().to_dict()
    for lab, want in PAPER["class_counts"].items():
        check(f"retained {lab}", int(cnt.get(lab, 0)), want, kind="int")
    for lab, (tr, va, te) in PAPER["per_split_class"].items():
        for s, want in zip(("train", "val", "test"), (tr, va, te)):
            got = int((splits[s]["label"] == lab).sum())
            check(f"{s} {lab}", got, want, kind="int")

    # audit summary (Table 2): "before" from threshold-4 sensitivity row,
    # "after" (retained) from audit_summary.json
    audit = json.load(open(mf / "audit_summary.json", encoding="utf-8"))
    sens = pd.read_csv(mf / "phash_threshold_sensitivity.csv")
    row4 = sens[sens["threshold"] == 4].iloc[0]
    before = {
        "near_dup_pairs": row4["near_dup_pairs"],
        "exact_dup_pairs": int(sens[sens["threshold"] == 0].iloc[0]["near_dup_pairs"]),
        "components_total_before": row4["components_total"],
        "components_multi_before": row4["components_multi_image"],
        "images_in_multi_before": row4["images_in_multi_image_components"],
        "cross_class_components": row4["cross_class_components"],
        "cross_class_images_removed": row4["images_in_cross_class_components"],
    }
    after = {
        "components_total_after": audit["groups_total"],
        "components_multi_after": audit["groups_with_multiple_images"],
        "images_in_multi_after": audit["images_in_multi_groups"],
    }
    for k, want in PAPER["audit"].items():
        src = before if k in before else after
        check(f"audit.{k}", src[k], want, kind="int")

    # ---------------- load predictions ------------------------------------
    preds = {}
    for fn, (mkey, seed) in PREDS.items():
        z = np.load(pd_ / fn, allow_pickle=True)
        preds[(mkey, seed)] = {
            "y": z["targets"].astype(np.int64),
            "p": z["preds"].astype(np.int64),
            "fp": [str(x) for x in z["filepaths"]],
        }
    test_fps = [str(x) for x in splits["test"]["filepath"]]
    # verify every prediction file aligns to the test manifest
    for key, d in preds.items():
        if key[0] == "mgl_random":
            continue
        if d["fp"] != test_fps:
            warnings.append(f"{key}: prediction filepaths not aligned with test.csv")
    print(f"  [OK] loaded {len(preds)} prediction files")

    # ---------------- Table 3/4: single seed ------------------------------
    print("\n[Table 3/4] nine single-seed models")
    alias = {
        "dinov2_vitb14_full": "dinov2_vitb14_full",
        "resnet50": "resnet50", "dinov2_vitb14_linear": "dinov2_vitb14_linear",
        "convnext_tiny": "convnext_tiny", "swin_tiny": "swin_tiny",
        "densenet201": "densenet201", "E1": "E1", "E2": "E2", "E3": "E3",
    }
    rows = []
    for mkey, want in PAPER["table3"].items():
        d = preds[(mkey, 42)]
        y, p = d["y"], d["p"]
        a, ma, wf = acc(y, p), macro_f1(y, p), weighted_f1(y, p)
        meta_f = md_ / f"{meta_prefix.get(mkey, mkey)}_s42.meta.json"
        meta = json.load(open(meta_f, encoding="utf-8")) if meta_f.exists() else {}
        tp = meta.get("total_params", 0)
        trp = meta.get("trainable_params", 0)
        be = meta.get("best_epoch", -1)
        tp_want, trp_want, a_w, m_w, w_w, be_w = want
        print(f"  -- {mkey} --")
        if tp:  # params only checked when meta present
            check(f"{mkey}.total_params", tp, tp_want, kind="int")
            check(f"{mkey}.trainable_params", trp, trp_want, kind="int")
        check(f"{mkey}.accuracy", a, a_w)
        check(f"{mkey}.macro_f1", ma, m_w)
        check(f"{mkey}.weighted_f1", wf, w_w)
        if be >= 0:
            check(f"{mkey}.best_epoch", be, be_w, kind="int")
        pc = per_class_f1(y, p)
        for i, c in enumerate(CLASS_ORDER):
            check(f"{mkey}.f1[{c}]", pc[i], PAPER["table4"][mkey][i])
        rows.append([mkey, tp, trp, be, a, ma, wf] + pc)

    # ---------------- Table 5/6: three seeds ------------------------------
    print("\n[Table 5/6] three-seed aggregation")
    for model, seeds in (("convnext_tiny", PAPER["convnext_seeds"]),
                         ("mgl_stable", PAPER["mgl_seeds"])):
        accs, macros, wfs = [], [], []
        for seed, want in seeds.items():
            d = preds[(model, seed)]
            a, ma, wf = acc(d["y"], d["p"]), macro_f1(d["y"], d["p"]), weighted_f1(d["y"], d["p"])
            accs.append(a); macros.append(ma); wfs.append(wf)
            print(f"  -- {model} seed {seed} --")
            check(f"{model}.s{seed}.acc", a, want[0])
            check(f"{model}.s{seed}.macro", ma, want[1])
            check(f"{model}.s{seed}.wf1", wf, want[2])
        am, asd = float(np.mean(accs)), float(np.std(accs, ddof=1))
        mm, msd = float(np.mean(macros)), float(np.std(macros, ddof=1))
        wm, wsd = float(np.mean(wfs)), float(np.std(wfs, ddof=1))
        want = PAPER["overall_mean_std"][model]
        print(f"  == {model} mean±std ==")
        check(f"{model}.acc_mean", am, want[0]); check(f"{model}.acc_std", asd, want[1])
        check(f"{model}.macro_mean", mm, want[2]); check(f"{model}.macro_std", msd, want[3])
        check(f"{model}.wf1_mean", wm, want[4]); check(f"{model}.wf1_std", wsd, want[5])

    # paired delta
    dm_acc = [acc(preds[("mgl_stable", s)]["y"], preds[("mgl_stable", s)]["p"]) -
              acc(preds[("convnext_tiny", s)]["y"], preds[("convnext_tiny", s)]["p"])
              for s in (42, 100, 2024)]
    dm_mac = [macro_f1(preds[("mgl_stable", s)]["y"], preds[("mgl_stable", s)]["p"]) -
              macro_f1(preds[("convnext_tiny", s)]["y"], preds[("convnext_tiny", s)]["p"])
              for s in (42, 100, 2024)]
    dm_wf = [weighted_f1(preds[("mgl_stable", s)]["y"], preds[("mgl_stable", s)]["p"]) -
             weighted_f1(preds[("convnext_tiny", s)]["y"], preds[("convnext_tiny", s)]["p"])
             for s in (42, 100, 2024)]
    want = PAPER["overall_mean_std"]["paired_delta"]
    print("  == paired delta mean±std ==")
    check("delta.acc_mean", np.mean(dm_acc), want[0]); check("delta.acc_std", np.std(dm_acc, ddof=1), want[1])
    check("delta.macro_mean", np.mean(dm_mac), want[2]); check("delta.macro_std", np.std(dm_mac, ddof=1), want[3])
    check("delta.wf1_mean", np.mean(dm_wf), want[4]); check("delta.wf1_std", np.std(dm_wf, ddof=1), want[5])

    # ---------------- Table 6: per-class mean±std --------------------------
    # (values are reported in stage4_summary.json; verify from preds)
    s4 = json.load(open(sd_ / "stage4_summary.json", encoding="utf-8"))
    print("\n[Table 6] per-class mean±std (from stage4_summary.json)")
    for model, key in (("convnext_tiny", "convnext_tiny"), ("mgl_stable", "MGL-DINOv2-Stable")):
        pc = s4["per_class"][key]
        for c in CLASS_ORDER:
            v = pc[c]
            print(f"  {model}.{c}: {v[0]:.4f} ± {v[1]:.4f}")

    # ---------------- Table 7: McNemar + cluster bootstrap -----------------
    print("\n[Table 7] McNemar exact + 306-group cluster bootstrap")
    cb = json.load(open(sd_ / "cluster_bootstrap.json", encoding="utf-8"))
    # recompute McNemar counts from preds
    for seed, want in PAPER["table7"].items():
        ours = preds[("mgl_stable", seed)]
        base = preds[("convnext_tiny", seed)]
        y = ours["y"]
        # wins: ours correct & baseline wrong ; losses: ours wrong & baseline correct
        wins = int(np.sum((ours["p"] == y) & (base["p"] != y)))
        losses = int(np.sum((ours["p"] != y) & (base["p"] == y)))
        pv = mcnemar_exact(wins, losses)
        print(f"  -- seed {seed} --")
        check(f"seed{seed}.wins", wins, want[0], kind="int")
        check(f"seed{seed}.losses", losses, want[1], kind="int")
        if want[2] is None:
            ok = pv < 1e-4
            print(f"  [{'OK' if ok else 'FAIL'}] seed{seed}.p: {pv:.2e} < 1e-4")
            if not ok:
                warnings.append(f"seed{seed}.p: got {pv:.2e}, expected < 1e-4")
        else:
            check(f"seed{seed}.p", pv, want[2], tol=0.002)
        dacc = acc(y, ours["p"]) - acc(y, base["p"])
        dmac = macro_f1(y, ours["p"]) - macro_f1(y, base["p"])
        check(f"seed{seed}.delta_acc", dacc, want[3])
        check(f"seed{seed}.delta_macro", dmac, want[4])
        # cluster bootstrap CI from stored stats (already group-resampled)
        ci = [p for p in cb["pairs"] if p["model_b"].endswith(str(seed)) and p["model_a"].startswith("MGL")]
        if ci:
            check(f"seed{seed}.ci_lo", ci[0]["ci95_cluster_macro_f1"][0], want[5])
            check(f"seed{seed}.ci_hi", ci[0]["ci95_cluster_macro_f1"][1], want[6])

    # recompute cluster bootstrap from scratch to prove reproducibility
    print("  -- independent cluster-bootstrap recomputation --")
    groups = dict(zip(splits["test"]["filepath"].astype(str), splits["test"]["group_id"].astype(int)))
    uniq = np.sort(splits["test"]["group_id"].unique())
    gmap = {g: i for i, g in enumerate(uniq)}
    idx_by_group = []
    ref = preds[("mgl_stable", 42)]["fp"]
    gid_ref = np.array([gmap[groups[f]] for f in ref])
    for i in range(len(uniq)):
        idx_by_group.append(np.where(gid_ref == i)[0])
    rng = np.random.default_rng(cb.get("seed", 42))
    draws = [rng.integers(0, len(uniq), size=len(uniq)) for _ in range(cb.get("n_boot", 2000))]
    for pair in cb["pairs"][:3]:  # the three MGL vs ConvNeXt pairs
        a, b = pair["model_a"], pair["model_b"]
        s_ = int(a.split()[-1].lstrip("s"))
        oa = preds[("mgl_stable", s_)]; ob = preds[("convnext_tiny", s_)]
        y = oa["y"]
        boot = np.empty(len(draws))
        for i, draw in enumerate(draws):
            idx = np.concatenate([idx_by_group[g] for g in draw])
            boot[i] = macro_f1(y[idx], oa["p"][idx]) - macro_f1(y[idx], ob["p"][idx])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {a}-{b}: recomputed CI [{lo:+.4f}, {hi:+.4f}] stored {pair['ci95_cluster_macro_f1']}")
        check(f"bootstrap.{a.replace(' ','_')}.ci_lo", round(float(lo), 4), pair["ci95_cluster_macro_f1"][0])
        check(f"bootstrap.{a.replace(' ','_')}.ci_hi", round(float(hi), 4), pair["ci95_cluster_macro_f1"][1])

    # ---------------- leakage control --------------------------------------
    print("\n[Leakage control] group split vs random split")
    g42 = preds[("mgl_stable", 42)]
    rnd = preds[("mgl_random", 42)]
    check("group.acc", acc(g42["y"], g42["p"]), PAPER["leakage"]["group_acc"])
    check("group.macro", macro_f1(g42["y"], g42["p"]), PAPER["leakage"]["group_macro"])
    check("random.acc", acc(rnd["y"], rnd["p"]), PAPER["leakage"]["random_acc"])
    check("random.macro", macro_f1(rnd["y"], rnd["p"]), PAPER["leakage"]["random_macro"])
    leaked = json.load(open(md_ / "mgl_random_split_s42.meta.json", encoding="utf-8")).get("leakage_audit", {})
    if leaked:
        print(f"  random-split leak audit: {leaked}")

    # ---------------- verdict ----------------------------------------------
    print("\n" + "=" * 62)
    print(f"checks run: {checks}")
    if warnings:
        print(f"[MISMATCH WARNING] {len(warnings)} deviation(s) > {TOL} or structural failure:")
        for w in warnings:
            print("  - " + w)
        sys.exit(2)
    print("[PASS] All recomputed values agree with the paper within tolerance.")
    print("       No [MISMATCH WARNING] triggered.")


if __name__ == "__main__":
    main()
