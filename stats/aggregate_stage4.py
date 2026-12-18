"""Aggregate stage-4 multi-seed results into Mean +- Std tables.

Runs:
  convnext_tiny        seed 42   (produced in stage 3, reused)
  convnext_tiny_s100   seed 100
  convnext_tiny_s2024  seed 2024
  mgl_stable_s42 / s100 / s2024   (MGL-DINOv2-Stable, EMA weights)

Reads results/metrics/<run>.metrics.json and results/metrics/<run>.meta.json;
writes results/stats/stage4_summary.json and results/stats/stage4_tables.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLASSES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "metrics"
STATS = ROOT / "results" / "stats"
OUT = STATS / "stage4_tables.md"

GROUPS = {
    "convnext_tiny": [
        ("seed 42", "convnext_tiny_s42"),
        ("seed 100", "convnext_tiny_s100"),
        ("seed 2024", "convnext_tiny_s2024"),
    ],
    "MGL-DINOv2-Stable": [
        ("seed 42", "mgl_stable_s42"),
        ("seed 100", "mgl_stable_s100"),
        ("seed 2024", "mgl_stable_s2024"),
    ],
}

METRICS = ["accuracy", "macro_f1", "weighted_f1"]


def read(key: str):
    mp = RESULTS / f"{key}.metrics.json"
    if not mp.exists():
        return None
    m = json.loads(mp.read_text(encoding="utf-8"))
    tp = RESULTS / f"{key}.meta.json"
    meta = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}
    return m, meta


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0


def main():
    lines = []
    per_run = {}
    for group, runs in GROUPS.items():
        for tag, d in runs:
            r = read(d)
            if r is None:
                print(f"[missing] {group} {tag}: {d}")
                continue
            per_run[(group, tag)] = (r[0], r[1], d)

    # ---------------- T1: overall mean +- std ------------------------------ #
    lines.append("### T1 · overall metrics, Mean ± Std over 3 seeds\n")
    lines.append("| model | seed | Acc | Macro-F1 | Weighted-F1 | best ep | train time |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    summary = {}
    for group, runs in GROUPS.items():
        accs, f1s, wf1s = [], [], []
        for tag, d in runs:
            if (group, tag) not in per_run:
                continue
            m, meta, _ = per_run[(group, tag)]
            lines.append(
                f"| {group} | {tag} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                f"{m['weighted_f1']:.4f} | {meta.get('best_epoch')} | "
                f"{meta.get('train_time_sec', 0)/60:.1f} min |"
            )
            accs.append(m["accuracy"]); f1s.append(m["macro_f1"]); wf1s.append(m["weighted_f1"])
        if not accs:
            continue
        a_m, a_s = ms(accs); f_m, f_s = ms(f1s); w_m, w_s = ms(wf1s)
        lines.append(
            f"| **{group}** | **mean ± std** | **{a_m:.4f} ± {a_s:.4f}** | "
            f"**{f_m:.4f} ± {f_s:.4f}** | **{w_m:.4f} ± {w_s:.4f}** | — | — |"
        )
        summary[group] = dict(acc=(a_m, a_s), macro=(f_m, f_s), wf1=(w_m, w_s),
                              runs=[r[1] for r in runs if (group, r[0]) in per_run])

    # ---------------- T2: per-class mean +- std --------------------------- #
    lines.append("\n### T2 · per-class F1, Mean ± Std over 3 seeds\n")
    lines.append("| model | " + " | ".join(CLASSES) + " |")
    lines.append("|---|" + "---:|" * len(CLASSES))
    per_class = {}
    for group, runs in GROUPS.items():
        rows = [per_run[(group, t)][0] for t, _ in runs if (group, t) in per_run]
        if not rows:
            continue
        cells, store = [], {}
        for c in CLASSES:
            vals = [r["per_class"][c]["f1"] for r in rows]
            mu, sd = ms(vals)
            cells.append(f"{mu:.3f} ± {sd:.3f}")
            store[c] = (mu, sd)
        per_class[group] = store
        lines.append(f"| **{group}** | " + " | ".join(cells) + " |")

    # ---------------- T3: paired per-seed delta --------------------------- #
    lines.append("\n### T3 · paired per-seed comparison (MGL-Stable − ConvNeXt)\n")
    lines.append("| seed | ΔAcc | ΔMacro-F1 | ΔWeighted-F1 |")
    lines.append("|---|---:|---:|---:|")
    deltas = {"acc": [], "macro": [], "wf1": []}
    for i, (tag, d_c) in enumerate(GROUPS["convnext_tiny"]):
        tag_s, d_s = GROUPS["MGL-DINOv2-Stable"][i]
        if ("convnext_tiny", tag) not in per_run or ("MGL-DINOv2-Stable", tag_s) not in per_run:
            continue
        mc = per_run[("convnext_tiny", tag)][0]
        mss = per_run[("MGL-DINOv2-Stable", tag_s)][0]
        dacc = mss["accuracy"] - mc["accuracy"]
        df1 = mss["macro_f1"] - mc["macro_f1"]
        dwf1 = mss["weighted_f1"] - mc["weighted_f1"]
        deltas["acc"].append(dacc); deltas["macro"].append(df1); deltas["wf1"].append(dwf1)
        lines.append(f"| {tag} | {dacc:+.4f} | {df1:+.4f} | {dwf1:+.4f} |")
    if deltas["acc"]:
        a_m, a_s = ms(deltas["acc"]); f_m, f_s = ms(deltas["macro"]); w_m, w_s = ms(deltas["wf1"])
        lines.append(f"| **mean ± std** | **{a_m:+.4f} ± {a_s:.4f}** | "
                     f"**{f_m:+.4f} ± {f_s:.4f}** | **{w_m:+.4f} ± {w_s:.4f}** |")

    md = "\n".join(lines)
    STATS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n[saved] {OUT}")

    with open(STATS / "stage4_summary.json", "w", encoding="utf-8") as f:
        json.dump({"overall": {k: {m: list(v) for m, v in s.items() if m != "runs"}
                               for k, s in summary.items()},
                   "per_class": {k: {c: list(v) for c, v in d.items()}
                                 for k, d in per_class.items()}},
                  f, indent=2)


if __name__ == "__main__":
    main()
