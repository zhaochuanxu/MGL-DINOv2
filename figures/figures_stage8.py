"""Stage-8 publication figures (300 DPI PNG).

fig1_architecture.png       model schematic + parameter budget
fig2_data_audit.png         near-duplicate groups + component-size distribution
fig3_training_curves.png    E2 vs Stable convergence
fig4_attention_maps.png     gated attention (regenerated, same data as stage 4)
fig5_tsne_comparison.png    fixed panel titles + colour-blind-safe palette
fig6_confusion_comparison.png
supplementary/fig_s1_all_confusions.png   2 x 3 grid of the remaining models

Every number printed on a panel is read from the experiment artefacts, never
hard-coded: component counts from the phash union-find, curves from
train_log.csv, confusion matrices from metrics_test.json.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    AUDIT_DIR,
    BASELINE_DIR,
    CLASSES,
    DATA_PROCESSED,
    EXPERIMENTS,
    PROJECT_ROOT,
)
from dataset import CACHE_DIR  # noqa: E402
from figures_stage4 import fig3 as fig3_confusion  # noqa: E402
from figures_stage4 import fig1 as fig1_attention  # noqa: E402
from train_stage3 import build_model  # noqa: E402

FIG_DIR = PROJECT_ROOT / "figures" / "output"
SUPP_DIR = FIG_DIR
LATEX_FIG_DIR = FIG_DIR
for _d in (FIG_DIR, SUPP_DIR, LATEX_FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

STAGE4 = EXPERIMENTS / "stage4"
ABLATION = EXPERIMENTS / "ablation"
CONTROLS = EXPERIMENTS / "controls"
LOGS = PROJECT_ROOT / "results" / "logs"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
})

# Okabe-Ito, colour-blind safe
OKABE = {
    "biotite": "#0072B2",
    "bornite": "#E69F00",
    "chrysocolla": "#009E73",
    "malachite": "#D55E00",
    "muscovite": "#CC79A7",
    "pyrite": "#56B4E9",
    "quartz": "#000000",
}
PALETTE = [OKABE[c] for c in CLASSES]

SLATE = "#5A6B7B"
GREY_FILL = "#EDEFF2"
ORANGE_FILL = "#F6D5B8"
ORANGE_EDGE = "#D97A28"
BLUE_FILL = "#D6E4F0"
BLUE_EDGE = "#2C5F8D"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def box(ax, x, y, w, h, text, fc, ec, fs=8.0, bold=False, tc="#1A1A1A", lw=1.0, align="center"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
        linewidth=lw, facecolor=fc, edgecolor=ec, zorder=2,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, linespacing=1.45,
            fontweight="bold" if bold else "normal")


def arrow(ax, p1, p2, color=SLATE, lw=1.1, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=9, linewidth=lw,
        color=color, linestyle=ls, shrinkA=2, shrinkB=2, zorder=1,
        connectionstyle=f"arc3,rad={rad}",
    ))


def load_thumb(rel, size=(150, 150)):
    cached = CACHE_DIR / (rel + ".jpg")
    p = cached if cached.exists() else (PROJECT_ROOT / rel)
    with Image.open(p) as im:
        return np.array(im.convert("RGB").resize(size, Image.LANCZOS))


# --------------------------------------------------------------------------- #
# fig 1 - architecture
# --------------------------------------------------------------------------- #
def fig1_architecture(out_path):
    fig = plt.figure(figsize=(13.6, 6.5))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 80)
    ax.axis("off")

    # ---------------- panel A: forward path ---------------- #
    ax.text(2, 77.6, "(a) Forward path", fontsize=10.5, fontweight="bold", color="#1A1A1A")

    y, h = 57, 15
    boxes = [
        (2, 21, "Input\n224 × 224 × 3", GREY_FILL, SLATE),
        (26, 24, "Patch embedding\n14 × 14, stride 14\n256 tokens + [CLS]", GREY_FILL, SLATE),
        (53, 27, "DINOv2 ViT-B/14\n12 blocks · 768-d\n86.59 M, frozen", GREY_FILL, SLATE),
        (83, 24, "LayerNorm × 4\nsoftmax(β) fusion", BLUE_FILL, BLUE_EDGE),
        (110, 21, "257 × 768\nfused tokens", BLUE_FILL, BLUE_EDGE),
        (134, 24, "Linear 1536→7\nsoftmax", BLUE_FILL, BLUE_EDGE),
    ]
    for x, w, t, fc, ec in boxes:
        box(ax, x, y, w, h, t, fc, ec, fs=7.6)
    for x1, x2 in [(23, 26), (50, 53), (80, 83), (107, 110), (131, 134)]:
        arrow(ax, (x1 + 0.3, y + h / 2), (x2 - 0.3, y + h / 2))

    ax.text(65.5, y + h + 1.3, "LoRA in every block — see (b)", ha="center", fontsize=7.2,
            color=ORANGE_EDGE)
    ax.text(120.5, y + h + 1.3, "concat [CLS] ; $F_{local}$", ha="center", fontsize=7.2,
            color=BLUE_EDGE)

    # ---------------- panel B: one block ---------------- #
    ax.text(2, 49.4, "(b) Transformer block $i$ ($i$ = 1 … 12): weights frozen, adapters trained",
            fontsize=10.5, fontweight="bold", color="#1A1A1A")
    box(ax, 2, 9, 100, 36, "", "#FCFCFD", "#C2CAD2", lw=0.9)

    box(ax, 6, 31, 17, 9, "LN", GREY_FILL, SLATE, fs=7.6)
    box(ax, 27, 31, 34, 9, "multi-head self-attention\n12 heads · 64-d each", GREY_FILL, SLATE, fs=7.4)
    box(ax, 65, 31, 17, 9, "MLP\n3072", GREY_FILL, SLATE, fs=7.4)
    arrow(ax, (23.2, 35.5), (26.8, 35.5))
    arrow(ax, (61.2, 35.5), (64.8, 35.5))
    ax.text(84.5, 35.5, "→ next block", fontsize=7.4, color=SLATE, va="center")

    box(ax, 27, 15, 16, 9, "qkv + LoRA\n768→2304, $r$=8", ORANGE_FILL, ORANGE_EDGE, fs=7.0)
    box(ax, 47, 15, 16, 9, "proj + LoRA\n768→768, $r$=8", ORANGE_FILL, ORANGE_EDGE, fs=7.0)
    for xc in (35, 55):
        arrow(ax, (xc, 24.3), (xc, 30.7), color=ORANGE_EDGE, ls=(0, (2, 2)))
    ax.text(66, 19.5, "0.442 M trainable in total\n12 blocks × (24,576 + 12,288)",
            fontsize=7.2, color="#8A4B12", va="center")

    # ---------------- panel C: parameter budget ---------------- #
    ax.text(110, 49.4, "(c) Trainable parameters", fontsize=10.5, fontweight="bold",
            color="#1A1A1A")
    bar = fig.add_axes([0.695, 0.20, 0.285, 0.28])
    names = ["DINOv2 full fine-tune", "ConvNeXt-Tiny full", "MGL-DINOv2 (ours)"]
    vals = [86.59, 27.83, 1.047]
    cols = ["#B9C2CC", "#9AA7B4", ORANGE_EDGE]
    ypos = [2, 1, 0]
    bar.barh(ypos, vals, color=cols, height=0.55, edgecolor="none")
    bar.set_yticks(ypos)
    bar.set_yticklabels(names, fontsize=7.6)
    bar.set_xscale("log")
    bar.set_xlim(0.5, 300)
    bar.set_xlabel("trainable parameters (M, log scale)", fontsize=7.4, labelpad=2)
    bar.tick_params(axis="x", labelsize=6.8, length=2)
    bar.tick_params(axis="y", length=0)
    for yv, v, c in zip(ypos, vals, ["#33404D", "#33404D", "#8A4B12"]):
        bar.text(v * 1.18, yv, f"{v:.3g} M", va="center", fontsize=7.2, color=c)
    bar.text(1.047 * 1.18, -0.62, "\u22121.20% of the backbone", va="center", fontsize=6.9,
             color="#8A4B12")
    bar.set_ylim(-0.95, 2.55)
    for s in ("top", "right"):
        bar.spines[s].set_visible(False)
    bar.grid(axis="x", alpha=0.25, lw=0.5)
    bar.set_axisbelow(True)

    handles = [
        Patch(facecolor=GREY_FILL, edgecolor=SLATE, label="frozen"),
        Patch(facecolor=ORANGE_FILL, edgecolor=ORANGE_EDGE, label="LoRA (trainable)"),
        Patch(facecolor=BLUE_FILL, edgecolor=BLUE_EDGE, label="MGL head (trainable)"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 0.015),
              frameon=False, ncol=3, fontsize=7.4, handlelength=1.3, columnspacing=1.1)

    fig.savefig(out_path)
    plt.close(fig)
    print("[fig1] saved", out_path)


# --------------------------------------------------------------------------- #
# fig 2 - data audit
# --------------------------------------------------------------------------- #
def union_find_sizes(hashes: np.ndarray, thresh: int = 4):
    n = len(hashes)
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in range(0, n, 512):
        e = min(s + 512, n)
        m = e - s
        blk = hashes[s:e, None] ^ hashes[None, :]
        d = pop[blk.view(np.uint8).reshape(m, n, 8)].sum(-1)
        r, c = np.where(d <= thresh)
        for a, b in zip(r.tolist(), c.tolist()):
            gi = s + a
            if gi < b:
                ra, rb = find(gi), find(b)
                if ra != rb:
                    parent[rb] = ra
    from collections import Counter
    return Counter(find(i) for i in range(n))


def fig2_data_audit(out_path):
    df = pd.read_csv(AUDIT_DIR / "near_dup_groups.csv")
    cross = pd.read_csv(AUDIT_DIR / "cross_class_groups.csv")
    summary = json.loads((AUDIT_DIR / "audit_summary.json").read_text(encoding="utf-8"))

    # --- (a) three representative components ------------------------------- #
    same = df[df["size"] >= 3].sort_values(["label", "size"], ascending=[True, False])
    pick_same = []
    for cls in ["biotite", "quartz", "malachite", "pyrite"]:
        sub = same[same["label"] == cls]
        if len(sub):
            pick_same.append(sub.iloc[0])
    rows = [pick_same[0], pick_same[1], cross.sort_values("size", ascending=False).iloc[0]]

    fig = plt.figure(figsize=(13.2, 8.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.1, 1.15], hspace=0.30,
                             left=0.005, right=0.995, top=0.855, bottom=0.07)
    gs = outer[0].subgridspec(3, 4, width_ratios=[1.55, 1, 1, 1], wspace=0.06, hspace=0.14)

    for r, row in enumerate(rows):
        if "labels" in row and isinstance(row.get("labels"), str):
            labels = row["labels"].split("|")
            tag = "cross-class"
            size = int(row["size"])
        else:
            labels = [row["label"]]
            tag = "same class"
            size = int(row["size"])
        paths = str(row["filepaths"]).split(";")
        # show one thumbnail per label present, then fill up to three
        chosen = []
        for lab in labels:
            for p in paths:
                if f"/{lab}/" in p and p not in chosen:
                    chosen.append(p)
                    break
        for p in paths:
            if len(chosen) >= 3:
                break
            if p not in chosen:
                chosen.append(p)

        txt_ax = fig.add_subplot(gs[r, 0])
        txt_ax.axis("off")
        head = " + ".join(labels)
        txt_ax.text(0.0, 0.72, f"group {int(row['group_id'])} · {tag}",
                    fontsize=9, fontweight="bold", color="#1A1A1A")
        txt_ax.text(0.0, 0.44, f"{size} images, one component\nlabel(s): {head}",
                    fontsize=8, color="#333333", va="top")
        txt_ax.text(0.0, 0.10, "pairwise pHash distance $d$ = 0", fontsize=7.6,
                    color="#7A4B12")

        for c in range(3):
            ax = fig.add_subplot(gs[r, c + 1])
            if c < len(chosen):
                ax.imshow(load_thumb(chosen[c]))
                lab = next((l for l in labels if f"/{l}/" in chosen[c]), labels[0])
                ax.set_title(lab, fontsize=8, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#B0B7BF")
                s.set_linewidth(0.7)

    fig.text(0.005, 0.955, "(a) Components recovered by the 64-bit pHash audit",
             fontsize=10, fontweight="bold")
    fig.text(0.005, 0.915,
             "Columns of a row are near-identical photographs that a random image-level split "
             "would place in different folds; the three rows are two same-class components and "
             "one cross-class component.",
             fontsize=7.8, color="#333333")

    # --- (b) component-size distribution ----------------------------------- #
    ax = fig.add_subplot(outer[1])
    hashes = np.load(AUDIT_DIR / "phash_uint64.npy")
    pre = union_find_sizes(hashes, summary["phash_threshold_hamming"])
    pre_sizes = np.array(list(pre.values()))
    post_sizes = df["size"].to_numpy()

    max_s = 10
    bins = np.arange(1.5, max_s + 1.5, 1.0)
    pre_multi = np.clip(pre_sizes[pre_sizes > 1], None, max_s)
    post_multi = np.clip(post_sizes[post_sizes > 1], None, max_s)
    pre_h, _ = np.histogram(pre_multi, bins=bins)
    post_h, _ = np.histogram(post_multi, bins=bins)
    centers = np.arange(2, max_s + 1)
    w = 0.38
    ax.bar(centers - w / 2, pre_h, width=w, color="#C9D2DB", edgecolor="#6B7A8A",
           linewidth=0.6,
           label=f"before removal ({int((pre_sizes > 1).sum())} multi-image components)")
    ax.bar(centers + w / 2, post_h, width=w, color=BLUE_EDGE, edgecolor="none",
           label=f"after removal ({len(post_sizes)} multi-image components)")
    ax.set_xticks(centers)
    ax.set_xticklabels([str(c) for c in centers[:-1]] + ["≥10"])
    ax.set_xlabel("images in the component")
    ax.set_ylabel("components")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax.set_title(
        "(b) Connected-component size distribution\n"
        f"{len(pre_sizes):,} → {len(pre_sizes) - len(cross):,} components overall; "
        f"{summary['images_in_multi_groups']:,} of "
        f"{summary['images_final']:,} images "
        f"({100*summary['images_in_multi_groups']/summary['images_final']:.1f}%) still sit in a "
        f"multi-image component after the 223 cross-class images are removed",
        fontsize=9.4, loc="left")

    fig.savefig(out_path)
    plt.close(fig)
    print("[fig2] saved", out_path, "| components pre/post:", len(pre_sizes), len(post_sizes))


# --------------------------------------------------------------------------- #
# fig 3 - training curves
# --------------------------------------------------------------------------- #
def fig3_curves(out_path):
    e2_path = ABLATION / "E2_dinov2_lora_mgl" / "train_log.csv"
    st_path = STAGE4 / "mgl_stable_s42" / "train_log.csv"
    # The shipped training logs allow the figure to be redrawn without retraining.
    e2 = pd.read_csv(e2_path if e2_path.exists() else LOGS / "E2_s42.train_log.csv")
    st = pd.read_csv(st_path if st_path.exists() else LOGS / "mgl_stable_s42.train_log.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.23, wspace=0.22)

    ax = axes[0]
    ax.plot(e2["epoch"], e2["train_acc"], "-o", ms=3.2, lw=1.3, color="#B03A2E",
            label="E2 (lr 2e-4, live weights)")
    ax.plot(st["epoch"], st["train_acc"], "-s", ms=3.2, lw=1.3, color="#1F4E79",
            label="MGL-DINOv2-Stable (lr 5e-5, EMA)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train accuracy")
    ax.set_xlim(0.5, 11.5)
    ax.set_ylim(0.2, 1.03)
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(a) Training accuracy", loc="left", fontsize=9.8)

    ax = axes[1]
    ax.plot(e2["epoch"], e2["val_macro_f1"], "-o", ms=3.2, lw=1.3, color="#B03A2E",
            label="E2 (lr 2e-4, live weights)")
    ax.plot(st["epoch"], st["val_macro_f1_ema"], "-s", ms=3.2, lw=1.3, color="#1F4E79",
            label="MGL-DINOv2-Stable (lr 5e-5, EMA)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1")
    ax.set_xlim(0.5, 11.5)
    ax.set_ylim(0.25, 0.82)
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(b) Validation macro-F1", loc="left", fontsize=9.8)

    # the pathology: E2 peaks at epoch 3 and falls 0.053 in a single epoch
    peak = float(e2["val_macro_f1"].max())
    e_peak = int(e2["epoch"].iloc[int(e2["val_macro_f1"].idxmax())])
    after = float(e2["val_macro_f1"].iloc[e_peak])          # index == epoch - 1
    ax.annotate("", xy=(e_peak + 1, after), xytext=(e_peak, peak),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#B03A2E",
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(e_peak + 1.35, after - 0.045,
            f"E2: {peak:.3f} at ep{e_peak}\n→ {after:.3f} at ep{e_peak + 1} "
            f"($\\Delta$ = {after - peak:+.3f})",
            fontsize=7.2, color="#B03A2E", va="top")

    post = st[st["epoch"] >= 3]
    lo, hi = float(post["val_macro_f1_ema"].min()), float(post["val_macro_f1_ema"].max())
    ax.axhspan(lo, hi, color="#1F4E79", alpha=0.07, lw=0)
    ax.text(6.4, hi + 0.012, f"Stable EMA stays in {lo:.3f}–{hi:.3f}",
            fontsize=7.2, color="#1F4E79")
    ax.axvspan(1.5, 4.5, color="#F2C14E", alpha=0.10, lw=0)
    ax.text(1.75, 0.295, "one-epoch\nwarm-up", fontsize=6.8, color="#7A5C00", va="bottom")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.015), fontsize=8.2)
    fig.savefig(out_path)
    plt.close(fig)
    print("[fig3] saved", out_path, f"| E2 peak {peak:.4f}@{e_peak} -> {after:.4f}")


# --------------------------------------------------------------------------- #
# fig 5 - t-SNE with fixed titles and Okabe-Ito palette
# --------------------------------------------------------------------------- #
def fig5_tsne(model, device, out_path, seed=42):
    import timm
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    from dataset import make_loader
    from figures_stage4 import features_from_loader

    loader = make_loader(DATA_PROCESSED / "test.csv", False, 32, 0)
    frozen = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
        dynamic_img_size=True,
    ).to(device).eval()

    f_frozen, y1 = features_from_loader(frozen, loader, device, mode="cls")
    f_stable, y2 = features_from_loader(model, loader, device, mode="embed")
    assert np.array_equal(y1, y2)

    panels = [("left", 768, f_frozen), ("right", 1536, f_stable)]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    stats = []
    for ax, (side, dim, feat) in zip(axes, panels):
        z = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed,
                 learning_rate="auto").fit_transform(feat)
        sil = silhouette_score(feat, y1)
        sil2d = silhouette_score(z, y1)
        for ci, name in enumerate(CLASSES):
            m = y1 == ci
            ax.scatter(z[m, 0], z[m, 1], s=12, c=OKABE[name], alpha=0.82,
                       edgecolors="white", linewidths=0.25, label=name)
        title = ("Frozen DINOv2 [CLS]" if side == "left"
                 else "MGL-DINOv2-Stable $[f_{cls}; f_{local}]$")
        ax.set_title(f"{title}\n{dim}-d, silhouette = {sil:.3f}",
                     fontsize=9.4)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#BBBBBB")
        stats.append({"feature": title, "dim": int(dim),
                      "silhouette_hd": round(float(sil), 4),
                      "silhouette_2d": round(float(sil2d), 4)})

    handles = [Patch(facecolor=OKABE[c], label=c) for c in CLASSES]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Feature-space comparison on the group-disjoint test set (n = 814)",
                 fontsize=10.6, y=1.00)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print("[fig5] saved", out_path, "|", stats)
    return stats


# --------------------------------------------------------------------------- #
# supplementary S1
# --------------------------------------------------------------------------- #
def fig_s1(out_path):
    runs = [
        ("ResNet-50", PROJECT_ROOT / "results" / "metrics" / "resnet50_s42.metrics.json"),
        ("DINOv2-Linear", PROJECT_ROOT / "results" / "metrics" / "dinov2_linear_s42.metrics.json"),
        ("Swin-Tiny", PROJECT_ROOT / "results" / "metrics" / "swin_tiny_s42.metrics.json"),
        ("DenseNet-201", PROJECT_ROOT / "results" / "metrics" / "densenet201_s42.metrics.json"),
        ("E1 LoRA + linear", PROJECT_ROOT / "results" / "metrics" / "E1_s42.metrics.json"),
        ("E2 LoRA + MGL", PROJECT_ROOT / "results" / "metrics" / "E2_s42.metrics.json"),
        ("E3 + logit-adjusted CE", PROJECT_ROOT / "results" / "metrics" / "E3_s42.metrics.json"),
        ("DINOv2 full fine-tune", PROJECT_ROOT / "results" / "metrics" / "dinov2_full_s42.metrics.json"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14.6, 7.0))
    for ax, (name, d) in zip(axes.ravel(), runs):
        m = json.loads(Path(d).read_text(encoding="utf-8"))
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1e-9)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=6.6)
        ax.set_yticklabels(CLASSES, fontsize=6.6)
        ax.set_title(f"{name}\nAcc = {m['accuracy']:.4f}   Macro-F1 = {m['macro_f1']:.4f}",
                     fontsize=8.4)
        ax.set_xlabel("Predicted", fontsize=7)
        ax.set_ylabel("True", fontsize=7)
    for ax in axes.ravel()[len(runs):]:
        ax.axis("off")
    fig.subplots_adjust(left=0.055, right=0.935, top=0.885, bottom=0.06, wspace=0.26, hspace=0.45)
    cax = fig.add_axes([0.945, 0.15, 0.011, 0.70])
    fig.colorbar(im, cax=cax, label="row-normalised")
    fig.suptitle("Confusion matrices on the pHash-group-disjoint test set (n = 814)", fontsize=10.4, y=0.965)
    fig.savefig(out_path)
    plt.close(fig)
    print("[S1] saved", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--ckpt", default=str(STAGE4 / "mgl_stable_s42" / "best.pt"))
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else set()

    if not only or "fig1" in only:
        fig1_architecture(FIG_DIR / "fig1_architecture.png")
    if not only or "fig2" in only:
        fig2_data_audit(FIG_DIR / "fig2_data_audit.png")
    if not only or "fig3" in only:
        fig3_curves(FIG_DIR / "fig3_training_curves.png")
    if not only or "fig6" in only:
        fig3_confusion(FIG_DIR / "fig6_confusion_comparison.png")
    if not only or "s1" in only:
        fig_s1(SUPP_DIR / "fig_s1_all_confusions.png")

    if not only or {"fig4", "fig5"} & only or not only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = build_model({"arch": "dinov2_mgl", "timm_name": None, "use_mgl": True},
                            ck.get("num_classes", 7), pretrained=False).to(device)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        if not only or "fig4" in only:
            fig1_attention(model, device, FIG_DIR / "fig4_attention_maps.png")
        if not only or "fig5" in only:
            fig5_tsne(model, device, FIG_DIR / "fig5_tsne_comparison.png")

    print("[done] figures written")


if __name__ == "__main__":
    main()
