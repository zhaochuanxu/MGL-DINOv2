"""Stage-4 publication figures (300 DPI PNG -> figures/output/).

fig1_attention_maps.png      gated-attention spatial heat-maps, 6 test samples
fig2_tsne_comparison.png     frozen DINOv2 vs MGL-DINOv2-Stable embeddings
fig3_confusion_comparison.png side-by-side row-normalised confusion matrices

All labels are English, fonts are sized for a two-column journal layout.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    BASELINE_DIR,
    CLASSES,
    DATA_PROCESSED,
    EXPERIMENTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    PROJECT_ROOT,
)
from dataset import CACHE_DIR, build_transforms  # noqa: E402
from models_mgl import MGLDINOv2  # noqa: E402
from train_stage3 import build_model  # noqa: E402

FIG_DIR = PROJECT_ROOT / "figures" / "output"
FIG_DIR.mkdir(parents=True, exist_ok=True)
STAGE4 = EXPERIMENTS / "stage4"

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52",
           "#8172B3", "#937860", "#DA8BC3"]          # seaborn deep-ish, print safe
HOT = LinearSegmentedColormap.from_list(
    "hot_attention", ["#0B1B3A", "#2E5A9A", "#31A2C4", "#F2C14E", "#E4572E", "#FFFFFF"]
)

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


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_npz_labels(path):
    z = np.load(path, allow_pickle=True)
    return z["preds"], z["targets"], z["filepaths"]


def denorm(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def load_view(rel: str) -> np.ndarray:
    """Exactly the 224x224 view the network saw (deterministic eval transform)."""
    cached = CACHE_DIR / (rel + ".jpg")
    path = cached if cached.exists() else (PROJECT_ROOT / rel)
    with Image.open(path) as im:
        img = np.array(im.convert("RGB"))
    tf = build_transforms(train=False, img_size=IMG_SIZE)
    t = tf(image=img)["image"]
    return denorm(t)


# --------------------------------------------------------------------------- #
# fig 1 - attention maps
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_attention(model, device, csv_path, batch_size=32):
    tf = build_transforms(train=False)
    import pandas as pd

    df = pd.read_csv(csv_path)
    W, LOG, Y, PATHS = [], [], [], []
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start:start + batch_size]
        imgs = []
        for rel in chunk["filepath"]:
            cached = CACHE_DIR / (rel + ".jpg")
            p = cached if cached.exists() else (PROJECT_ROOT / rel)
            with Image.open(p) as im:
                imgs.append(tf(image=np.array(im.convert("RGB")))["image"])
        x = torch.stack(imgs).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, w = model(x, return_weights=True)
        W.append(w.float().cpu())
        LOG.append(F.softmax(logits.float(), 1).cpu())
        Y.append(torch.as_tensor(chunk["class_id"].values))
        PATHS.extend(chunk["filepath"].tolist())
    return torch.cat(W).numpy(), torch.cat(LOG).numpy(), torch.cat(Y).numpy(), PATHS


def pick_samples(preds, targets, probs, paths):
    """4 correctly classified + 1 correct muscovite + 1 biotite->muscovite error."""
    picks = []

    def first_correct(cls):
        idx = np.where((targets == cls) & (preds == cls))[0]
        if len(idx) == 0:
            return None
        best = idx[np.argmax(probs[idx, cls])]
        return int(best)

    for name in ["chrysocolla", "quartz", "pyrite", "bornite"]:
        i = first_correct(CLASSES.index(name))
        if i is not None:
            picks.append(i)
    i = first_correct(CLASSES.index("muscovite"))
    if i is not None:
        picks.append(i)

    conf = np.where((targets == CLASSES.index("biotite")) & (preds == CLASSES.index("muscovite")))[0]
    if len(conf):
        picks.append(int(conf[np.argmax(probs[conf, CLASSES.index("muscovite")])]))
    else:                                   # fall back to any error
        err = np.where(preds != targets)[0]
        if len(err):
            picks.append(int(err[np.argmax(probs[err].max(1))]))
    picks = picks[:6]
    if len(picks) < 6:                      # small smoke-test sets may not cover all 6 cases
        used = set(picks)
        for i in np.argsort(-probs.max(1)):
            if int(i) not in used:
                picks.append(int(i))
                used.add(int(i))
            if len(picks) >= 6:
                break
    return picks[:6]


def fig1(model, device, out_path):
    W, probs, targets, paths = collect_attention(model, device, DATA_PROCESSED / "test.csv")
    preds = probs.argmax(1)
    idx = pick_samples(preds, targets, probs, paths)
    print(f"[fig1] selected {len(idx)} samples: {[CLASSES[preds[i]] for i in idx]}")
    if not idx:
        print("[fig1] no samples selected; skipping figure")
        return []

    n = len(idx)
    fig, axes = plt.subplots(2, n, figsize=(13.8, 6.1), squeeze=False)
    im_handle = None
    for col, i in enumerate(idx):
        rel = paths[i]
        img = load_view(rel)
        attn = W[i].reshape(16, 16)
        attn_t = torch.tensor(attn)[None, None].float()
        up = F.interpolate(attn_t, size=(IMG_SIZE, IMG_SIZE), mode="bicubic",
                           align_corners=False)[0, 0].numpy()
        up = (up - up.min()) / (up.max() - up.min() + 1e-9)

        true_c, pred_c = CLASSES[targets[i]], CLASSES[preds[i]]
        ok = true_c == pred_c
        conf = probs[i, preds[i]]

        ax = axes[0, col]
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        title = f"{true_c}" if ok else f"{true_c}→{pred_c}"
        ax.set_title(f"({chr(97 + col)}) {title}\n$p$={conf:.2f}", color="#1a1a1a", pad=4)
        for s in ax.spines.values():
            s.set_edgecolor("#2e7d32" if ok else "#c62828")
            s.set_linewidth(2.0)

        ax = axes[1, col]
        ax.imshow(img)
        im_handle = ax.imshow(up, cmap=HOT, alpha=0.58)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#2e7d32" if ok else "#c62828")
            s.set_linewidth(2.0)

    fig.text(0.012, 0.735, "Input", rotation=90, va="center", ha="center", fontsize=9.5)
    fig.text(0.012, 0.30, "Gated attention", rotation=90, va="center", ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.052, right=0.994, top=0.845, bottom=0.115,
                        wspace=0.05, hspace=0.09)
    cax = fig.add_axes([0.40, 0.035, 0.20, 0.017])
    cb = fig.colorbar(im_handle, cax=cax, orientation="horizontal")
    cb.set_label("gated attention weight (min–max per image)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(
        "MGL-DINOv2 gated attention over 16×16 patch tokens "
        "(green = correct, red = misclassified)",
        fontsize=10.5, y=0.975,
    )
    fig.savefig(out_path)
    plt.close(fig)
    print("[fig1] saved", out_path, "| picks:", [paths[i] for i in idx])
    return [{"path": paths[i], "true": CLASSES[targets[i]], "pred": CLASSES[preds[i]],
             "p": float(probs[i, preds[i]])} for i in idx]


# --------------------------------------------------------------------------- #
# fig 2 - t-SNE
# --------------------------------------------------------------------------- #
@torch.no_grad()
def features_from_loader(model, loader, device, mode="cls"):
    feats, labels = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            if mode == "cls":
                f = model(x)
            else:
                f = model.forward_embed(x)
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def fig2(stable_model, device, out_path, seed=42, frozen_pretrained=True):
    import timm

    from dataset import make_loader

    loader = make_loader(DATA_PROCESSED / "test.csv", False, 32, 0)

    # num_classes=0 -> forward returns the pooled [CLS] token (768-d)
    frozen = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m", pretrained=frozen_pretrained, num_classes=0,
        dynamic_img_size=True,
    ).to(device).eval()

    print("[fig2] extracting frozen DINOv2 CLS features...")
    f_frozen, y1 = features_from_loader(frozen, loader, device, mode="cls")
    print("[fig2] extracting MGL-DINOv2-Stable 1536-d embeddings...")
    f_stable, y2 = features_from_loader(stable_model, loader, device, mode="embed")
    assert np.array_equal(y1, y2)

    panels = [
        ("DINOv2-Linear backbone (frozen, 768-d)", f_frozen),
        ("MGL-DINOv2-Stable (fine-tuned, 1536-d)", f_stable),
    ]
    perplexity = min(30, max(2, len(loader.dataset) - 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))
    stats = []
    for ax, (title, F_) in zip(axes, panels):
        z = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed,
                 learning_rate="auto").fit_transform(F_)
        sil = silhouette_score(F_, y1)
        sil2d = silhouette_score(z, y1)
        for ci, (name, color) in enumerate(zip(CLASSES, PALETTE)):
            m = y1 == ci
            ax.scatter(z[m, 0], z[m, 1], s=11, c=color, alpha=0.80,
                       edgecolors="none", label=name)
        ax.set_title(f"{title}\nsilhouette: 1536/768-d = {sil:.3f}, 2-D = {sil2d:.3f}",
                     fontsize=9.5)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#cccccc")
        stats.append({"panel": title, "silhouette_hd": float(sil),
                      "silhouette_2d": float(sil2d), "dim": int(F_.shape[1])})

    handles = [Patch(facecolor=c, label=n) for n, c in zip(CLASSES, PALETTE)]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Test-set feature-space comparison (n = {len(loader.dataset)})", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print("[fig2] saved", out_path, "|", stats)
    return stats


# --------------------------------------------------------------------------- #
# fig 3 - confusion comparison
# --------------------------------------------------------------------------- #
def _metrics_file(spec):
    """Accept either a run directory containing metrics_test.json or a JSON file."""
    p = Path(spec)
    return p if p.suffix.lower() == ".json" else p / "metrics_test.json"


def fig3(out_path,
         run_a=("ConvNeXt-Tiny", PROJECT_ROOT / "results" / "metrics" / "convnext_tiny_s42.metrics.json"),
         run_b=("MGL-DINOv2-Stable", PROJECT_ROOT / "results" / "metrics" / "mgl_stable_s42.metrics.json")):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    summary = []
    n_test = None
    for k, (ax, (name, d)) in enumerate(zip(axes, [run_a, run_b])):
        m = json.loads(_metrics_file(d).read_text(encoding="utf-8"))
        n_test = m.get("n_samples", n_test)
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1e-9)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                v = norm[i, j]
                if v >= 0.005:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if v > 0.55 else "#333333")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True" if k == 0 else "")
        ax.set_title(f"{name}\nAcc={m['accuracy']:.4f}  Macro-F1={m['macro_f1']:.4f}",
                     fontsize=9.5)
        summary.append({"name": name, "accuracy": m["accuracy"],
                        "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"]})
    fig.subplots_adjust(left=0.075, right=0.90, top=0.86, bottom=0.20, wspace=0.30)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.03, label="row-normalised")
    fig.suptitle(f"Row-normalised confusion matrices on the test set (n = {n_test})",
                 fontsize=11, y=0.97)
    fig.savefig(out_path)
    plt.close(fig)
    print("[fig3] saved", out_path, "|", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(STAGE4 / "mgl_stable_s42" / "best.pt"))
    ap.add_argument("--skip", default="")
    ap.add_argument("--fig3-a", default=None,
                    help="left-panel run directory or metrics JSON (default: shipped ConvNeXt-Tiny metrics)")
    ap.add_argument("--fig3-a-name", default=None, help="left-panel label (default: derived from --fig3-a)")
    ap.add_argument("--fig3-b", default=None,
                    help="right-panel run directory or metrics JSON (default: shipped MGL-DINOv2-Stable metrics)")
    ap.add_argument("--fig3-b-name", default=None, help="right-panel label (default: derived from --fig3-b)")
    ap.add_argument("--frozen-random", action="store_true",
                    help="use a randomly initialised frozen DINOv2 backbone for fig2 (CPU smoke test only)")
    args = ap.parse_args()

    skip = set(args.skip.split(",")) if args.skip else set()
    meta = {}
    if "fig1" not in skip or "fig2" not in skip:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = build_model({"arch": "dinov2_mgl", "timm_name": None, "use_mgl": True},
                            ck.get("num_classes", 7), pretrained=False).to(device)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        print(f"[model] loaded {args.ckpt} (epoch {ck.get('epoch')}, "
              f"val macro-F1 {ck.get('val_macro_f1'):.4f})")
        if "fig1" not in skip:
            meta["fig1_samples"] = fig1(model, device, FIG_DIR / "fig1_attention_maps.png")
        if "fig2" not in skip:
            meta["fig2_stats"] = fig2(model, device, FIG_DIR / "fig2_tsne_comparison.png",
                                      frozen_pretrained=not args.frozen_random)
    if "fig3" not in skip:
        run_a = ("ConvNeXt-Tiny",
                 PROJECT_ROOT / "results" / "metrics" / "convnext_tiny_s42.metrics.json")
        run_b = ("MGL-DINOv2-Stable",
                 PROJECT_ROOT / "results" / "metrics" / "mgl_stable_s42.metrics.json")
        if args.fig3_a:
            run_a = (args.fig3_a_name or Path(args.fig3_a).stem, args.fig3_a)
        if args.fig3_b:
            run_b = (args.fig3_b_name or Path(args.fig3_b).stem, args.fig3_b)
        meta["fig3_stats"] = fig3(FIG_DIR / "fig3_confusion_comparison.png",
                                  run_a=run_a, run_b=run_b)

    with open(FIG_DIR / "figure_notes.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("[done] figures ->", FIG_DIR)


if __name__ == "__main__":
    main()
