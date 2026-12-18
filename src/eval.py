"""Evaluate a trained baseline on a split (default: test).

Saves metrics JSON + normalised confusion matrix PNG under experiments/baselines/<run>/.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASELINE_DIR, CLASSES, DATA_PROCESSED  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import compute_metrics, top_confusions  # noqa: E402
from train import build_model, extract_features  # noqa: E402


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(x)
        preds.append(out.argmax(1).cpu())
        targets.append(y)
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()


def plot_confusion(cm, out_png, title):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-9)
    plt.figure(figsize=(7.2, 6.2))
    sns.heatmap(
        norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar_kws={"label": "row-normalised"},
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = BASELINE_DIR / args.run_name
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    mode = ckpt["mode"]
    csv_path = DATA_PROCESSED / f"{args.split}.csv"

    if mode == "linear":
        backbone = build_model(ckpt["backbone"], len(CLASSES), True, head_only=True).to(device)
        backbone.eval()
        loader = make_loader(csv_path, False, args.batch_size, args.workers)
        feats, labels, _ = extract_features(backbone, loader, device)
        head = nn.Linear(ckpt["feat_dim"], len(CLASSES)).to(device)
        head.load_state_dict(ckpt["head"])
        head.eval()
        with torch.no_grad():
            preds = head(feats.to(device)).argmax(1).cpu().numpy()
        y_true = labels.numpy()
    else:
        model = build_model(ckpt["backbone"], len(CLASSES), True).to(device)
        model.load_state_dict(ckpt["state_dict"])
        loader = make_loader(csv_path, False, args.batch_size, args.workers)
        y_true, preds = predict(model, loader, device)

    m = compute_metrics(y_true, preds, CLASSES)
    m["run_name"] = args.run_name
    m["split"] = args.split
    m["checkpoint_epoch"] = ckpt.get("epoch")
    m["top_confusions"] = top_confusions(m["confusion_matrix"], CLASSES, 5)

    with open(run_dir / f"metrics_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

    png = run_dir / f"confusion_matrix_{args.split}.png"
    plot_confusion(
        m["confusion_matrix"],
        png,
        f"{args.run_name} — {args.split} ({m['n_samples']} imgs, macro-F1={m['macro_f1']:.4f})",
    )

    print(f"=== {args.run_name} | {args.split} ===")
    print(f"samples={m['n_samples']}  acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  weightedF1={m['weighted_f1']:.4f}")
    print(f"{'class':14s}{'P':>8s}{'R':>8s}{'F1':>8s}{'n':>7s}")
    for c in CLASSES:
        d = m["per_class"][c]
        print(f"{c:14s}{d['precision']:8.4f}{d['recall']:8.4f}{d['f1']:8.4f}{d['support']:7d}")
    print("top confusions (true -> pred):")
    for t in m["top_confusions"]:
        print(f"  {t['true']:12s} -> {t['pred']:12s} {t['count']:4d}  ({t['rate_of_true_class']*100:.1f}% of class)")
    print("saved:", png)


if __name__ == "__main__":
    main()
