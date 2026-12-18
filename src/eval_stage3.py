"""Stage-3 unified evaluation: metrics + confusion matrix + saved probabilities.

Runs on the untouched test split (n=814) for every stage-3 model and dumps
``test_preds.npz`` (probs / preds / targets / filepaths / class_names) so later
work can do McNemar tests, ensembling or ROC analysis without re-running the
networks.

This process may import sklearn (it is not the DataLoader process).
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
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, DATA_PROCESSED, EXPERIMENTS  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import compute_metrics, top_confusions  # noqa: E402
from train_stage3 import build_model  # noqa: E402


def plot_confusion(cm, out_png, title):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-9)
    plt.figure(figsize=(7.2, 6.2))
    sns.heatmap(
        norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
        xticklabels=CLASSES, yticklabels=CLASSES,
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


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, targets, paths = [], [], []
    for x, y, p in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        probs.append(F.softmax(logits.float(), dim=1).cpu())
        targets.append(y)
        paths.extend(p)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy(), paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="e.g. experiments/ablation/E3_mgl_dinov2_full")
    ap.add_argument("--split", default="test")
    ap.add_argument("--csv", default=None,
                    help="override the evaluation csv (stage-8 control splits)")
    ap.add_argument("--out-name", default=None,
                    help="suffix for metrics/preds files (default: the split name)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = EXPERIMENTS.parent / run_dir
    run_name = args.tag or run_dir.name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)

    spec = {
        "arch": ckpt["arch"],
        "timm_name": ckpt.get("timm_name"),
        "use_mgl": ckpt.get("use_mgl", False),
    }
    model = build_model(spec, ckpt.get("num_classes", len(CLASSES)), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    csv_path = Path(args.csv) if args.csv else (DATA_PROCESSED / f"{args.split}.csv")
    loader = make_loader(csv_path, False, args.batch_size, args.workers)
    probs, y_true, paths = predict(model, loader, device)
    y_pred = probs.argmax(1)

    out_name = args.out_name or args.split
    m = compute_metrics(y_true, y_pred, CLASSES)
    m.update(
        {
            "run_name": run_name,
            "split": args.split,
            "eval_csv": str(csv_path),
            "checkpoint_epoch": ckpt.get("epoch"),
            "val_macro_f1_at_best": ckpt.get("val_macro_f1"),
            "total_params": ckpt.get("total_params"),
            "trainable_params": ckpt.get("trainable_params"),
            "mean_confidence": float(probs.max(1).mean()),
            "top_confusions": top_confusions(m["confusion_matrix"], CLASSES, 5),
        }
    )
    with open(run_dir / f"metrics_{out_name}.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

    np.savez_compressed(
        run_dir / f"{out_name}_preds.npz",
        probs=probs.astype(np.float32),
        preds=y_pred.astype(np.int64),
        targets=y_true.astype(np.int64),
        filepaths=np.array(paths),
        class_names=np.array(CLASSES),
    )

    png = run_dir / f"confusion_matrix_{out_name}.png"
    plot_confusion(
        m["confusion_matrix"], png,
        f"{run_name} — {args.split} ({m['n_samples']} imgs, macro-F1={m['macro_f1']:.4f})",
    )

    print(f"=== {run_name} | {args.split} ===")
    print(f"samples={m['n_samples']}  acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  "
          f"weightedF1={m['weighted_f1']:.4f}  ckpt_epoch={m['checkpoint_epoch']}")
    print(f"{'class':14s}{'P':>8s}{'R':>8s}{'F1':>8s}{'n':>7s}")
    for c in CLASSES:
        d = m["per_class"][c]
        print(f"{c:14s}{d['precision']:8.4f}{d['recall']:8.4f}{d['f1']:8.4f}{d['support']:7d}")
    print("top confusions (true -> pred):")
    for t in m["top_confusions"]:
        print(f"  {t['true']:12s} -> {t['pred']:12s} {t['count']:4d}  ({t['rate_of_true_class']*100:.1f}%)")
    print("saved:", png, "|", run_dir / f"{out_name}_preds.npz")


if __name__ == "__main__":
    main()
