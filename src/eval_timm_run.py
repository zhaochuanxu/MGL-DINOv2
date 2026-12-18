"""Evaluate a timm fine-tune run and dump ``metrics_test.json`` + ``test_preds.npz``.

``train_stage3.py`` writes ``best.pt``/``train_meta.json`` only; the baselines
evaluated in earlier stages had their predictions dumped separately.  This script
closes that gap for a run trained by ``train_stage3.py`` (used here for
DenseNet-201), keeping the artefact schema identical to the other baselines so
that ``cluster_bootstrap.py`` can consume it unchanged.

Usage
-----
python src/eval_timm_run.py --run-name densenet201
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASELINE_DIR, CLASSES, DATA_PROCESSED  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import compute_metrics  # noqa: E402

# Hugging Face / Torch caches default to the standard per-user locations.
# Set HF_HOME or TORCH_HOME to override.  HF_HUB_OFFLINE is not forced so a
# fresh environment can download the backbone when it is not cached yet.


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs, targets, paths = [], [], []
    for x, y, p in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(x)
        probs.append(torch.softmax(out.float(), dim=1).cpu())
        targets.append(y)
        paths.extend(p)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy(), paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    run_dir = BASELINE_DIR / args.run_name
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    timm_name = ckpt["timm_name"]
    num_classes = ckpt["num_classes"]
    print(f"[ckpt] {timm_name} | epoch {ckpt['epoch']} | val macro-F1 {ckpt['val_macro_f1']:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(timm_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)

    loader = make_loader(DATA_PROCESSED / f"{args.split}.csv", False,
                         args.batch_size, args.workers)
    probs, targets, paths = predict_probs(model, loader, device)
    preds = probs.argmax(1)

    m = compute_metrics(targets, preds, CLASSES)
    payload = {
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["macro_f1"]),
        "weighted_f1": float(m["weighted_f1"]),
        "per_class": m["per_class"],
        "confusion_matrix": np.asarray(m["confusion_matrix"]).tolist(),
        "split": args.split,
        "n_images": int(len(targets)),
        "run_name": args.run_name,
        "checkpoint_epoch": int(ckpt["epoch"]),
    }
    (run_dir / f"metrics_{args.split}.json").write_text(json.dumps(payload, indent=2),
                                                        encoding="utf-8")
    np.savez_compressed(
        run_dir / f"{args.split}_preds.npz",
        probs=probs.astype(np.float32),
        preds=preds.astype(np.int64),
        targets=targets.astype(np.int64),
        filepaths=np.asarray(paths),
        class_names=np.asarray(CLASSES),
    )
    print(f"[done] acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
          f"wF1={m['weighted_f1']:.4f} n={len(targets)}")
    print(json.dumps({k: round(v["f1"], 4) for k, v in m["per_class"].items()}, indent=2))


if __name__ == "__main__":
    main()
