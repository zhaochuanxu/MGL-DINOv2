"""Stage-3 training entry point: modern baselines + MGL-DINOv2 ablations.

Hard constraints inherited from stage 2 (do not change):
  * interpreter listed in requirements.txt
  * num_workers = 0, images served from data/processed/img256/
  * no sklearn import anywhere in this process (numpy metrics only)
  * identical data/processed/{train,val,test}.csv, seed=42, 224x224, AMP
  * model selection on val macro-F1

Usage
-----
python src/train_stage3.py --model convnext_tiny
python src/train_stage3.py --model E3_mgl_dinov2_full
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASELINE_DIR, CLASSES, DATA_PROCESSED, EXPERIMENTS, SEED  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import acc_and_macro_f1  # noqa: E402
from models_mgl import (  # noqa: E402
    LogitAdjustedCE,
    MGLDINOv2,
    count_params,
    param_groups,
)

ABLATION_DIR = EXPERIMENTS / "ablation"

# Every entry fully describes how to build + optimise + checkpoint the run.
SPECS = {
    # ---- modern strong baselines (full fine-tune) ------------------------- #
    "convnext_tiny": {
        "arch": "timm",
        "timm_name": "convnext_tiny.fb_in22k_ft_in1k",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "warmup": 0,
        "loss": "ce",
        "out_root": BASELINE_DIR,
    },
    "swin_tiny": {
        "arch": "timm",
        "timm_name": "swin_tiny_patch4_window7_224",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "warmup": 0,
        "loss": "ce",
        "out_root": BASELINE_DIR,
    },
    # Added in stage 10: the architecture used by the original Minet v2 release,
    # trained here on the pHash-group-disjoint split for a same-model /
    # different-split comparison against the published 95.76%.
    "densenet201": {
        "arch": "timm",
        "timm_name": "densenet201.tv_in1k",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "warmup": 0,
        "loss": "ce",
        "out_root": BASELINE_DIR,
    },
    # ---- progressive ablations ------------------------------------------- #
    "E1_dinov2_lora": {
        "arch": "dinov2_mgl",
        "use_mgl": False,
        "lora_lr": 2e-4,
        "head_lr": 1e-3,
        "weight_decay": 0.01,
        "warmup": 2,
        "loss": "ce",
        "out_root": ABLATION_DIR,
    },
    "E2_dinov2_lora_mgl": {
        "arch": "dinov2_mgl",
        "use_mgl": True,
        "lora_lr": 2e-4,
        "head_lr": 1e-3,
        "weight_decay": 0.01,
        "warmup": 2,
        "loss": "ce",
        "out_root": ABLATION_DIR,
    },
    "E3_mgl_dinov2_full": {
        "arch": "dinov2_mgl",
        "use_mgl": True,
        "lora_lr": 2e-4,
        "head_lr": 1e-3,
        "weight_decay": 0.01,
        "warmup": 2,
        "loss": "la_ce",
        "tau": 0.5,
        "label_smoothing": 0.05,
        "out_root": ABLATION_DIR,
    },
}


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def free_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / 1024**3


def build_model(spec: dict, num_classes: int, pretrained: bool = True):
    if spec["arch"] == "timm":
        kwargs = {"pretrained": pretrained, "num_classes": num_classes}
        # DINOv2 is natively trained at 518 px; the flag is required to accept
        # the 224 px crops used throughout this project (and to reload the
        # stage-8 full fine-tune checkpoint with strict=True).
        if "dinov2" in (spec.get("timm_name") or ""):
            kwargs["dynamic_img_size"] = True
        return timm.create_model(spec["timm_name"], **kwargs)
    return MGLDINOv2(
        num_classes=num_classes,
        use_mgl=spec.get("use_mgl", True),
        pretrained=pretrained,
    )


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, n_seen = 0.0, 0
    preds, targets = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        n_seen += x.size(0)
        preds.append(logits.argmax(1).detach().cpu())
        targets.append(y.detach().cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    acc, f1 = acc_and_macro_f1(targets, preds, len(CLASSES))
    return total_loss / n_seen, acc, f1


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n_seen = 0.0, 0
    preds, targets = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        n_seen += x.size(0)
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    acc, f1 = acc_and_macro_f1(targets, preds, len(CLASSES))
    return total_loss / n_seen, acc, f1


def build_scheduler(optimizer, epochs: int, warmup: int):
    if warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup))
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(SPECS))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    spec = SPECS[args.model]
    run_name = args.run_name or args.model
    out_dir = spec["out_root"] / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- hardware gate --------------------------------------------------- #
    if not torch.cuda.is_available():
        print("[ABORT] CUDA not available.", flush=True)
        sys.exit(2)
    free = free_vram_gb()
    print(f"[gpu] free VRAM before training: {free:.2f} GB", flush=True)
    if free < args.min_free_gb:
        print(f"[PAUSED] free VRAM {free:.2f} GB < {args.min_free_gb} GB required.", flush=True)
        sys.exit(3)

    set_seed(args.seed)
    device = torch.device("cuda")
    print(f"[run] {run_name} | arch={spec['arch']} | loss={spec['loss']}", flush=True)

    # ---- data (identical splits to stage 2) ------------------------------ #
    def loaders(bs):
        return (
            make_loader(DATA_PROCESSED / "train.csv", True, bs, args.workers),
            make_loader(DATA_PROCESSED / "val.csv", False, bs, args.workers),
        )

    batch_size = args.batch_size
    train_loader, val_loader = loaders(batch_size)
    print(
        f"[data] train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"batch={batch_size} workers={args.workers}",
        flush=True,
    )

    # ---- model ----------------------------------------------------------- #
    model = build_model(spec, len(CLASSES), pretrained=True).to(device)
    total_params, trainable_params = count_params(model)

    if spec["arch"] == "timm":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"]
        )
    else:
        optimizer = torch.optim.AdamW(
            param_groups(model, spec["lora_lr"], spec["head_lr"], spec["weight_decay"])
        )
    print(
        f"[model] total={total_params/1e6:.2f}M trainable={trainable_params/1e6:.3f}M "
        f"({100*trainable_params/total_params:.2f}%)",
        flush=True,
    )

    # ---- loss ------------------------------------------------------------ #
    if spec["loss"] == "la_ce":
        counts = pd.read_csv(DATA_PROCESSED / "train.csv")["class_id"].value_counts().sort_index()
        counts = [int(counts.get(i, 0)) for i in range(len(CLASSES))]
        criterion = LogitAdjustedCE(
            counts, tau=spec["tau"], label_smoothing=spec["label_smoothing"]
        ).to(device)
        print(f"[loss] logit-adjusted CE | tau={spec['tau']} ls={spec['label_smoothing']}", flush=True)
        print(f"[loss] train counts={counts} delta={criterion.delta.cpu().numpy().round(4)}", flush=True)
        val_criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.CrossEntropyLoss()
        val_criterion = criterion

    sched = build_scheduler(optimizer, args.epochs, spec["warmup"])
    scaler = torch.amp.GradScaler("cuda")
    best_f1, best_epoch, bad = -1.0, -1, 0
    log_rows = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        try:
            tr_loss, tr_acc, tr_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device
            )
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 16:
                raise
            print("[oom] reducing batch size 32 -> 16", flush=True)
            torch.cuda.empty_cache()
            batch_size = 16
            train_loader, val_loader = loaders(batch_size)
            continue
        sched.step()
        va_loss, va_acc, va_f1 = evaluate(model, val_loader, val_criterion, device)
        lrs = [g["lr"] for g in optimizer.param_groups]

        log_rows.append(
            {
                "epoch": epoch,
                "lr_lora_or_base": lrs[0],
                "lr_head": lrs[-1],
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "train_macro_f1": tr_f1,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "val_macro_f1": va_f1,
            }
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} lr={lrs[0]:.2e}/{lrs[-1]:.2e} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_macroF1={va_f1:.4f}",
            flush=True,
        )

        if va_f1 > best_f1:
            best_f1, best_epoch, bad = va_f1, epoch, 0
            torch.save(
                {
                    "model_name": run_name,
                    "arch": spec["arch"],
                    "timm_name": spec.get("timm_name"),
                    "use_mgl": spec.get("use_mgl", False),
                    "num_classes": len(CLASSES),
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_macro_f1": va_f1,
                    "trainable_params": trainable_params,
                    "total_params": total_params,
                },
                out_dir / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[early-stop] no improvement for {args.patience} epochs", flush=True)
                break

    elapsed = time.time() - t_start
    pd.DataFrame(log_rows).to_csv(out_dir / "train_log.csv", index=False)
    meta = {
        "run_name": run_name,
        "model": args.model,
        "arch": spec["arch"],
        "timm_name": spec.get("timm_name"),
        "use_mgl": bool(spec.get("use_mgl", False)),
        "loss": spec["loss"],
        "tau": spec.get("tau"),
        "label_smoothing": spec.get("label_smoothing"),
        "epochs_requested": args.epochs,
        "epochs_run": len(log_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "lr": spec.get("lr", spec.get("head_lr")),
        "lora_lr": spec.get("lora_lr"),
        "weight_decay": spec["weight_decay"],
        "warmup_epochs": spec["warmup"],
        "batch_size_final": batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio": trainable_params / total_params,
        "train_time_sec": round(elapsed, 1),
        "amp": True,
    }
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[done] best val macro-F1={best_f1:.4f} @ epoch {best_epoch}, {elapsed/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
