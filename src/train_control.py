"""Stage-8 control experiments for the pre-submission revision.

Two runs, each isolating one confound that reviewers would otherwise raise:

Control A -- ``random_split``
    Same images (n = 5,419), same architecture, same "Stable" recipe, but the
    split is a plain image-level stratified 70/15/15 draw (seed 42) instead of
    the near-duplicate-group split.  Because 76.4% of the images sit in
    multi-image components, this draw necessarily places near-duplicates in
    both train and test, which is exactly how the published Minet v2 numbers
    were produced.  The test score therefore measures *leakage-inflated*
    performance; subtracting the group-split score quantifies the inflation.

Control B -- ``full_ft``
    Full fine-tuning of the DINOv2 ViT-B/14 backbone (100% of 86.59 M
    parameters) on the leakage-free group split, with the same loss, EMA and
    schedule family as the Stable recipe.  This separates "DINOv2 pretraining"
    from "LoRA adaptation": if LoRA at 1.20% of the parameters matches this run,
    the parameter-efficiency claim is causal rather than confounded.

Engineering constraints (unchanged from stages 2-4)
---------------------------------------------------
pinned interpreter (see requirements.txt), num_workers = 0, img256 cache,
AMP, no sklearn import in this process, model selection on val macro-F1.

Usage
-----
python src/train_control.py --task random_split
python src/train_control.py --task full_ft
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
from config import CLASSES, DATA_PROCESSED, EXPERIMENTS  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import acc_and_macro_f1  # noqa: E402
from models_mgl import MGLDINOv2, count_params, param_groups  # noqa: E402
from train_stage4 import (  # noqa: E402
    CFG,
    ModelEMA,
    build_scheduler,
    evaluate,
    set_seed,
    train_one_epoch,
)

CONTROL_DIR = EXPERIMENTS / "controls"
RANDOM_SPLIT_DIR = DATA_PROCESSED / "control_random_split"
FULL_FT_TIMM = "vit_base_patch14_dinov2.lvd142m"


# --------------------------------------------------------------------------- #
# Control A: image-level stratified random split
# --------------------------------------------------------------------------- #
def build_random_split(seed: int = 42, ratios=(0.70, 0.15, 0.15)) -> dict:
    """Plain stratified random split over the same 5,419 audited images.

    Deliberately *not* group-aware: that is the point of the control.
    """
    frames = [pd.read_csv(DATA_PROCESSED / f"{s}.csv") for s in ("train", "val", "test")]
    df = pd.concat(frames, ignore_index=True)
    assert len(df) == 5419, f"expected 5,419 audited images, got {len(df)}"

    # deterministic row order inside each class, then one permutation per class
    df = df.sort_values(["class_id", "filepath"]).reset_index(drop=True)
    rng = np.random.RandomState(seed)
    parts = {"train": [], "val": [], "test": []}
    for cls in CLASSES:
        idx = df.index[df["label"] == cls].to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_tr = int(round(ratios[0] * n))
        n_va = int(round(ratios[1] * n))
        parts["train"].append(idx[:n_tr])
        parts["val"].append(idx[n_tr:n_tr + n_va])
        parts["test"].append(idx[n_tr + n_va:])

    RANDOM_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for s, chunks in parts.items():
        sub = df.loc[np.concatenate(chunks)].copy()
        sub = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        sub[["filepath", "label", "class_id", "group_id"]].to_csv(
            RANDOM_SPLIT_DIR / f"{s}.csv", index=False
        )
        out[s] = sub
    return out


def quantify_leakage(splits: dict) -> dict:
    """How much of the random test set shares a near-duplicate group with train."""
    tr = set(splits["train"]["group_id"].tolist())
    te = splits["test"]
    hit = te["group_id"].isin(tr)
    return {
        "test_images": int(len(te)),
        "test_images_with_train_duplicate": int(hit.sum()),
        "fraction_of_test_leaked": round(float(hit.mean()), 4),
        "test_groups": int(te["group_id"].nunique()),
    }


# --------------------------------------------------------------------------- #
# Control B: full fine-tuning of the whole ViT
# --------------------------------------------------------------------------- #
def build_full_ft_model(num_classes: int):
    model = timm.create_model(
        FULL_FT_TIMM, pretrained=True, num_classes=num_classes, dynamic_img_size=True
    )
    for p in model.parameters():
        p.requires_grad = True
    return model


def full_ft_param_groups(model, backbone_lr: float, head_lr: float, weight_decay: float):
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    backbone, head = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (head if id(p) in head_ids else backbone).append(p)
    return [
        {"params": backbone, "lr": backbone_lr, "weight_decay": weight_decay, "name": "backbone"},
        {"params": head, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
    ]


def train_epoch_accum(model, loader, criterion, optimizer, scaler, ema, device, accum_steps=1,
                      clip_grad=1.0):
    model.train()
    total_loss, n_seen = 0.0, 0
    preds, targets = [], []
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y, _) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(x)
            loss = criterion(logits, y) / accum_steps
        scaler.scale(loss).backward()
        if step % accum_steps == 0 or step == len(loader):
            if clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
        total_loss += loss.item() * accum_steps * x.size(0)
        n_seen += x.size(0)
        preds.append(logits.argmax(1).detach().cpu())
        targets.append(y.detach().cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    acc, f1 = acc_and_macro_f1(targets, preds, len(CLASSES))
    return total_loss / n_seen, acc, f1


# --------------------------------------------------------------------------- #
# Shared driver
# --------------------------------------------------------------------------- #
def run_training(task: str, args):
    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir = CONTROL_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if task == "random_split":
        splits = build_random_split(seed=args.seed)
        leak = quantify_leakage(splits)
        csv_dir = RANDOM_SPLIT_DIR
        print(f"[control-A] leakage in random split: {leak}", flush=True)
    else:
        csv_dir = DATA_PROCESSED
        leak = None
        print("[control-B] full fine-tune on the leakage-free group split", flush=True)

    print(
        f"[data] " + " ".join(
            f"{s}={len(pd.read_csv(csv_dir / f'{s}.csv'))}" for s in ("train", "val", "test")
        ),
        flush=True,
    )

    def loaders(bs):
        return (
            make_loader(csv_dir / "train.csv", True, bs, args.workers),
            make_loader(csv_dir / "val.csv", False, bs, args.workers),
        )

    batch_size, accum = args.batch_size, 1
    train_loader, val_loader = loaders(batch_size)

    if task == "random_split":
        model = MGLDINOv2(
            num_classes=len(CLASSES), use_mgl=True, pretrained=True,
            lora_r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
            lora_dropout=CFG["lora_dropout"], head_dropout=CFG["head_dropout"],
        ).to(device)
        optimizer = torch.optim.AdamW(
            param_groups(model, CFG["lora_lr"], CFG["head_lr"], CFG["weight_decay"])
        )
        arch, timm_name, use_mgl = "dinov2_mgl", None, True
    else:
        model = build_full_ft_model(len(CLASSES)).to(device)
        optimizer = torch.optim.AdamW(
            full_ft_param_groups(model, args.backbone_lr, args.head_lr, CFG["weight_decay"])
        )
        arch, timm_name, use_mgl = "timm", FULL_FT_TIMM, False

    total_params, trainable_params = count_params(model)
    print(
        f"[model] total={total_params/1e6:.2f}M trainable={trainable_params/1e6:.3f}M "
        f"({100*trainable_params/total_params:.2f}%)",
        flush=True,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    val_criterion = nn.CrossEntropyLoss()
    sched = build_scheduler(optimizer, args.epochs, CFG["warmup"])
    scaler = torch.amp.GradScaler("cuda")
    ema = ModelEMA(model, decay=CFG["ema_decay"])

    best_f1, best_epoch, bad = -1.0, -1, 0
    log_rows, t_start = [], time.time()

    for epoch in range(1, args.epochs + 1):
        try:
            if task == "random_split":
                tr_loss, tr_acc, tr_f1 = train_one_epoch(
                    model, train_loader, criterion, optimizer, scaler, ema, device
                )
            else:
                tr_loss, tr_acc, tr_f1 = train_epoch_accum(
                    model, train_loader, criterion, optimizer, scaler, ema, device,
                    accum_steps=accum, clip_grad=args.clip_grad,
                )
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 16:
                raise
            print("[oom] batch 32 -> 16 with gradient accumulation 2", flush=True)
            torch.cuda.empty_cache()
            batch_size, accum = 16, 2
            train_loader, val_loader = loaders(batch_size)
            continue
        sched.step()

        va_loss, va_acc, va_f1 = evaluate(model, val_loader, val_criterion, device)
        live = {n: p.detach().clone() for n, p in model.named_parameters() if n in ema.shadow}
        ema.copy_to(model)
        e_va_loss, e_va_acc, e_va_f1 = evaluate(model, val_loader, val_criterion, device)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in live:
                    p.copy_(live[n])

        lrs = [g["lr"] for g in optimizer.param_groups]
        log_rows.append({
            "epoch": epoch, "lr_backbone": lrs[0], "lr_head": lrs[-1],
            "train_loss": tr_loss, "train_acc": tr_acc, "train_macro_f1": tr_f1,
            "val_loss_live": va_loss, "val_acc_live": va_acc, "val_macro_f1_live": va_f1,
            "val_loss_ema": e_va_loss, "val_acc_ema": e_va_acc, "val_macro_f1_ema": e_va_f1,
        })
        print(
            f"epoch {epoch:02d}/{args.epochs} lr={lrs[0]:.2e}/{lrs[-1]:.2e} "
            f"train_acc={tr_acc:.4f} | live F1={va_f1:.4f} | EMA F1={e_va_f1:.4f}",
            flush=True,
        )

        if e_va_f1 > best_f1:
            best_f1, best_epoch, bad = e_va_f1, epoch, 0
            torch.save({
                "model_name": args.run_name,
                "arch": arch,
                "timm_name": timm_name,
                "use_mgl": use_mgl,
                "num_classes": len(CLASSES),
                "state_dict": ema.merged_state_dict(model),
                "epoch": epoch,
                "val_macro_f1": e_va_f1,
                "val_macro_f1_live": va_f1,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "ema_decay": CFG["ema_decay"],
                "seed": args.seed,
            }, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[early-stop] no improvement for {args.patience} epochs", flush=True)
                break

    elapsed = time.time() - t_start
    pd.DataFrame(log_rows).to_csv(out_dir / "train_log.csv", index=False)
    meta = {
        "run_name": args.run_name,
        "task": task,
        "arch": arch,
        "timm_name": timm_name,
        "use_mgl": use_mgl,
        "seed": args.seed,
        "split": "image_level_random" if task == "random_split" else "group_leakage_free",
        "split_dir": str(csv_dir),
        "leakage_audit": leak,
        "epochs_requested": args.epochs,
        "epochs_run": len(log_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1_ema": best_f1,
        "label_smoothing": CFG["label_smoothing"],
        "ema_decay": CFG["ema_decay"],
        "warmup_epochs": CFG["warmup"],
        "weight_decay": CFG["weight_decay"],
        "lora_lr": CFG["lora_lr"] if task == "random_split" else None,
        "backbone_lr": args.backbone_lr if task == "full_ft" else None,
        "head_lr": CFG["head_lr"] if task == "random_split" else args.head_lr,
        "batch_size_final": batch_size,
        "grad_accum": accum,
        "clip_grad": args.clip_grad if task == "full_ft" else None,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio": trainable_params / total_params,
        "train_time_sec": round(elapsed, 1),
        "amp": True,
        "workers": args.workers,
    }
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[done] {task}: best EMA val macro-F1={best_f1:.4f} @ ep{best_epoch}, "
          f"{elapsed/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["random_split", "full_ft"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--patience", type=int, default=CFG["patience"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    ap.add_argument("--split-only", action="store_true", help="build the random split and exit")
    args = ap.parse_args()

    if args.run_name is None:
        args.run_name = (
            "mgl_stable_random_split" if args.task == "random_split" else "dinov2_vitb14_full_ft"
        )

    if args.split_only:
        splits = build_random_split(seed=args.seed)
        print(json.dumps(quantify_leakage(splits), indent=2))
        print({s: len(d) for s, d in splits.items()})
        return

    if not torch.cuda.is_available():
        print("[ABORT] CUDA not available.", flush=True)
        sys.exit(2)
    free, _ = torch.cuda.mem_get_info()
    free /= 1024 ** 3
    print(f"[gpu] free VRAM before training: {free:.2f} GB", flush=True)
    if free < args.min_free_gb:
        print(f"[PAUSED] free VRAM {free:.2f} GB < {args.min_free_gb} GB", flush=True)
        sys.exit(3)

    run_training(args.task, args)


if __name__ == "__main__":
    main()
