"""Train baselines on Minet v2.

Usage
-----
python src/train.py --model resnet50 --epochs 25 --lr 1e-4
python src/train.py --model dinov2_vitb14_linear --epochs 20 --lr 1e-3 --linear-probe
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from metrics import acc_and_macro_f1  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    BASELINE_DIR,
    CLASSES,
    DATA_PROCESSED,
    SEED,
)
from dataset import make_loader  # noqa: E402

# Hugging Face / Torch caches default to the standard per-user locations.
# Set HF_HOME, HF_ENDPOINT or TORCH_HOME in the environment to override.

MODEL_SPECS = {
    "resnet50": {"timm_name": "resnet50", "linear_probe": False},
    "dinov2_vitb14_linear": {"timm_name": "vit_base_patch14_dinov2.lvd142m", "linear_probe": True},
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


def build_model(timm_name: str, num_classes: int, pretrained: bool = True, head_only: bool = False):
    kwargs = {}
    if "dinov2" in timm_name:
        # DINOv2 ships with a fixed 518px positional grid; allow 224px input.
        kwargs["dynamic_img_size"] = True
    if head_only:
        return timm.create_model(timm_name, pretrained=pretrained, num_classes=0, **kwargs)
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, **kwargs)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, n_seen = 0.0, 0
    preds, targets = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler is not None):
            out = model(x)
            loss = criterion(out, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        n_seen += x.size(0)
        preds.append(out.argmax(1).detach().cpu())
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
            out = model(x)
            loss = criterion(out, y)
        total_loss += loss.item() * x.size(0)
        n_seen += x.size(0)
        preds.append(out.argmax(1).cpu())
        targets.append(y.cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    acc, f1 = acc_and_macro_f1(targets, preds, len(CLASSES))
    return total_loss / n_seen, acc, f1


@torch.no_grad()
def extract_features(backbone, loader, device):
    backbone.eval()
    feats, labels, paths = [], [], []
    for x, y, p in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            f = backbone(x)
        feats.append(f.float().cpu())
        labels.append(y)
        paths.extend(p)
    return torch.cat(feats), torch.cat(labels), paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_SPECS))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument("--linear-probe", action="store_true")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    spec = MODEL_SPECS[args.model]
    linear = args.linear_probe or spec["linear_probe"]
    run_name = args.run_name or args.model
    out_dir = BASELINE_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- hardware gate -------------------------------------------------- #
    if not torch.cuda.is_available():
        print("[ABORT] CUDA not available.", flush=True)
        sys.exit(2)
    free = free_vram_gb()
    print(f"[gpu] free VRAM before training: {free:.2f} GB", flush=True)
    if free < args.min_free_gb:
        print(
            f"[PAUSED] free VRAM {free:.2f} GB < {args.min_free_gb} GB required. "
            "Free the GPU and re-run.",
            flush=True,
        )
        sys.exit(3)

    set_seed(args.seed)
    device = torch.device("cuda")
    print(f"[run] {run_name} | timm={spec['timm_name']} | linear_probe={linear}", flush=True)

    # ---- data ----------------------------------------------------------- #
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

    criterion = nn.CrossEntropyLoss()
    log_rows = []
    t_start = time.time()

    # ==================================================================== #
    # A. linear probe on frozen features
    # ==================================================================== #
    if linear:
        backbone = build_model(spec["timm_name"], len(CLASSES), True, head_only=True).to(device)
        for p in backbone.parameters():
            p.requires_grad = False
        feat_dim = backbone.num_features
        print(f"[backbone] frozen, feature dim = {feat_dim}", flush=True)

        # deterministic (no-aug) loaders for feature extraction
        tr_eval = make_loader(DATA_PROCESSED / "train.csv", False, batch_size, args.workers)
        t0 = time.time()
        ftr, ytr, _ = extract_features(backbone, tr_eval, device)
        fva, yva, _ = extract_features(backbone, val_loader, device)
        print(f"[features] train {tuple(ftr.shape)} val {tuple(fva.shape)} in {time.time()-t0:.1f}s", flush=True)

        torch.save(
            {"ftr": ftr, "ytr": ytr, "fva": fva, "yva": yva, "feat_dim": feat_dim},
            out_dir / "features.pt",
        )

        head = nn.Linear(feat_dim, len(CLASSES)).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        bs_feat = 512
        best_f1, best_epoch, bad = -1.0, -1, 0
        scaler = None  # features are fp32; no AMP needed for a linear layer

        for epoch in range(1, args.epochs + 1):
            head.train()
            perm = torch.randperm(len(ftr))
            tot, seen = 0.0, 0
            for i in range(0, len(ftr), bs_feat):
                idx = perm[i : i + bs_feat]
                xb, yb = ftr[idx].to(device), ytr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                out = head(xb)
                loss = criterion(out, yb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
                seen += len(idx)
            sched.step()

            head.eval()
            with torch.no_grad():
                pv = head(fva.to(device)).argmax(1).cpu().numpy()
            val_acc, val_f1 = acc_and_macro_f1(yva.numpy(), pv, len(CLASSES))
            trunk_acc = acc_and_macro_f1(
                ytr.numpy(), head(ftr.to(device)).argmax(1).cpu().numpy(), len(CLASSES)
            )[0]

            log_rows.append(
                {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": tot / seen,
                 "train_acc": trunk_acc, "val_loss": float("nan"),
                 "val_acc": val_acc, "val_macro_f1": val_f1}
            )
            print(
                f"epoch {epoch:02d}/{args.epochs} lr={opt.param_groups[0]['lr']:.2e} "
                f"loss={tot/seen:.4f} train_acc={trunk_acc:.4f} "
                f"val_acc={val_acc:.4f} val_macroF1={val_f1:.4f}",
                flush=True,
            )
            if val_f1 > best_f1:
                best_f1, best_epoch, bad = val_f1, epoch, 0
                torch.save({"mode": "linear", "backbone": spec["timm_name"],
                            "head": head.state_dict(), "feat_dim": feat_dim,
                            "epoch": epoch, "val_macro_f1": val_f1}, out_dir / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"[early-stop] no improvement for {args.patience} epochs", flush=True)
                    break
    else:
        # ================================================================ #
        # B. full fine-tuning
        # ================================================================ #
        model = build_model(spec["timm_name"], len(CLASSES), True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda")
        best_f1, best_epoch, bad = -1.0, -1, 0

        for epoch in range(1, args.epochs + 1):
            try:
                tr_loss, tr_acc, tr_f1 = train_one_epoch(
                    model, train_loader, criterion, opt, scaler, device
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
            va_loss, va_acc, va_f1 = evaluate(model, val_loader, criterion, device)

            log_rows.append(
                {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": tr_loss,
                 "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc,
                 "val_macro_f1": va_f1}
            )
            print(
                f"epoch {epoch:02d}/{args.epochs} lr={opt.param_groups[0]['lr']:.2e} "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_macroF1={va_f1:.4f}",
                flush=True,
            )
            if va_f1 > best_f1:
                best_f1, best_epoch, bad = va_f1, epoch, 0
                torch.save({"mode": "finetune", "backbone": spec["timm_name"],
                            "state_dict": model.state_dict(), "epoch": epoch,
                            "val_macro_f1": va_f1}, out_dir / "best.pt")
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
        "timm_name": spec["timm_name"],
        "linear_probe": bool(linear),
        "epochs_requested": args.epochs,
        "epochs_run": len(log_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size_final": batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "train_time_sec": round(elapsed, 1),
        "amp": True,
    }
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[done] best val macro-F1={best_f1:.4f} @ epoch {best_epoch}, {elapsed/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
