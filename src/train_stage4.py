"""MGL-DINOv2-Stable: EMA + low-LR stabilisation (stage 4).

Fixes the two pathologies found in stage 3:
  * val macro-F1 peaked at epoch 2-3 (end of warmup) then over-fitted hard;
  * Logit-Adjusted CE gave a negative delta.

Changes vs E2_dinov2_lora_mgl:
  - LoRA lr 2e-4 -> 5e-5, head lr 1e-3 -> 3e-4, weight_decay 0.01 -> 0.05
  - warmup 2 -> 1 epoch, patience 7 -> 8
  - CrossEntropyLoss(label_smoothing=0.1), no prior bias at all
  - EMA(decay=0.995) over the trainable params; model selection *and* final test
    use the EMA weights.

Only trainable params are tracked by EMA (1.05 M floats), so the per-step cost
is negligible compared with the 87 M frozen backbone.

Usage
-----
python src/train_stage4.py --seed 42
python src/train_stage4.py --seed 100 --run-name mgl_stable_s100
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, DATA_PROCESSED, EXPERIMENTS, SEED  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import acc_and_macro_f1  # noqa: E402
from models_mgl import MGLDINOv2, count_params, param_groups  # noqa: E402

STAGE4_DIR = EXPERIMENTS / "stage4"

# frozen hyper-parameters of the "Stable" recipe
CFG = dict(
    lora_lr=5e-5,
    head_lr=3e-4,
    weight_decay=0.05,
    warmup=1,
    epochs=25,
    patience=8,
    batch_size=32,
    label_smoothing=0.1,
    ema_decay=0.995,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    head_dropout=0.3,
)


class ModelEMA:
    """Exponential moving average over *trainable* parameters only."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        # ramp the effective decay early on so the average is not anchored to init
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name])

    def merged_state_dict(self, model: nn.Module) -> dict:
        """Full state dict with the trainable entries replaced by their EMA."""
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for name, tensor in self.shadow.items():
            if name in sd:
                sd[name] = tensor.detach().clone()
        return sd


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


def build_scheduler(optimizer, epochs: int, warmup: int):
    if warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup))
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])


def train_one_epoch(model, loader, criterion, optimizer, scaler, ema, device):
    model.train()
    total_loss, n_seen = 0.0, 0
    preds, targets = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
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
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--patience", type=int, default=CFG["patience"])
    ap.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument(
        "--random-init", action="store_true",
        help="Use a randomly initialised backbone instead of pretrained DINOv2 "
             "(for the CPU smoke test only; do not use for paper results)",
    )
    args = ap.parse_args()

    run_name = args.run_name or f"mgl_stable_s{args.seed}"
    out_dir = STAGE4_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        free = free_vram_gb()
        print(f"[gpu] free VRAM before training: {free:.2f} GB", flush=True)
        if free < args.min_free_gb:
            print(f"[PAUSED] free VRAM {free:.2f} GB < {args.min_free_gb} GB required.", flush=True)
            sys.exit(3)
    else:
        print("[warn] CUDA not available; running on CPU (smoke tests only).", flush=True)

    set_seed(args.seed)
    device = torch.device("cuda" if use_cuda else "cpu")
    pretrained = not args.random_init
    print(f"[run] {run_name} | seed={args.seed} | MGL-DINOv2-Stable "
          f"| pretrained={pretrained} | device={device.type}", flush=True)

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

    model = MGLDINOv2(
        num_classes=len(CLASSES), use_mgl=True, pretrained=pretrained,
        lora_r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
        lora_dropout=CFG["lora_dropout"], head_dropout=CFG["head_dropout"],
    ).to(device)
    total_params, trainable_params = count_params(model)

    optimizer = torch.optim.AdamW(
        param_groups(model, CFG["lora_lr"], CFG["head_lr"], CFG["weight_decay"])
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    val_criterion = nn.CrossEntropyLoss()
    sched = build_scheduler(optimizer, args.epochs, CFG["warmup"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=CFG["ema_decay"])

    print(
        f"[model] total={total_params/1e6:.2f}M trainable={trainable_params/1e6:.3f}M "
        f"({100*trainable_params/total_params:.2f}%)",
        flush=True,
    )
    print(
        f"[opt] lora_lr={CFG['lora_lr']} head_lr={CFG['head_lr']} wd={CFG['weight_decay']} "
        f"warmup={CFG['warmup']} ls={CFG['label_smoothing']} ema={CFG['ema_decay']}",
        flush=True,
    )

    best_f1, best_epoch, bad = -1.0, -1, 0
    log_rows = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        try:
            tr_loss, tr_acc, tr_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, ema, device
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

        # live weights
        va_loss, va_acc, va_f1 = evaluate(model, val_loader, val_criterion, device)
        # EMA weights
        live_backup = {n: p.detach().clone() for n, p in model.named_parameters()
                       if n in ema.shadow}
        ema.copy_to(model)
        e_va_loss, e_va_acc, e_va_f1 = evaluate(model, val_loader, val_criterion, device)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in live_backup:
                    p.copy_(live_backup[n])

        lrs = [g["lr"] for g in optimizer.param_groups]
        log_rows.append(
            {
                "epoch": epoch, "lr_lora": lrs[0], "lr_head": lrs[-1],
                "train_loss": tr_loss, "train_acc": tr_acc, "train_macro_f1": tr_f1,
                "val_loss_live": va_loss, "val_acc_live": va_acc, "val_macro_f1_live": va_f1,
                "val_loss_ema": e_va_loss, "val_acc_ema": e_va_acc, "val_macro_f1_ema": e_va_f1,
            }
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} lr={lrs[0]:.2e}/{lrs[-1]:.2e} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"live: acc={va_acc:.4f} F1={va_f1:.4f} | "
            f"EMA: acc={e_va_acc:.4f} F1={e_va_f1:.4f}",
            flush=True,
        )

        if e_va_f1 > best_f1:
            best_f1, best_epoch, bad = e_va_f1, epoch, 0
            torch.save(
                {
                    "model_name": run_name,
                    "arch": "dinov2_mgl",
                    "timm_name": None,
                    "use_mgl": True,
                    "num_classes": len(CLASSES),
                    "state_dict": ema.merged_state_dict(model),
                    "epoch": epoch,
                    "val_macro_f1": e_va_f1,
                    "val_macro_f1_live": va_f1,
                    "trainable_params": trainable_params,
                    "total_params": total_params,
                    "ema_decay": CFG["ema_decay"],
                    "seed": args.seed,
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

    # final EMA block weights, to check whether they leave the uniform init
    ema.copy_to(model)
    with torch.no_grad():
        block_w = torch.softmax(model.head.block_w, dim=0).cpu().numpy().round(4).tolist()
    live_at_best = next(
        (r["val_macro_f1_live"] for r in log_rows if r["epoch"] == best_epoch), None
    )

    meta = {
        "run_name": run_name,
        "model": "mgl_dinov2_stable",
        "arch": "dinov2_mgl",
        "use_mgl": True,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "epochs_run": len(log_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1_ema": best_f1,
        "best_val_macro_f1_live": live_at_best,
        "lora_lr": CFG["lora_lr"],
        "head_lr": CFG["head_lr"],
        "weight_decay": CFG["weight_decay"],
        "warmup_epochs": CFG["warmup"],
        "label_smoothing": CFG["label_smoothing"],
        "ema_decay": CFG["ema_decay"],
        "loss": "ce_label_smoothing",
        "logit_adjustment": False,
        "batch_size_final": batch_size,
        "workers": args.workers,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio": trainable_params / total_params,
        "final_block_weights": block_w,
        "train_time_sec": round(elapsed, 1),
        "amp": device.type == "cuda",
        "pretrained": pretrained,
        "device": device.type,
    }
    with open(out_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[done] best EMA val macro-F1={best_f1:.4f} @ epoch {best_epoch}, "
        f"{elapsed/60:.1f} min | final block_w={block_w}",
        flush=True,
    )


if __name__ == "__main__":
    main()
