"""Same-recipe ablation: LoRA + Linear head under the exact Stage-4 Stable recipe."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, DATA_PROCESSED, EXPERIMENTS
from dataset import make_loader
from metrics import acc_and_macro_f1
from models_mgl import MGLDINOv2
from train_stage4 import CFG, ModelEMA, build_scheduler, evaluate, set_seed, train_one_epoch


class LoRALinearHeadModel(nn.Module):
    """DINOv2 + Attention LoRA + simple Linear head on [CLS] token."""
    def __init__(self, num_classes=7, lora_r=8, lora_alpha=16, lora_dropout=0.1, head_dropout=0.3):
        super().__init__()
        base = MGLDINOv2(
            num_classes=num_classes,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            head_dropout=head_dropout,
        )
        self.backbone = base.backbone
        self.drop = nn.Dropout(head_dropout)
        self.fc = nn.Linear(768, num_classes)

    def forward(self, x):
        feats = self.backbone.forward_features(x)
        if isinstance(feats, dict):
            cls_tok = feats["x_norm_clstoken"]
        else:
            cls_tok = feats[:, 0]
        return self.fc(self.drop(cls_tok))


def run_seed(seed: int, device: torch.device, out_dir: Path):
    set_seed(seed)
    train_loader = make_loader(DATA_PROCESSED / "train.csv", train=True, batch_size=CFG["batch_size"])
    val_loader = make_loader(DATA_PROCESSED / "val.csv", train=False, batch_size=CFG["batch_size"])
    test_loader = make_loader(DATA_PROCESSED / "test.csv", train=False, batch_size=CFG["batch_size"])

    model = LoRALinearHeadModel(
        num_classes=len(CLASSES),
        lora_r=CFG["lora_r"],
        lora_alpha=CFG["lora_alpha"],
        lora_dropout=CFG["lora_dropout"],
        head_dropout=CFG["head_dropout"],
    ).to(device)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": CFG["lora_lr"]},
            {"params": head_params, "lr": CFG["head_lr"]},
        ],
        weight_decay=CFG["weight_decay"],
    )
    scheduler = build_scheduler(optimizer, CFG["epochs"], CFG["warmup"])
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=CFG["ema_decay"])

    best_f1, best_ep, no_imp = -1.0, 0, 0
    best_sd = None
    t0 = time.time()

    for ep in range(1, CFG["epochs"] + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, scaler, ema, device)
        scheduler.step()

        # evaluate EMA weights
        live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema.copy_to(model)
        _, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_ep = ep
            no_imp = 0
            best_sd = ema.merged_state_dict(model)
        else:
            no_imp += 1
        model.load_state_dict(live_sd)

        if no_imp >= CFG["patience"]:
            break

    model.load_state_dict(best_sd)
    _, test_acc, test_f1 = evaluate(model, test_loader, criterion, device)
    elapsed = (time.time() - t0) / 60.0
    print(f"[Seed {seed}] best_ep={best_ep}, test_acc={test_acc:.4f}, test_macro_f1={test_f1:.4f}, time={elapsed:.1f}m")
    return {"seed": seed, "best_ep": best_ep, "test_acc": float(test_acc), "test_macro_f1": float(test_f1), "time_min": float(elapsed)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = EXPERIMENTS / "stage4_linear_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [run_seed(s, device, out_dir) for s in [42, 100, 2024]]
    accs = [r["test_acc"] for r in results]
    f1s = [r["test_macro_f1"] for r in results]
    summary = {
        "runs": results,
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs, ddof=1)),
        "mean_macro_f1": float(np.mean(f1s)),
        "std_macro_f1": float(np.std(f1s, ddof=1)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary: Acc={summary['mean_acc']:.4f}+/-{summary['std_acc']:.4f}, Macro-F1={summary['mean_macro_f1']:.4f}+/-{summary['std_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
