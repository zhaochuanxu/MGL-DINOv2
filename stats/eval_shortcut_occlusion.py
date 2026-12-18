"""Multi-region equal-area (20%) occlusion control test for MGL-DINOv2-Stable.

Audit revision: results are keyed by seed, the random equal-area rectangle is
repeated 20 times per weight, and a bright/low-saturation bottom-strip subset is
reported separately.  Occluded pixels are set to 0.0 in the ImageNet-normalised
tensor, which equals filling with the ImageNet mean RGB colour (the value the
normalisation maps to zero).  No retraining is performed.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    CLASSES,
    DATA_PROCESSED,
    EXPERIMENTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT,
)
from dataset import make_loader  # noqa: E402
from metrics import acc_and_macro_f1  # noqa: E402
from models_mgl import MGLDINOv2  # noqa: E402

SEED_CKPTS = {
    42: EXPERIMENTS / "stage4" / "mgl_stable_s42" / "best.pt",
    100: EXPERIMENTS / "stage4" / "mgl_stable_s100" / "best.pt",
    2024: EXPERIMENTS / "stage4" / "mgl_stable_s2024" / "best.pt",
}

FIXED_MODES = ["bottom_20", "top_20", "left_20", "right_20", "border_20"]
RANDOM_REPEATS = 20
RANDOM_RNG_SEED = 42
# pixel rule for the suspected-label-card subset (applied to the 224x224 eval input)
BRIGHT_V_MIN = 0.85
LOWS_S_MAX = 0.12
SUBSET_FRAC_THRESHOLD = 0.20


def apply_occlusion(x: torch.Tensor, mode: str, rng: np.random.Generator = None) -> torch.Tensor:
    if mode == "none":
        return x
    x = x.clone()
    _, _, H, W = x.shape
    if mode == "bottom_20":
        cut = int(round(H * 0.80))
        x[:, :, cut:, :] = 0.0
    elif mode == "top_20":
        cut = int(round(H * 0.20))
        x[:, :, :cut, :] = 0.0
    elif mode == "left_20":
        cut = int(round(W * 0.20))
        x[:, :, :, :cut] = 0.0
    elif mode == "right_20":
        cut = int(round(W * 0.80))
        x[:, :, :, cut:] = 0.0
    elif mode == "border_20":
        # central 80% area => side = sqrt(0.80) ~= 0.8944 => border = (1 - 0.8944)/2 ~= 0.0528
        b_h = int(round(H * (1.0 - math.sqrt(0.80)) / 2.0))
        b_w = int(round(W * (1.0 - math.sqrt(0.80)) / 2.0))
        x[:, :, :b_h, :] = 0.0
        x[:, :, H - b_h :, :] = 0.0
        x[:, :, :, :b_w] = 0.0
        x[:, :, :, W - b_w :] = 0.0
    elif mode == "random_20":
        rh = int(round(H * math.sqrt(0.20)))
        rw = int(round(W * math.sqrt(0.20)))
        top = int(rng.integers(0, H - rh + 1))
        left = int(rng.integers(0, W - rw + 1))
        x[:, :, top : top + rh, left : left + rw] = 0.0
    return x


@torch.no_grad()
def eval_mode(model, loader, device, mode: str, rng=None):
    preds, targets = [], []
    for x, y, _ in loader:
        x = apply_occlusion(x, mode, rng=rng).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        preds.append(logits.argmax(1).cpu())
        targets.append(y)
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    acc, f1 = acc_and_macro_f1(targets, preds, len(CLASSES))
    return float(acc), float(f1), preds


@torch.no_grad()
def bright_bottom20_stats(loader):
    """Fraction of bright, low-saturation pixels in the bottom 20% strip of the
    224x224 eval image (after Resize, before normalisation), via HSV thresholds
    V >= 0.85 and S <= 0.12."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    fracs, rels, ys = [], [], []
    for x, y, paths in loader:
        arr = (x.numpy() * std + mean).transpose(0, 2, 3, 1)
        for i in range(arr.shape[0]):
            img = np.clip(arr[i], 0.0, 1.0).astype(np.float32)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            H = hsv.shape[0]
            cut = int(round(H * 0.80))
            strip = hsv[cut:, :, :]
            S, V = strip[:, :, 1], strip[:, :, 2]
            fracs.append(float(((V >= BRIGHT_V_MIN) & (S <= LOWS_S_MAX)).mean()))
            rels.append(str(paths[i]))
            ys.append(int(y[i]))
    return np.asarray(fracs), rels, np.asarray(ys)


def load_test_image(rel: str):
    cached = DATA_PROCESSED / "img256" / (rel + ".jpg")
    path = cached if cached.exists() else (PROJECT_ROOT / rel)
    with Image.open(path) as im:
        return im.convert("RGB").resize((224, 224), Image.BILINEAR)


def make_montage(items, out_path: Path, tile: int = 200, cols: int = 6):
    n = len(items)
    if n == 0:
        return
    rows = int(math.ceil(n / cols))
    cap_h = 54
    header = 30
    W = cols * tile
    H = header + rows * (tile + cap_h)
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 8), "Bright/low-saturation bottom-20% subset, top 30 by fraction (224x224)", fill=(0, 0, 0))
    for i, it in enumerate(items):
        r, c = divmod(i, cols)
        x0 = c * tile
        y0 = header + r * (tile + cap_h)
        img = load_test_image(it["rel"]).resize((tile, tile), Image.BILINEAR)
        canvas.paste(img, (x0, y0))
        draw.text((x0 + 4, y0 + tile + 2), f"frac={it['frac']:.3f} true={it['label']}", fill=(0, 0, 0))
        draw.text((x0 + 4, y0 + tile + 16), f"orig={it['pred_orig']} -> occ={it['pred_bottom20']}", fill=(0, 0, 0))
        draw.text((x0 + 4, y0 + tile + 30), Path(it["rel"]).name[:30], fill=(60, 60, 60))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2024])
    ap.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results" / "stats"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    test_loader = make_loader(
        DATA_PROCESSED / "test.csv", train=False, batch_size=args.batch_size, workers=args.workers
    )

    # heuristic subset statistics (model-independent)
    fracs, rels, y_all = bright_bottom20_stats(test_loader)
    subset_mask = fracs >= SUBSET_FRAC_THRESHOLD
    subset_idx = np.where(subset_mask)[0]
    print(f"bright/low-sat bottom-20% subset: n={int(subset_mask.sum())}/{len(fracs)} "
          f"at frac>={SUBSET_FRAC_THRESHOLD}", flush=True)
    robustness = {
        f"frac_ge_{t:.2f}_n": int((fracs >= t).sum()) for t in (0.10, 0.20, 0.30, 0.50)
    }

    results = {
        "meta": {
            "description": "Equal-area 20% occlusion control for MGL-DINOv2-Stable, 3 seeds; no retraining.",
            "weights_relative_to_project_root": {
                str(s): str(SEED_CKPTS[s].relative_to(PROJECT_ROOT)).replace("\\", "/") for s in args.seeds
            },
            "occlusion_fill": "0.0 in ImageNet-normalised tensor = ImageNet mean RGB colour",
            "fixed_modes": FIXED_MODES,
            "random_20_repeats": RANDOM_REPEATS,
            "random_20_rng_seed": RANDOM_RNG_SEED,
            "bright_low_sat_rule": (
                f"pixel in bottom 20% strip (224x224 eval input, after Resize) with HSV V>={BRIGHT_V_MIN} "
                f"and S<={LOWS_S_MAX}; subset = images with fraction >= {SUBSET_FRAC_THRESHOLD}"
            ),
            "bright_subset_counts_at_thresholds": robustness,
            "test_csv": "data/test.csv",
            "n_test": int(len(fracs)),
        },
        "seeds": {},
    }

    csv_rows = []

    for seed in args.seeds:
        ckpt = SEED_CKPTS[seed]
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        rel_ckpt = str(ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/")
        model = MGLDINOv2(
            num_classes=len(CLASSES), lora_r=8, lora_alpha=16, lora_dropout=0.1, head_dropout=0.3,
            pretrained=False,
        )
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        ckpt_epoch = ck.get("epoch")
        print(f"\n=== seed {seed} | {rel_ckpt} | epoch {ckpt_epoch} ===", flush=True)

        acc0, f10, preds0 = eval_mode(model, test_loader, device, "none")
        orig = {"acc": acc0, "macro_f1": f10}
        print(f"orig: Acc={acc0:.4f} F1={f10:.4f}", flush=True)

        occ = {}
        for m in FIXED_MODES:
            acc, f1, preds = eval_mode(model, test_loader, device, m)
            n_changed = int(np.sum(preds != preds0))
            occ[m] = {
                "acc": acc,
                "macro_f1": f1,
                "delta_acc": acc - acc0,
                "delta_f1": f1 - f10,
                "n_changed": n_changed,
                "n_changed_pct": round(100.0 * n_changed / len(preds0), 3),
            }
            print(f"  {m:10s}: Acc={acc:.4f} ({acc-acc0:+.4f}) F1={f1:.4f} ({f1-f10:+.4f}) changed={n_changed}", flush=True)

        # random equal-area rectangle, 20 repeats, fresh RNG per weight
        rng = np.random.default_rng(RANDOM_RNG_SEED)
        ra, rf, rc = [], [], []
        for _ in range(RANDOM_REPEATS):
            acc, f1, preds = eval_mode(model, test_loader, device, "random_20", rng=rng)
            ra.append(acc)
            rf.append(f1)
            rc.append(int(np.sum(preds != preds0)))
        mean_acc, mean_f1, mean_chg = float(np.mean(ra)), float(np.mean(rf)), float(np.mean(rc))
        occ["random_20"] = {
            "acc": mean_acc,
            "macro_f1": mean_f1,
            "delta_acc": mean_acc - acc0,
            "delta_f1": mean_f1 - f10,
            "n_changed": mean_chg,
            "n_changed_pct": round(100.0 * mean_chg / len(preds0), 3),
            "n_repeats": RANDOM_REPEATS,
            "acc_std": float(np.std(ra, ddof=1)),
            "macro_f1_std": float(np.std(rf, ddof=1)),
            "per_repeat": [
                {"repeat": i + 1, "acc": a, "macro_f1": f, "n_changed": int(c)}
                for i, (a, f, c) in enumerate(zip(ra, rf, rc))
            ],
        }
        print(f"  {'random_20':10s}: Acc={mean_acc:.4f} ({mean_acc-acc0:+.4f}) F1={mean_f1:.4f} "
              f"({mean_f1-f10:+.4f}) changed={mean_chg:.1f} (x{RANDOM_REPEATS} mean)", flush=True)

        # re-evaluate bottom_20 predictions for subset analysis (same deterministic result)
        _, _, preds_bottom = eval_mode(model, test_loader, device, "bottom_20")
        y_sub = y_all[subset_idx]
        acc_sub_orig, f1_sub_orig = acc_and_macro_f1(y_sub, preds0[subset_idx], len(CLASSES))
        acc_sub_occ, f1_sub_occ = acc_and_macro_f1(y_sub, preds_bottom[subset_idx], len(CLASSES))
        sub_changed = int(np.sum(preds_bottom[subset_idx] != preds0[subset_idx]))
        subset_res = {
            "rule": results["meta"]["bright_low_sat_rule"],
            "n_subset": int(len(subset_idx)),
            "n_test": int(len(fracs)),
            "subset_fraction_of_test": round(len(subset_idx) / len(fracs), 4),
            "orig_acc": float(acc_sub_orig),
            "orig_macro_f1": float(f1_sub_orig),
            "bottom_20_acc": float(acc_sub_occ),
            "bottom_20_macro_f1": float(f1_sub_occ),
            "delta_acc": float(acc_sub_occ - acc_sub_orig),
            "delta_macro_f1": float(f1_sub_occ - f1_sub_orig),
            "n_changed": sub_changed,
            "n_changed_pct": round(100.0 * sub_changed / max(1, len(subset_idx)), 3),
            "counts_at_thresholds": robustness,
        }
        # all subset rows for inspection
        sub_df_rows = []
        for j, idx in enumerate(subset_idx):
            sub_df_rows.append({
                "rel_path": rels[idx],
                "class_id": int(y_all[idx]),
                "label": CLASSES[int(y_all[idx])],
                "pred_orig": CLASSES[int(preds0[idx])],
                "pred_bottom20": CLASSES[int(preds_bottom[idx])],
                "bottom20_bright_lowsat_frac": round(float(fracs[idx]), 4),
                "changed": bool(preds0[idx] != preds_bottom[idx]),
            })

        if seed == args.seeds[0]:
            # montage + subset file list saved once (heuristic is model-independent; preds vary per seed)
            order = np.argsort(-fracs[subset_idx])
            top = [sub_df_rows[int(k)] for k in order[:30]]
            montage_items = [
                {
                    "rel": it["rel_path"],
                    "frac": it["bottom20_bright_lowsat_frac"],
                    "label": it["label"],
                    "pred_orig": it["pred_orig"],
                    "pred_bottom20": it["pred_bottom20"],
                }
                for it in top
            ]
            montage_path = out_dir / "occlusion_bright_bottom20_top30.png"
            make_montage(montage_items, montage_path)
            results["montage"] = montage_path.name
            with open(out_dir / "occlusion_bright_bottom20_files.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(sub_df_rows[0].keys()))
                w.writeheader()
                w.writerows(sub_df_rows)
            print(f"  montage saved: {montage_path.name}; subset acc orig={acc_sub_orig:.4f} -> "
                  f"bottom_20={acc_sub_occ:.4f} ({acc_sub_occ-acc_sub_orig:+.4f}), changed={sub_changed}", flush=True)

        results["seeds"][str(seed)] = {
            "seed": seed,
            "weight_path": rel_ckpt,
            "checkpoint_epoch": ckpt_epoch,
            "orig": orig,
            "occlusions": occ,
            "bright_bottom20_subset": subset_res,
        }

        for name, r in [("orig", {"acc": acc0, "macro_f1": f10, "delta_acc": 0.0, "delta_f1": 0.0, "n_changed": 0})] + list(occ.items()):
            csv_rows.append({
                "seed": seed,
                "weight_path": rel_ckpt,
                "setting": name,
                "acc": r["acc"],
                "macro_f1": r["macro_f1"],
                "delta_acc": r["delta_acc"],
                "delta_f1": r["delta_f1"],
                "n_changed": r["n_changed"],
                "n_changed_pct": r.get("n_changed_pct", 0.0),
                "n_repeats": r.get("n_repeats", 1),
                "acc_std": r.get("acc_std", ""),
                "macro_f1_std": r.get("macro_f1_std", ""),
                "subset": False,
            })
        csv_rows.append({
            "seed": seed,
            "weight_path": rel_ckpt,
            "setting": "subset_orig",
            "acc": subset_res["orig_acc"],
            "macro_f1": subset_res["orig_macro_f1"],
            "delta_acc": 0.0,
            "delta_f1": 0.0,
            "n_changed": 0,
            "n_changed_pct": 0.0,
            "n_repeats": 1,
            "acc_std": "",
            "macro_f1_std": "",
            "subset": True,
        })
        csv_rows.append({
            "seed": seed,
            "weight_path": rel_ckpt,
            "setting": "subset_bottom_20",
            "acc": subset_res["bottom_20_acc"],
            "macro_f1": subset_res["bottom_20_macro_f1"],
            "delta_acc": subset_res["delta_acc"],
            "delta_f1": subset_res["delta_macro_f1"],
            "n_changed": sub_changed,
            "n_changed_pct": round(100.0 * sub_changed / max(1, len(subset_idx)), 3),
            "n_repeats": 1,
            "acc_std": "",
            "macro_f1_std": "",
            "subset": True,
        })

        del model
        torch.cuda.empty_cache()

    out_json = out_dir / "occlusion_all_seeds.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_csv = out_dir / "occlusion_all_seeds.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print("\nSaved:", out_json, "and", out_csv, flush=True)


if __name__ == "__main__":
    main()
