"""Export ``test_preds.npz`` for baseline runs that were evaluated before the
probability dump existed (ResNet-50 and the frozen DINOv2 linear probe).

The inference path is byte-for-byte the one used by ``eval.py`` so that the
recomputed metrics must match ``metrics_test.json`` exactly; the script asserts
that before writing anything.

Usage
-----
python src/export_baseline_preds.py --run-name resnet50
python src/export_baseline_preds.py --run-name dinov2_vitb14_linear
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASELINE_DIR, CLASSES, DATA_PROCESSED  # noqa: E402
from dataset import make_loader  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from train import build_model, extract_features  # noqa: E402

# Hugging Face / Torch caches default to the standard per-user locations.
# Set HF_HOME or TORCH_HOME to override.  HF_HUB_OFFLINE is not forced so a
# fresh environment can download the backbone when it is not cached yet.


@torch.no_grad()
def predict_probs_finetune(model, loader, device):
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


def build_frozen_trunk(timm_name, num_classes):
    """Rebuild a frozen timm trunk from the local HF cache.

    The linear-probe checkpoint stores only the head, so the trunk has to come
    from the pretrained weights. ``timm.create_model(pretrained=True)`` insists
    on a live Hub lookup (and fails offline), so the safetensors blob already in
    ``$HF_HOME/hub`` is read directly. Weights are identical to what the
    training run used; this is verified by the metric gate below.
    """
    from safetensors.torch import load_file

    model = build_model(timm_name, num_classes, False, head_only=True)
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    repo = hub / f"models--timm--{timm_name}"

    cand = list(repo.glob("snapshots/*/model.safetensors"))
    blob = None
    if cand:
        resolved = os.path.realpath(cand[0])
        if os.path.exists(resolved):
            blob = Path(resolved)
    if blob is None:  # symlinks unavailable: take the largest blob
        blobs = sorted(repo.glob("blobs/*"), key=lambda p: p.stat().st_size, reverse=True)
        blob = blobs[0] if blobs else None
    if blob is None:
        raise FileNotFoundError(f"no cached weights for {timm_name} under {repo}")

    sd = load_file(str(blob))
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f"[trunk] {timm_name} <- {blob.name[:12]}… ({len(sd)} tensors)")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = BASELINE_DIR / args.run_name
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    mode = ckpt["mode"]
    csv_path = DATA_PROCESSED / f"{args.split}.csv"
    loader = make_loader(csv_path, False, args.batch_size, args.workers)

    if mode == "linear":
        # the frozen trunk is NOT part of the checkpoint
        backbone = build_frozen_trunk(ckpt["backbone"], len(CLASSES)).to(device)
        feats, labels, paths = extract_features(backbone, loader, device)
        head = nn.Linear(ckpt["feat_dim"], len(CLASSES)).to(device)
        head.load_state_dict(ckpt["head"])
        head.eval()
        with torch.no_grad():
            probs = torch.softmax(head(feats.to(device)), dim=1).cpu().numpy()
        targets = labels.numpy()
    else:
        model = build_model(ckpt["backbone"], len(CLASSES), False).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        probs, targets, paths = predict_probs_finetune(model, loader, device)

    probs = probs.astype(np.float32)
    preds = probs.argmax(1).astype(np.int64)

    # ---- gate: recomputed metrics must reproduce the stored JSON ---------- #
    m = compute_metrics(targets, preds, CLASSES)
    with open(run_dir / f"metrics_{args.split}.json", encoding="utf-8") as f:
        ref = json.load(f)
    assert m["n_samples"] == ref["n_samples"], (m["n_samples"], ref["n_samples"])
    for k in ("accuracy", "macro_f1", "weighted_f1"):
        d = abs(m[k] - ref[k])
        assert d < 1e-12, f"{k} mismatch: {m[k]} vs {ref[k]}"
    # argmax of the exported probabilities must equal the exported predictions
    assert (probs.argmax(1) == preds).all()

    out = run_dir / f"{args.split}_preds.npz"
    np.savez_compressed(
        out,
        probs=probs,
        preds=preds,
        targets=targets.astype(np.int64),
        filepaths=np.array(paths),
        class_names=np.array(CLASSES),
    )
    print(
        f"{args.run_name:24s} mode={mode:9s} n={m['n_samples']} "
        f"acc={m['accuracy']:.6f} macroF1={m['macro_f1']:.6f} "
        f"wF1={m['weighted_f1']:.6f}  -> {out.name} "
        f"({out.stat().st_size / 1e3:.1f} kB)  MATCH"
    )


if __name__ == "__main__":
    main()
