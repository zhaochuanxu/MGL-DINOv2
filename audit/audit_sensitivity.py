"""Stage-10 audit-reliability checks.

Two independent questions about the de-duplication used to build the
pHash-group-disjoint split:

  [A] pHash sensitivity -- how do the component statistics move when the
      Hamming threshold is varied over d <= 0, 2, 4, 6?  d = 0 is "exact
      duplicate only", d = 4 is the threshold used in the manuscript, d = 6
      is a deliberately loose setting that exposes chaining (one component
      swallowing unrelated specimens).

  [B] Cross-group DINOv2 similarity -- pHash is a coarse 64-bit perceptual
      hash; two photographs of the *same physical specimen* from different
      angles can hash far apart and therefore land in different groups.  Using
      frozen DINOv2 [CLS] embeddings we measure how many cross-group image
      pairs remain highly similar, which bounds how much of this
      "same specimen, different view" leakage survives the audit.

Usage
-----
python audit/audit_sensitivity.py --phash
python audit/audit_sensitivity.py --dino --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    AUDIT_DIR, CLASSES, CLASS_TO_IDX, DATA_PROCESSED, DATA_ROOT, IMG_EXTS, PROJECT_ROOT,
)

OUT_DIR = AUDIT_DIR


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def image_list() -> list[dict]:
    """Same deterministic order used when the hashes were first computed."""
    rows = []
    for cls in CLASSES:
        for p in sorted((DATA_ROOT / cls).iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                rows.append({"abspath": str(p), "label": cls,
                             "class_id": CLASS_TO_IDX[cls]})
    return rows


def pairs_within(hashes: np.ndarray, max_d: int):
    """All (i, j, d) with i < j and hamming(phash_i, phash_j) <= max_d."""
    n = len(hashes)
    ii, jj, dd = [], [], []
    for i in range(n - 1):
        d = np.bitwise_count(np.bitwise_xor(hashes[i + 1:], hashes[i]))
        sel = np.flatnonzero(d <= max_d)
        if sel.size:
            ii.append(np.full(sel.size, i, dtype=np.int32))
            jj.append((sel + i + 1).astype(np.int32))
            dd.append(d[sel].astype(np.int8))
    if not ii:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int8)
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(dd)


def component_stats(n: int, labels: np.ndarray, ii, jj) -> dict:
    uf = UnionFind(n)
    for a, b in zip(ii, jj):
        uf.union(int(a), int(b))
    roots = np.array([uf.find(i) for i in range(n)])
    comps: dict[int, list[int]] = {}
    for idx, r in enumerate(roots):
        comps.setdefault(int(r), []).append(idx)
    sizes = np.array([len(v) for v in comps.values()])
    multi = [v for v in comps.values() if len(v) > 1]
    cross = [v for v in multi if len({labels[i] for i in v}) > 1]
    return {
        "components_total": int(len(comps)),
        "components_multi_image": int(len(multi)),
        "images_in_multi_image_components": int(sum(len(v) for v in multi)),
        "cross_class_components": int(len(cross)),
        "images_in_cross_class_components": int(sum(len(v) for v in cross)),
        "max_component_size": int(sizes.max()) if len(sizes) else 0,
        "components_ge_10": int((sizes >= 10).sum()),
        "components_ge_20": int((sizes >= 20).sum()),
        "median_multi_component_size": float(np.median([len(v) for v in multi])) if multi else 0.0,
        "roots": roots,
    }


# --------------------------------------------------------------------------- #
#  [A] pHash threshold sensitivity
# --------------------------------------------------------------------------- #
def run_phash() -> None:
    rows = image_list()
    labels = np.array([r["label"] for r in rows])
    hashes = np.load(AUDIT_DIR / "phash_uint64.npy").astype(np.uint64)
    print(f"[data] images={len(rows)} hashes={len(hashes)}")

    ii, jj, dd = pairs_within(hashes, 6)
    print(f"[pairs] hamming<=6: {len(ii)}  "
          f"d=0:{int((dd == 0).sum())} 1<=d<=4:{int(((dd >= 1) & (dd <= 4)).sum())} "
          f"5<=d<=6:{int((dd >= 5).sum())}")

    table = []
    roots_by_d = {}
    for thresh in (0, 2, 4, 6):
        keep = dd <= thresh
        st = component_stats(len(rows), labels, ii[keep], jj[keep])
        roots_by_d[thresh] = st.pop("roots")
        st["threshold"] = thresh
        st["near_dup_pairs"] = int(keep.sum())
        table.append(st)
        print(f"[d<={thresh}] pairs={st['near_dup_pairs']:6d} "
              f"components={st['components_total']:5d} multi={st['components_multi_image']:5d} "
              f"in_multi={st['images_in_multi_image_components']:5d} "
              f"cross={st['cross_class_components']:3d} max={st['max_component_size']:3d}")

    cols = ["threshold", "near_dup_pairs", "components_total", "components_multi_image",
            "images_in_multi_image_components", "cross_class_components",
            "images_in_cross_class_components", "max_component_size",
            "components_ge_10", "components_ge_20", "median_multi_component_size"]
    df = pd.DataFrame(table)[cols]
    df.to_csv(OUT_DIR / "phash_threshold_sensitivity.csv", index=False)

    # agreement between the deployed split (d<=4) and looser settings
    agree = {}
    from itertools import combinations
    for a, b in combinations((0, 2, 4, 6), 2):
        same = (roots_by_d[a] == roots_by_d[b]).mean()
        agree[f"d{a}_vs_d{b}"] = round(float(same), 4)
    payload = {
        "n_images": len(rows),
        "thresholds": table,
        "same_component_fraction_between_thresholds": agree,
    }
    (OUT_DIR / "phash_threshold_sensitivity.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print("[agreement]", agree)
    print(f"[done] {OUT_DIR / 'phash_threshold_sensitivity.csv'}")


# --------------------------------------------------------------------------- #
#  [B] cross-group DINOv2 similarity
# --------------------------------------------------------------------------- #
def run_dino(split: str, batch: int, limit_groups: bool) -> None:
    import torch
    import timm

    if split == "full":
        df = pd.concat([pd.read_csv(DATA_PROCESSED / f"{s}.csv")
                        for s in ("train", "val", "test")], ignore_index=True)
    else:
        df = pd.read_csv(DATA_PROCESSED / f"{split}.csv")
    cache = DATA_PROCESSED / "img256"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, dynamic_img_size=True).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    from PIL import Image

    feats = []
    with torch.no_grad():
        buf, n = [], 0
        for fp in df["filepath"]:
            p = cache / Path(fp).stem
            cand = sorted(p.parent.glob(p.name + ".*")) if p.parent.exists() else []
            path = cand[0] if cand else (PROJECT_ROOT / fp)
            im = Image.open(path).convert("RGB").resize((224, 224), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            buf.append(torch.from_numpy(arr).permute(2, 0, 1))
            if len(buf) == batch:
                x = torch.stack(buf).to(device)
                x = ((x - mean.to(device)) / std.to(device))
                feats.append(torch.nn.functional.normalize(model(x), dim=1).cpu())
                buf, n = [], n + batch
        if buf:
            x = torch.stack(buf).to(device)
            x = ((x - mean.to(device)) / std.to(device))
            feats.append(torch.nn.functional.normalize(model(x), dim=1).cpu())
    F = torch.cat(feats).numpy()
    print("[dino] features", F.shape)

    gid = df["group_id"].to_numpy()
    n_img = len(df)
    # chunked so the full corpus stays inside RAM
    sims_cross, sims_within = [], []
    step = 512
    for a in range(0, n_img, step):
        b = min(a + step, n_img)
        S = F[a:b] @ F.T
        for i in range(a, b):
            row = S[i - a, i + 1:]
            if row.size:
                sims_cross.append(row[gid[i + 1:] != gid[i]])
                sims_within.append(row[gid[i + 1:] == gid[i]])
    sims = np.concatenate([s for s in sims_cross if s.size])
    within = np.concatenate([s for s in sims_within if s.size]) if sims_within else np.empty(0)

    thr = [0.85, 0.90, 0.95]
    counts = {f">{t:.2f}": int((sims > t).sum()) for t in thr}
    total_cross = int(sims.size)
    payload = {
        "split": split,
        "n_images": int(n_img),
        "n_groups": int(len(np.unique(gid))),
        "n_cross_group_pairs": total_cross,
        "n_within_group_pairs": int(within.size),
        "cross_group_similarity_quantiles": {
            q: round(float(np.quantile(sims, q / 100)), 4) for q in (50, 90, 95, 99, 99.9)
        },
        "within_group_similarity_median": round(float(np.median(within)), 4) if within.size else None,
        "cross_group_pairs_above": counts,
        "cross_group_fraction_above": {k: round(v / total_cross, 5) for k, v in counts.items()},
        "model": "vit_base_patch14_dinov2.lvd142m (frozen, CLS, cosine)",
    }
    out = OUT_DIR / f"dino_cross_group_similarity_{split}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"[done] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phash", action="store_true")
    ap.add_argument("--dino", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit-groups", action="store_true")
    args = ap.parse_args()
    if args.phash:
        run_phash()
    if args.dino:
        run_dino(args.split, args.batch, args.limit_groups)
    if not (args.phash or args.dino):
        ap.error("choose --phash and/or --dino")


if __name__ == "__main__":
    main()
