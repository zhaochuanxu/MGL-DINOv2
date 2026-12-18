"""Stage-2 data audit: GIF normalisation, perceptual-hash de-duplication and
leakage-free stratified group split (70/15/15, seed=42).

Outputs
-------
data/{train,val,test}.csv        columns: filepath,label,class_id,group_id
data/audit_summary.json
data/class_counts.csv
data/near_dup_groups.csv
data/cross_class_duplicates.csv
data/cross_class_groups.csv
data/phash_uint64.npy

The image directory and output directory are taken from config.py (set
MGL_PROJECT_ROOT to run on another data tree).  --expected-count guards
against pointing at a different corpus; pass the number of images in the
chosen tree (default 5642 for Minet v2).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    AUDIT_DIR,
    CLASSES,
    CLASS_TO_IDX,
    DATA_PROCESSED,
    DATA_ROOT,
    IMG_EXTS,
    PROJECT_ROOT,
    SEED,
)

HAMMING_THRESH = 4
SPLITS = ["train", "val", "test"]


def normalise_gifs() -> list[dict]:
    """Convert every .gif to a single-frame RGB .png in place."""
    converted = []
    for gif in sorted(DATA_ROOT.rglob("*.gif")):
        png = gif.with_suffix(".png")
        with Image.open(gif) as im:
            info = {
                "src": str(gif.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "dst": str(png.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size": list(im.size),
                "frames": getattr(im, "n_frames", 1),
                "mode": im.mode,
            }
            im.convert("RGB").save(png, format="PNG")
        gif.unlink()
        converted.append(info)
    return converted


def collect_images() -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        for p in sorted((DATA_ROOT / cls).iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                rows.append(
                    {
                        "filepath": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "abspath": str(p),
                        "label": cls,
                        "class_id": CLASS_TO_IDX[cls],
                    }
                )
    return pd.DataFrame(rows)


def compute_hashes(df: pd.DataFrame) -> np.ndarray:
    hashes = np.zeros(len(df), dtype=np.uint64)
    for i, p in enumerate(df["abspath"]):
        with Image.open(p) as im:
            h = imagehash.phash(im.convert("RGB"), hash_size=8)
        hashes[i] = np.uint64(int(str(h), 16))
        if (i + 1) % 1000 == 0:
            print(f"  hashed {i + 1}/{len(df)}", flush=True)
    return hashes


def near_dup_edges(hashes: np.ndarray, thresh: int):
    """All (i, j, dist) with i < j and hamming(phash_i, phash_j) <= thresh."""
    n = len(hashes)
    ii, jj, dd = [], [], []
    chunk = 256
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = hashes[start:end, None] ^ hashes[None, :]  # (m, n) uint64
        m = end - start
        bytes_view = block.view(np.uint8).reshape(m, n, 8)  # 8 bytes per hash
        dist = pop[bytes_view].sum(axis=-1)  # (m, n) hamming distance
        rows, cols = np.where(dist <= thresh)
        for r, c in zip(rows.tolist(), cols.tolist()):
            gi = start + r
            if gi < c:
                ii.append(gi)
                jj.append(c)
                dd.append(int(dist[r, c]))
        print(f"  compared rows {end}/{n}", flush=True) if end % 1024 == 0 else None
    return ii, jj, dd


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def stratified_group_split(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed=SEED):
    """Class-stratified, group-aware greedy allocation to hit the target ratios."""
    rng = np.random.RandomState(seed)
    split_of_group: dict[int, str] = {}

    for cls in CLASSES:
        sub = df[df["label"] == cls]
        gsize = sub.groupby("group_id").size().to_dict()
        groups = np.array(list(gsize.keys()))
        rng.shuffle(groups)
        groups = sorted(groups, key=lambda g: -gsize[g])

        n_cls = sum(gsize[g] for g in groups)
        targets = {s: ratios[i] * n_cls for i, s in enumerate(SPLITS)}
        filled = {s: 0 for s in SPLITS}

        for g in groups:
            deficits = {s: (targets[s] - filled[s]) / max(targets[s], 1.0) for s in SPLITS}
            choice = max(SPLITS, key=lambda s: deficits[s])
            split_of_group[int(g)] = choice
            filled[choice] += int(gsize[g])

    out = df.copy()
    out["split"] = out["group_id"].map(split_of_group)
    assert out["split"].notna().all()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expected-count", type=int, default=5642,
                    help="expected number of images before the audit (default: 5642)")
    args = ap.parse_args()

    print("=== [1] normalise GIF -> PNG ===", flush=True)
    gif_info = normalise_gifs()
    for g in gif_info:
        print("  ", g["src"], "->", g["dst"], g["size"], "frames=", g["frames"])

    print("=== [2] collect images ===", flush=True)
    df = collect_images()
    print("  total images:", len(df))
    print(" ", df["label"].value_counts().to_dict())
    assert len(df) == args.expected_count, (
        f"expected {args.expected_count} images, got {len(df)}; "
        "check config paths or pass --expected-count")


    print("=== [3] phash (8x8, 64-bit) ===", flush=True)
    hpath = AUDIT_DIR / "phash_uint64.npy"
    if hpath.exists() and len(np.load(hpath)) == len(df):
        hashes = np.load(hpath)
        print("  loaded cached hashes:", hpath)
    else:
        hashes = compute_hashes(df)
        np.save(hpath, hashes)

    print(f"=== [4] near-duplicate search (hamming <= {HAMMING_THRESH}) ===", flush=True)
    ii, jj, dd = near_dup_edges(hashes, HAMMING_THRESH)
    print("  near-duplicate pairs:", len(ii))

    uf = UnionFind(len(df))
    for a, b in zip(ii, jj):
        uf.union(a, b)
    df["group_id"] = [uf.find(i) for i in range(len(df))]

    exact_hash_groups = sum(1 for c in Counter(hashes.tolist()).values() if c > 1)

    # ---------- cross-class conflicts ---------- #
    groups = defaultdict(list)
    for idx, g in enumerate(df["group_id"]):
        groups[g].append(idx)

    hamming_lookup = {}
    for a, b, d in zip(ii, jj, dd):
        hamming_lookup[(a, b)] = d
        hamming_lookup[(b, a)] = d

    drop_idx, cross_rows, cross_groups = set(), [], []
    for g, members in groups.items():
        labels = sorted({df.at[i, "label"] for i in members})
        if len(labels) > 1:
            # ambiguous label: the same (near-)image carries two class names.
            # Dropping only part of the group would bias the surviving class
            # (whichever sorts first), so the whole group is excluded.
            cross_groups.append(
                {
                    "group_id": int(g),
                    "labels": "|".join(labels),
                    "size": len(members),
                    "filepaths": ";".join(df.at[i, "filepath"] for i in members),
                }
            )
            for i in members:
                drop_idx.add(i)
                cross_rows.append(
                    {
                        "group_id": int(g),
                        "group_labels": "|".join(labels),
                        "group_size": len(members),
                        "filepath": df.at[i, "filepath"],
                        "label": df.at[i, "label"],
                    }
                )

    n_before = len(df)
    if drop_idx:
        dropped = df.loc[sorted(drop_idx)].copy()
        df = df.drop(index=sorted(drop_idx)).reset_index(drop=True)
    else:
        dropped = df.iloc[0:0].copy()
    print("  cross-class duplicates dropped:", len(dropped))

    # ---------- near-dup group statistics ---------- #
    gsizes = df.groupby("group_id").size()
    multi = gsizes[gsizes > 1]
    print("  groups total:", len(gsizes), "| groups with >1 image:", len(multi),
          "| images inside multi-groups:", int(multi.sum()))

    rows = []
    for g, members in df.groupby("group_id"):
        if len(members) > 1:
            rows.append(
                {
                    "group_id": int(g),
                    "label": members["label"].iloc[0],
                    "size": len(members),
                    "filepaths": ";".join(members["filepath"].tolist()),
                }
            )
    pd.DataFrame(rows).to_csv(AUDIT_DIR / "near_dup_groups.csv", index=False)
    pd.DataFrame(cross_rows).to_csv(AUDIT_DIR / "cross_class_duplicates.csv", index=False)
    pd.DataFrame(cross_groups).to_csv(AUDIT_DIR / "cross_class_groups.csv", index=False)

    # ---------- split ---------- #
    print("=== [5] stratified group split 70/15/15 ===", flush=True)
    df = stratified_group_split(df)
    for s in SPLITS:
        part = df[df["split"] == s]
        print(f"  {s}: {len(part)} ({len(part) / len(df) * 100:.1f}%)")
        df.loc[df["split"] == s, ["filepath", "label", "class_id", "group_id"]].rename(
            columns={"split": "split"}
        ).to_csv(DATA_PROCESSED / f"{s}.csv", index=False)

    # leakage assertion: no group spans two splits
    span = df.groupby("group_id")["split"].nunique()
    assert (span <= 1).all(), "group leakage detected!"

    # ---------- stats ---------- #
    ct = df.pivot_table(index="label", columns="split", values="filepath", aggfunc="count")
    ct = ct.reindex(CLASSES).fillna(0).astype(int)[SPLITS]
    ct["total"] = ct.sum(axis=1)
    ct.to_csv(AUDIT_DIR / "class_counts.csv")
    print(ct.to_string())

    summary = {
        "images_after_gif_conversion": int(n_before),
        "gif_converted": gif_info,
        "cross_class_duplicates_removed": int(len(dropped)),
        "cross_class_groups": int(len(cross_groups)),
        "cross_class_group_labels": [c["labels"] for c in cross_groups],
        "images_final": int(len(df)),
        "phash_threshold_hamming": HAMMING_THRESH,
        "near_dup_pairs": int(len(ii)),
        "exact_hash_duplicate_groups": int(exact_hash_groups),
        "groups_total": int(len(gsizes)),
        "groups_with_multiple_images": int(len(multi)),
        "images_in_multi_groups": int(multi.sum()),
        "split_counts": {s: int((df["split"] == s).sum()) for s in SPLITS},
        "split_ratio_actual": {s: round(float((df["split"] == s).mean()), 4) for s in SPLITS},
        "class_counts": {c: int((df["label"] == c).sum()) for c in CLASSES},
        "seed": SEED,
    }
    with open(AUDIT_DIR / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("DONE")


if __name__ == "__main__":
    main()
