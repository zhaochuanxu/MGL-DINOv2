#!/usr/bin/env python3
"""Generate a small synthetic mineral-image corpus for the CPU walk-through.

The images are NOT photographs and are NOT derived from Minet v2.  They only
exercise the audit, training, evaluation and figure scripts on a tiny corpus.

Usage
-----
    python examples/generate_dummy.py
    python examples/generate_dummy.py --out examples/dummy --per-class 10 --seed 42

Output layout (matches the project-root layout expected by src/config.py):
    <out>/data/raw/minet_v2/Minet 5640 Images/<class>/<class>_<i>.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = [
    "biotite", "bornite", "chrysocolla", "malachite",
    "muscovite", "pyrite", "quartz",
]

# Base colours and accent colours are deliberately far apart between classes.
PALETTE = {
    "biotite":     ((52, 40, 34),   (18, 14, 12),    (120, 95, 70)),
    "bornite":     ((105, 52, 120), (190, 95, 30),   (80, 35, 95)),
    "chrysocolla": ((32, 138, 150), (70, 205, 215),  (25, 90, 145)),
    "malachite":   ((28, 120, 60),  (130, 195, 95),  (20, 75, 40)),
    "muscovite":   ((190, 176, 145), (228, 218, 195), (145, 125, 100)),
    "pyrite":      ((165, 125, 35), (230, 205, 80),  (80, 60, 28)),
    "quartz":      ((185, 192, 205), (240, 243, 248), (200, 170, 170)),
}


def _image(cls: str, variant: int, rng: np.random.Generator, size: int) -> Image.Image:
    base, accent, dark = PALETTE[cls]
    img = Image.new("RGB", (size, size), base)
    draw = ImageDraw.Draw(img, "RGBA")

    # Low-frequency colour drift so images are not flat templates.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    drift = 12.0 * np.sin(xx / (28.0 + rng.uniform(0, 10)) + rng.uniform(0, 6.28)) + \
            10.0 * np.cos(yy / (22.0 + rng.uniform(0, 8)) + rng.uniform(0, 6.28))
    arr = np.asarray(img, dtype=np.float32) + drift[..., None]
    arr += rng.normal(0, 7.0, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img, "RGBA")

    if cls == "biotite":
        for y in range(0, size, 11):
            draw.rectangle([0, y + int(rng.integers(0, 4)), size, y + 5],
                           fill=dark + (95,))
        for _ in range(16):
            x, y = rng.integers(0, size - 16, 2)
            draw.ellipse([x, y, x + rng.integers(8, 22), y + rng.integers(4, 10)],
                         fill=accent + (180,))
    elif cls == "bornite":
        for _ in range(14):
            x, y = rng.integers(0, size - 36, 2)
            r = rng.integers(12, 34)
            draw.ellipse([x, y, x + r, y + int(r * 0.7)], fill=accent + (190,))
            draw.ellipse([x + 3, y + 2, x + r // 2, y + r // 2], fill=dark + (130,))
        for _ in range(70):
            x, y = rng.integers(4, size - 6, 2)
            draw.point((int(x), int(y)), fill=(240, 200, 90, 220))
    elif cls == "chrysocolla":
        for _ in range(18):
            x, y = rng.integers(0, size - 26, 2)
            r = rng.integers(10, 28)
            draw.ellipse([x, y, x + r, y + r], fill=accent + (175,))
            draw.arc([x, y, x + r, y + r], 0, 260, fill=(225, 250, 250, 220), width=2)
    elif cls == "malachite":
        for y in range(-20, size + 20, 16):
            y1 = y + int(10 * np.sin(variant))
            y2 = y + 14 + int(10 * np.sin(size / 27.0 + variant))
            draw.line([(0, y1), (size, y2)],
                      fill=accent + (150,), width=rng.integers(3, 9))
        for _ in range(8):
            x, y = rng.integers(4, size - 30, 2)
            draw.ellipse([x, y, x + rng.integers(14, 34), y + rng.integers(10, 24)],
                         fill=dark + (110,))
    elif cls == "muscovite":
        for _ in range(26):
            x0, y0 = rng.integers(-20, size, 2)
            length = rng.integers(30, 90)
            ang = rng.uniform(-0.5, 0.5)
            draw.line([(x0, y0), (x0 + length, y0 + length * ang)],
                      fill=accent + (125,), width=rng.integers(1, 4))
            draw.line([(x0, y0 + 2), (x0 + length, y0 + 2 + length * ang)],
                      fill=dark + (75,), width=1)
    elif cls == "pyrite":
        draw.rectangle([0, 0, size, size], fill=dark)
        for _ in range(14):
            x, y = rng.integers(0, size - 36, 2)
            s = rng.integers(14, 40)
            draw.rectangle([x, y, x + s, y + s], fill=base + (210,),
                           outline=accent + (230,), width=2)
            draw.line([(x + 3, y + 3), (x + s - 3, y + s - 3)],
                      fill=(250, 235, 150, 200), width=2)
    else:  # quartz
        for _ in range(10):
            cx, cy = rng.integers(10, size - 10, 2)
            r = rng.integers(24, 55)
            pts = [(cx + r * np.cos(a) + rng.normal(0, 4),
                    cy + r * np.sin(a) + rng.normal(0, 4))
                   for a in np.linspace(0, 6.283, 5, endpoint=False)]
            draw.polygon(pts, fill=accent + (120,), outline=dark + (170,))

    # A darker border with random width makes every variant structurally distinct.
    bw = int(rng.integers(3, 10))
    draw.rectangle([0, 0, size - 1, size - 1], outline=dark + (170,), width=bw)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "dummy"))
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    root = Path(args.out) / "data" / "raw" / "minet_v2" / "Minet 5640 Images"
    total = 0
    for ci, cls in enumerate(CLASSES):
        out_dir = root / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            rng = np.random.default_rng(args.seed * 1000 + ci * 100 + i)
            img = _image(cls, i, rng, args.size)
            path = out_dir / f"{cls}_{i:02d}.jpg"
            img.save(path, format="JPEG", quality=88)
            total += 1
    print(f"wrote {total} synthetic images to {root}")


if __name__ == "__main__":
    main()
