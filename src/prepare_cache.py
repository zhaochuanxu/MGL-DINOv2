"""Build a 256px (short side) JPEG cache to avoid decoding huge originals
every epoch and to keep DataLoader worker memory low on this Windows box.

Output: data/processed/img256/<same relative path>.jpg
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_PROCESSED, PROJECT_ROOT  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CACHE_DIR = DATA_PROCESSED / "img256"
SHORT_SIDE = 256


def convert(rel: str) -> str:
    src = PROJECT_ROOT / rel
    dst = CACHE_DIR / (rel + ".jpg")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = SHORT_SIDE / min(w, h)
        if scale != 1.0:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        last = None
        for _ in range(4):  # Windows: transient locks on freshly created dirs
            try:
                im.save(dst, "JPEG", quality=92)
                return "ok"
            except PermissionError as e:  # noqa: PERF203
                last = e
                time.sleep(0.2)
        raise last


def main():
    paths = []
    for split in ("train", "val", "test"):
        with open(DATA_PROCESSED / f"{split}.csv", "r", encoding="utf-8") as f:
            next(f)
            for line in f:
                paths.append(line.split(",")[0])
    print(f"images to cache: {len(paths)}")
    # pre-create every target directory sequentially to avoid mkdir races
    for p in paths:
        (CACHE_DIR / (p + ".jpg")).parent.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(convert, p): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            skipped += r == "skip"
            done += r == "ok"
            if i % 500 == 0:
                print(f"  {i}/{len(paths)} (new={done}, skipped={skipped})", flush=True)
    size_mb = sum(f.stat().st_size for f in CACHE_DIR.rglob("*.jpg")) / 1024**2
    print(f"DONE new={done} skipped={skipped} cache_size={size_mb:.0f} MB -> {CACHE_DIR}")


if __name__ == "__main__":
    main()
