"""Project paths and shared constants for the MGL-DINOv2 release.

The default project root is the repository root (the parent directory of
``src/``).  It can be overridden, in order of precedence, by

1. the environment variable ``MGL_PROJECT_ROOT`` (absolute, or relative to the
   repository root), or
2. the ``project_root`` entry in ``configs/release.yaml``.

For the synthetic walk-through, set ``MGL_PROJECT_ROOT=examples/dummy``.

Layout relative to the project root::

    data/                      split manifests and audit tables (shipped)
    data/raw/minet_v2/...      original Minet v2 images (not redistributed)
    data/img256/               optional 256-px JPEG cache (generated)
    runs/                      training outputs (generated)

No machine-specific paths are stored in this file.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # <repo>/src
_REPO = _HERE.parent                             # repository root


def _load_yaml_root():
    """Read ``project_root`` from ``configs/release.yaml`` if present."""
    cfg = _REPO / "configs" / "release.yaml"
    if not cfg.exists():
        return None
    try:
        import yaml

        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        val = data.get("project_root")
        if val:
            p = Path(os.path.expandvars(str(val))).expanduser()
            return p if p.is_absolute() else (_REPO / p)
    except Exception:
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.strip().partition(":")
            if key.strip() == "project_root":
                val = rest.split("#", 1)[0].strip().strip("'\"")
                if val:
                    p = Path(os.path.expandvars(val)).expanduser()
                    return p if p.is_absolute() else (_REPO / p)
    return None


def _resolve_root():
    env = os.environ.get("MGL_PROJECT_ROOT")
    if env:
        p = Path(env).expanduser()
        return (p if p.is_absolute() else (_REPO / p)).resolve()
    yaml_root = _load_yaml_root()
    return (yaml_root or _REPO).resolve()


PROJECT_ROOT = _resolve_root()

# Derived dataset directory: manifests and audit tables live directly in data/.
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_ROOT = DATA_RAW / "minet_v2" / "Minet 5640 Images"
DATA_PROCESSED = DATA_DIR
AUDIT_DIR = DATA_DIR

# Training / evaluation outputs (not shipped; created on demand).
EXPERIMENTS = PROJECT_ROOT / "runs"
BASELINE_DIR = EXPERIMENTS / "baselines"

CLASSES = [
    "biotite", "bornite", "chrysocolla", "malachite",
    "muscovite", "pyrite", "quartz",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

for _d in (DATA_DIR, EXPERIMENTS, BASELINE_DIR, AUDIT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
