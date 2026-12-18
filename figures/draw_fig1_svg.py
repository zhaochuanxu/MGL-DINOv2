#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_fig1_svg.py -- generate the publication-quality vector architecture figure
(Fig. 1) for the MGL-DINOv2 manuscript.

Pure standard-library SVG generation (no plotting library): every box, arrow and
label is placed on an explicit coordinate grid, and every string is measured
against Arial metrics before it is written, so no label can overflow its box or
collide with a neighbour.

Output
------
figures/output/fig1_architecture.svg     (viewBox 0 0 1400 650, vector, for the
                                          journal production house)

Usage
-----
    python figures/draw_fig1_svg.py [--svg PATH] [--check]

Fonts are located automatically (Arial, Liberation Sans or DejaVu Sans; override
with MGL_FONT_REGULAR / MGL_FONT_BOLD).  If no TrueType font is found the text
width is estimated conservatively.

--check prints the width / overlap audit and exits non-zero on a violation.
"""

from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from xml.sax.saxutils import escape

# ----------------------------------------------------------------------------
# canvas
# ----------------------------------------------------------------------------
W, H = 1400, 660
FAM = "Arial, Helvetica, sans-serif"

# ----------------------------------------------------------------------------
# palette -- minimal flat "macaron" scheme for print
#   frozen backbone  -> slate   #F8FAFC / #64748B
#   trainable LoRA   -> coral   #FFF7ED / #EA580C
#   MGL head         -> mint    #ECFDF5 / #059669
#                       sky     #EFF6FF / #2563EB
#   classifier       -> violet  #F5F3FF / #7C3AED
# ----------------------------------------------------------------------------
INK = "#0F172A"
MUTED = "#475569"
FAINT = "#64748B"

GRAY_F = "#F8FAFC"
GRAY_S = "#64748B"
GRAY_T = "#334155"

ORANGE_F = "#FFF7ED"
ORANGE_S = "#EA580C"
ORANGE_T = "#9A3412"

BLUE_F = "#EFF6FF"
BLUE_S = "#2563EB"
BLUE_T = "#1E40AF"

TEAL_F = "#F5F3FF"
TEAL_S = "#7C3AED"
TEAL_T = "#5B21B6"

MINT_F = "#ECFDF5"
MINT_S = "#059669"
MINT_T = "#065F46"

BG = "#FFFFFF"

def _find_font(env_var, filenames):
    """Locate a TrueType font without hard-coding a machine path."""
    explicit = os.environ.get(env_var)
    if explicit and os.path.exists(explicit):
        return explicit
    roots = []
    windir = os.environ.get("WINDIR")
    if windir:
        roots.append(os.path.join(windir, "Fonts"))
    for r in (
        "/usr/share/fonts/truetype/msttcorefonts",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts",
        "/Library/Fonts",
        "/System/Library/Fonts",
    ):
        if os.path.isdir(r):
            roots.append(r)
    for root in roots:
        for name in filenames:
            for cand in (os.path.join(root, name),
                         os.path.join(root, "liberation", name),
                         os.path.join(root, "dejavu", name)):
                if os.path.exists(cand):
                    return cand
    return None


FONT_REG = _find_font("MGL_FONT_REGULAR", ["arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"])
FONT_BOLD = _find_font("MGL_FONT_BOLD", ["arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"])

# ----------------------------------------------------------------------------
# text metrics (Arial, via Pillow)
# ----------------------------------------------------------------------------
try:
    from PIL import ImageFont
except Exception:                                            # pragma: no cover
    ImageFont = None

_MEASURE_PX = 200
_fonts = {}
# Arial has no glyph for these; measure them as a wide capital so that the
# autoshrink guard stays conservative rather than optimistic.
_WIDE_SUB = {"\u211d": "M", "\u2208": "M", "\u2299": "M", "\u2295": "M",
             "\u2081": "0", "\u1d40": "T"}


def _font(bold: bool):
    if ImageFont is None:
        return None
    key = bool(bold)
    if key not in _fonts:
        fp = FONT_BOLD if key else FONT_REG
        if fp is None:
            _fonts[key] = None
        else:
            _fonts[key] = ImageFont.truetype(fp, _MEASURE_PX)
    return _fonts[key]


def text_width(s: str, size: float, bold: bool = False) -> float:
    """Width of *s* at *size* user units, in user units."""
    f = _font(bold)
    probe = "".join(_WIDE_SUB.get(ch, ch) for ch in s)
    if f is None:
        return 0.55 * size * len(probe)
    return f.getlength(probe) * size / _MEASURE_PX


# --- inline sub/superscript markup:  "ℝ^{768}", "W_{1}^{T}" ---------------
import re as _re

_TOK = _re.compile(r"([_^])\{([^{}]*)\}")
_SUP_K = 0.70          # relative font size of a script run
_SUP_UP = -0.30        # baseline shift (fraction of the parent size)
_SUB_DN = 0.14


def parse_runs(s: str):
    runs, i = [], 0
    for m in _TOK.finditer(s):
        if m.start() > i:
            runs.append((s[i:m.start()], "n"))
        runs.append((m.group(2), "sup" if m.group(1) == "^" else "sub"))
        i = m.end()
    if i < len(s):
        runs.append((s[i:], "n"))
    return runs or [(s, "n")]


def runs_width(runs, size: float, bold: bool = False) -> float:
    return sum(text_width(t, size * (_SUP_K if k != "n" else 1.0), bold)
               for t, k in runs)


# ----------------------------------------------------------------------------
# drawing context
# ----------------------------------------------------------------------------
class Fig:
    def __init__(self) -> None:
        self.el: list[str] = []
        self.boxes: list[tuple[float, float, float, float, str]] = []
        self.texts: list[tuple[float, float, float, float, str]] = []
        self.warnings: list[str] = []

    # -- primitives ---------------------------------------------------------
    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.5, rx=8.0,
             dash=None, op=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.el.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{o}/>'
        )
        if stroke != "none":
            self.boxes.append((x, y, x + w, y + h, "rect"))

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=1.0):
        self.el.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def line(self, pts, stroke=GRAY_S, sw=1.5, dash=None, marker=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.el.append(
            f'<polyline points="{p}" fill="none" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{d}{m}/>'
        )

    def text(self, x, y, s, size=12.0, anchor="start", bold=False, fill=INK,
             maxw=None, op=None, style=""):
        """Draw one baseline-aligned string, shrinking it if it exceeds *maxw*.

        Supports ``^{...}`` / ``_{...}`` for true superscripts and subscripts
        (rendered as shifted, smaller tspans so that no Unicode superscript
        glyph is needed -- Arial has none).
        """
        runs = parse_runs(s)
        w = runs_width(runs, size, bold)
        if maxw is not None and w > maxw:
            k = maxw / w
            new = max(size * k * 0.985, 8.0)
            self.warnings.append(
                f"shrink {size:.1f}->{new:.1f}  '{s[:46]}'  ({w:.0f}>{maxw:.0f})")
            size = new
            w = runs_width(runs, size, bold)
        if anchor == "middle":
            x0 = x - w / 2
        elif anchor == "end":
            x0 = x - w
        else:
            x0 = x
        self.texts.append((x0, y - size * 0.76, x0 + w, y + size * 0.24, s))
        o = f' fill-opacity="{op}"' if op is not None else ""
        st = f' {style}' if style else ""
        wt = ' font-weight="bold"' if bold else ""

        cur, parts = 0.0, []
        for txt, kind in runs:
            target = (_SUP_UP if kind == "sup" else _SUB_DN) if kind != "n" else 0.0
            dy = (target - cur) * size
            cur = target
            fs = f' font-size="{size * _SUP_K:.1f}"' if kind != "n" else ""
            dy_s = f' dy="{dy:.1f}"' if abs(dy) > 0.01 else ""
            parts.append(f"<tspan{dy_s}{fs}>{escape(txt)}</tspan>")
        self.el.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FAM}" font-size="{size:.1f}"'
            f' text-anchor="{anchor}" fill="{fill}"{o}{st}{wt}>'
            f'{"".join(parts)}</text>'
        )
        return w

    # -- composite ----------------------------------------------------------
    def node(self, x, y, w, h, lines, fill="#FFFFFF", stroke=GRAY_S, sw=1.5,
             pad=7.0, lh=None, align="middle", dash=None, rx=10.0):
        """Box with vertically centred text lines.

        *lines* is a list of (text, size, bold, colour) tuples.
        """
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx, dash=dash)
        if not lines:
            return
        heights = [l[1] * 1.28 for l in lines]
        total = sum(heights)
        cy = y + h / 2 - total / 2
        for (s, size, bold, colour), hh in zip(lines, heights):
            base = cy + hh * 0.76
            if align == "middle":
                self.text(x + w / 2, base, s, size, "middle", bold, colour,
                          maxw=w - 2 * pad)
            else:
                self.text(x + pad, base, s, size, "start", bold, colour,
                          maxw=w - 2 * pad)
            cy += hh

    # -- audit --------------------------------------------------------------
    def audit(self) -> int:
        bad = 0
        n = len(self.texts)
        for i in range(n):
            a = self.texts[i]
            if a[0] < 2 or a[2] > W - 2 or a[1] < 0 or a[3] > H:
                print(f"[overflow] {a[4][:50]!r} at ({a[0]:.0f},{a[1]:.0f})")
                bad += 1
            for j in range(i + 1, n):
                b = self.texts[j]
                ox = min(a[2], b[2]) - max(a[0], b[0])
                oy = min(a[3], b[3]) - max(a[1], b[1])
                if ox > 0.6 and oy > 0.6:
                    print(f"[text overlap] {a[4][:30]!r} <-> {b[4][:30]!r} "
                          f"({ox:.1f}x{oy:.1f})")
                    bad += 1
        for wmsg in self.warnings:
            print("[fit]", wmsg)
        print(f"[audit] {n} labels, {len(self.boxes)} boxes, {bad} violations, "
              f"{len(self.warnings)} autoshrunk")
        return bad

    def svg(self) -> str:
        defs = ['<defs>']
        for name, col in (("ar-gray", GRAY_S), ("ar-blue", BLUE_S),
                          ("ar-orange", ORANGE_S), ("ar-teal", TEAL_S),
                          ("ar-ink", INK)):
            defs.append(
                f'<marker id="{name}" viewBox="0 0 10 10" refX="8.6" refY="5" '
                f'markerWidth="7" markerHeight="7" orient="auto" '
                f'markerUnits="userSpaceOnUse">'
                f'<path d="M0.6,0.9 L9.2,5 L0.6,9.1 z" fill="{col}"/></marker>')
        defs.append("</defs>")
        body = "\n".join(self.el)
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" version="1.1">\n'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="{BG}"/>\n'
            + "\n".join(defs) + "\n" + body + "\n</svg>\n"
        )


# ----------------------------------------------------------------------------
# panel (a) -- end-to-end forward path
# ----------------------------------------------------------------------------
def panel_a(f: Fig) -> None:
    f.text(26, 40, "(a)  End-to-end MGL-DINOv2 forward architecture", 15.5,
           bold=True, fill=INK)

    # ---- input / patch embedding -----------------------------------------
    f.node(26, 112, 128, 60,
           [("Input RGB", 13, True, INK), ("224 \u00d7 224 \u00d7 3", 11.5, False, MUTED)],
           fill=GRAY_F, stroke=GRAY_S)
    f.line([(154, 142), (174, 142)], GRAY_S, 1.3, marker="ar-gray")

    f.node(174, 96, 206, 92,
           [("Patch Embed", 13, True, INK),
            ("14 \u00d7 14, stride 14", 11.0, False, MUTED),
            ("1 [CLS] + 256 patches", 11.0, False, MUTED),
            ("\u2192 257 \u00d7 768 tokens", 11.0, False, MUTED)],
           fill=GRAY_F, stroke=GRAY_S)
    f.line([(380, 142), (404, 142)], GRAY_S, 1.3, marker="ar-gray")

    # ---- frozen DINOv2 backbone ------------------------------------------
    f.rect(404, 72, 212, 258, fill="#FFFFFF", stroke=GRAY_S, sw=1.5, rx=12,
           dash="5,3")
    f.text(510, 92, "DINOv2 ViT-B/14", 12.5, "middle", True, INK,
           maxw=196)
    f.text(510, 106, "86.59 M \u00b7 frozen", 10.8, "middle", False, MUTED,
           maxw=196)

    f.node(416, 118, 188, 44,
           [("Blocks 1\u20138 \u00b7 Frozen", 12.0, True, INK),
            ("local texture & edges", 10.6, False, MUTED)], fill=GRAY_F)
    f.line([(510, 162), (510, 174)], GRAY_S, 1.2, marker="ar-gray")
    f.node(416, 174, 188, 64,
           [("Blocks 9\u201312 \u00b7 Frozen", 12.0, True, INK),
            ("4-depth feature tap", 10.6, False, MUTED),
            ("F_{1} \u2026 F_{4}", 10.6, False, BLUE_T)], fill=GRAY_F)

    f.node(416, 246, 188, 56,
           [("+ Attention LoRA (all 12)", 10.6, True, ORANGE_T),
            ("qkv & proj \u00b7 r = 8 \u00b7 \u03b1 = 16", 10.2, False, ORANGE_T),
            ("0.442 M trainable", 10.2, False, ORANGE_T)],
           fill=ORANGE_F, stroke=ORANGE_S, sw=1.1)
    f.line([(510, 238), (510, 246)], ORANGE_S, 1.0, dash="3,2")
    f.text(510, 318, "frozen 86.15 M \u00b7 total 86.59 M", 9.8, "middle",
           False, FAINT, maxw=196)

    # ---- MGL head ---------------------------------------------------------
    f.rect(652, 72, 452, 308, fill=MINT_F, stroke=MINT_S, sw=1.5, rx=12,
           dash="6,3")
    f.text(878, 94, "Multi-Granularity Local\u2013Global (MGL) Fusion Head",
           12.8, "middle", True, MINT_T, maxw=430)
    f.text(878, 110, "0.605 M trainable parameters", 10.8, "middle", False,
           BLUE_T, maxw=430)

    # four depth features fan into the aggregation node
    for i, (ys, yt) in enumerate(((190, 126), (202, 133), (214, 140), (226, 147))):
        f.line([(604, ys), (664, yt)], BLUE_S, 1.2, marker="ar-blue")

    f.node(664, 116, 428, 38,
           [("Multi-Depth Aggregation   (LN \u00d7 4)", 12.2, True, INK),
            ("F = \u03a3_{m} \u03c3(\u03b2_{m}) F_{m} \u2208 \u211d^{257\u00d7768}", 10.4, False, MUTED)],
           fill="#FFFFFF", stroke=BLUE_S, sw=1.1)

    # global branch (upper)
    f.line([(850, 154), (850, 162)], BLUE_S, 1.2, marker="ar-blue")
    f.node(740, 162, 224, 38,
           [("Global branch \u00b7 [CLS] token", 10.8, True, INK),
            ("f_{cls} \u2208 \u211d^{768}", 10.2, False, MUTED)],
           fill=BLUE_F, stroke=BLUE_S, sw=1.0)
    f.line([(964, 181), (1140, 181)], BLUE_S, 1.3, marker="ar-blue")

    # local branch (lower)
    f.line([(700, 154), (700, 206)], BLUE_S, 1.2, marker="ar-blue")
    f.node(664, 206, 96, 44,
           [("Patch tokens P", 10.8, True, INK), ("256 \u00d7 768", 10.2, False, MUTED)],
           fill=BLUE_F, stroke=BLUE_S, sw=1.0)

    f.text(776, 224, "gated attention pooling  (Ilse et al., 2018)", 9.6,
           "start", False, BLUE_T, maxw=270)
    # T-split from P into the two projection branches
    f.line([(760, 228), (768, 228)], BLUE_S, 1.1)
    f.line([(768, 245), (768, 279)], BLUE_S, 1.1)
    f.line([(768, 245), (776, 245)], BLUE_S, 1.1, marker="ar-blue")
    f.line([(768, 279), (776, 279)], BLUE_S, 1.1, marker="ar-blue")
    f.node(776, 232, 168, 26,
           [("tanh(P W_{1}^{T})   D_{h} = 384", 10.2, False, INK)],
           fill="#FFFFFF", stroke=BLUE_S, sw=1.0)
    f.node(776, 266, 168, 26,
           [("\u03c2(P W_{g}^{T})   gate, D_{h} = 384", 10.2, False, INK)],
           fill="#FFFFFF", stroke=BLUE_S, sw=1.0)

    # Hadamard product node
    f.line([(944, 245), (952, 245)], BLUE_S, 1.1)
    f.line([(944, 279), (952, 279)], BLUE_S, 1.1)
    f.line([(952, 245), (952, 279)], BLUE_S, 1.1)
    f.line([(952, 262), (953, 262)], BLUE_S, 1.1)
    f.circle(966, 262, 12.5, fill="#FFFFFF", stroke=BLUE_S, sw=1.2)
    f.circle(966, 262, 2.6, fill=BLUE_S, stroke="none")

    f.line([(979, 262), (990, 262)], BLUE_S, 1.2, marker="ar-blue")
    f.node(990, 238, 102, 48,
           [("Linear 384\u21921", 10.4, True, INK), ("+ softmax \u2192 w", 9.8, False, MUTED)],
           fill="#FFFFFF", stroke=BLUE_S, sw=1.0)

    # weighted sum
    f.line([(1041, 286), (1041, 336)], BLUE_S, 1.2, marker="ar-blue")
    f.text(1035, 316, "w  (spatial map, Fig. 4)", 9.2, "end", False, BLUE_T)
    f.node(776, 336, 316, 34,
           [("\u03a3_{n} w_{n} P_{n}   \u2192   f_{local} \u2208 \u211d^{768}", 11.0, True, INK)],
           fill=BLUE_F, stroke=BLUE_S, sw=1.1)
    # dashed skip connection of the raw patch matrix
    f.line([(712, 250), (712, 353), (776, 353)], BLUE_S, 1.0, dash="4,2")
    f.text(716, 347, "P (skip)", 9.2, "start", False, BLUE_T)

    f.line([(1092, 353), (1122, 353), (1122, 196), (1140, 196)], BLUE_S, 1.3,
           marker="ar-blue")

    # ---- classifier head --------------------------------------------------
    f.node(1140, 150, 236, 64,
           [("Concat [ f_{cls} ; f_{local} ]", 11.8, True, TEAL_T),
            ("z \u2208 \u211d^{1536}", 10.6, False, MUTED)],
           fill=TEAL_F, stroke=TEAL_S, sw=1.1)
    f.line([(1258, 214), (1258, 224)], TEAL_S, 1.2, marker="ar-teal")
    f.node(1140, 224, 236, 30,
           [("LN \u2192 Dropout (0.3)", 11.2, False, INK)],
           fill=TEAL_F, stroke=TEAL_S, sw=1.0)
    f.line([(1258, 254), (1258, 264)], TEAL_S, 1.2, marker="ar-teal")
    f.node(1140, 264, 236, 30,
           [("Linear (1536 \u2192 7)", 11.2, False, INK)],
           fill=TEAL_F, stroke=TEAL_S, sw=1.0)
    f.line([(1258, 294), (1258, 304)], TEAL_S, 1.2, marker="ar-teal")
    f.node(1140, 304, 236, 34,
           [("7 Mineral Logits", 12.4, True, "#FFFFFF")],
           fill=TEAL_S, stroke=TEAL_S, sw=1.0)

    # stabilised recipe
    f.node(1140, 352, 236, 60,
           [("Stabilised recipe", 10.2, True, MUTED),
            ("LoRA lr 5e-5 \u00b7 head 3e-4", 9.4, False, MUTED),
            ("WD 0.05 \u00b7 LS \u03b5 = 0.1", 9.4, False, MUTED),
            ("EMA \u03bb = 0.995", 9.4, False, MUTED)],
           fill=GRAY_F, stroke=GRAY_S, sw=0.9)


# ----------------------------------------------------------------------------
# panel (b) -- inside one transformer block
# ----------------------------------------------------------------------------
def panel_b(f: Fig) -> None:
    f.text(26, 428, "(b)  Inside Transformer Block i  (i = 1 \u2026 12)", 13.5,
           bold=True, fill=INK, maxw=560)

    f.rect(24, 438, 630, 0, fill="none", stroke="none")     # spacer, no draw

    cy = 468
    f.node(30, 448, 50, 40, [("LN", 11.2, True, INK)], fill=GRAY_F)
    f.line([(80, cy), (96, cy)], GRAY_S, 1.2, marker="ar-gray")
    f.node(96, 448, 104, 40,
           [("W_{qkv}", 11.2, True, INK), ("768 \u2192 2304", 9.6, False, MUTED)],
           fill=GRAY_F)
    f.line([(200, cy), (206, cy)], GRAY_S, 1.2)

    # residual sum node 1
    f.circle(218, cy, 12, fill="#FFFFFF", stroke=GRAY_S, sw=1.2)
    f.line([(212.6, cy), (223.4, cy)], GRAY_S, 1.1)
    f.line([(218, cy - 5.4), (218, cy + 5.4)], GRAY_S, 1.1)
    f.line([(230, cy), (244, cy)], GRAY_S, 1.2, marker="ar-gray")

    f.node(244, 448, 100, 40,
           [("MHSA", 11.2, True, INK), ("12 heads \u00d7 64", 9.6, False, MUTED)],
           fill=GRAY_F)
    f.line([(344, cy), (360, cy)], GRAY_S, 1.2, marker="ar-gray")
    f.node(360, 448, 104, 40,
           [("W_{proj}", 11.2, True, INK), ("768 \u2192 768", 9.6, False, MUTED)],
           fill=GRAY_F)
    f.line([(464, cy), (470, cy)], GRAY_S, 1.2)

    f.circle(482, cy, 12, fill="#FFFFFF", stroke=GRAY_S, sw=1.2)
    f.line([(476.6, cy), (487.4, cy)], GRAY_S, 1.1)
    f.line([(482, cy - 5.4), (482, cy + 5.4)], GRAY_S, 1.1)
    f.line([(494, cy), (508, cy)], GRAY_S, 1.2, marker="ar-gray")

    f.node(508, 448, 124, 40,
           [("LN + MLP", 11.2, True, INK), ("768 \u2192 3072 \u2192 768", 9.6, False, MUTED)],
           fill=GRAY_F)
    f.line([(632, cy), (664, cy)], GRAY_S, 1.2, marker="ar-gray")
    f.text(668, 472, "to block i+1", 9.8, "start", False, FAINT)

    # parallel LoRA adapters
    f.node(96, 516, 104, 44,
           [("LoRA  (\u03b1/r)\u00b7B A", 10.2, True, ORANGE_T),
            ("r = 8, \u03b1 = 16 \u00b7 24.6 K", 9.2, False, ORANGE_T)],
           fill=ORANGE_F, stroke=ORANGE_S, sw=1.1)
    f.line([(148, 488), (148, 516)], ORANGE_S, 1.2, marker="ar-orange")
    f.line([(200, 538), (218, 538), (218, 481)], ORANGE_S, 1.2, marker="ar-orange")

    f.node(360, 516, 104, 44,
           [("LoRA  (\u03b1/r)\u00b7B A", 10.2, True, ORANGE_T),
            ("r = 8, \u03b1 = 16 \u00b7 12.3 K", 9.2, False, ORANGE_T)],
           fill=ORANGE_F, stroke=ORANGE_S, sw=1.1)
    f.line([(412, 488), (412, 516)], ORANGE_S, 1.2, marker="ar-orange")
    f.line([(464, 538), (482, 538), (482, 481)], ORANGE_S, 1.2, marker="ar-orange")

    f.text(96, 586, "12 blocks \u00d7 36,864 = 0.442 M   |   B zero-init \u00b7 dropout 0.1",
           9.6, "start", False, MUTED, maxw=520)


# ----------------------------------------------------------------------------
# panel (c) -- parameter budget
# ----------------------------------------------------------------------------
def panel_c(f: Fig) -> None:
    f.text(814, 434, "(c)  Trainable parameter budget (log scale)", 13.5,
           bold=True, fill=INK, maxw=556)

    x0 = 858.0                                   # left edge of the axis (=0.5 M)
    dec = 150.0                                  # pixels per decade

    def xx(millions: float) -> float:
        import math
        return x0 + (math.log10(millions) - math.log10(0.5)) * dec

    axis_y = 560
    f.line([(x0, axis_y), (1352, axis_y)], FAINT, 1.2)
    for m, lab in ((1, "1 M"), (10, "10 M"), (100, "100 M")):
        x = xx(m)
        f.line([(x, axis_y), (x, axis_y + 5)], FAINT, 1.2)
        f.text(x, axis_y + 16, lab, 9.8, "middle", False, MUTED)

    # Row labels sit *inside* the bar (the fills are pale enough for dark text),
    # which keeps four rows inside the panel without collisions.
    rows = [
        ("DINOv2 full fine-tune", 86.59, "86.59 M (100%)"),
        ("ConvNeXt-Tiny", 27.83, "27.83 M (100%)"),
        ("DenseNet-201", 18.11, "18.11 M (100%)"),
    ]
    y = 446
    for name, val, lab in rows:
        xe = xx(val)
        f.rect(x0, y, xe - x0, 18, fill=GRAY_F, stroke=GRAY_S, sw=1.2, rx=4)
        f.text(x0 + 9, y + 12.8, name, 10.2, "start", False, INK, maxw=xe - x0 - 18)
        f.text(xe + 9, y + 12.8, lab, 9.6, "start", False, GRAY_T)
        y += 26

    # ours -- at log scale the bar is ~4 units wide, so name and value both
    # stand to its right
    xe = xx(1.047)
    f.rect(x0, y, xe - x0 + 1.8, 18, fill=ORANGE_F, stroke=ORANGE_S, sw=1.2, rx=4)
    f.text(xe + 10, y + 12.8, "MGL-DINOv2 (ours)  \u00b7  1.047 M (1.20%)", 9.9,
           "start", True, ORANGE_T, maxw=300)
    f.text(xe + 10, y + 25.6, "~83\u00d7 fewer than DINOv2 full fine-tune", 9.2,
           "start", False, ORANGE_T, maxw=250)


# ----------------------------------------------------------------------------
# legend
# ----------------------------------------------------------------------------
def legend(f: Fig) -> None:
    items = [(GRAY_F, GRAY_S, "Frozen backbone 86.59 M"),
             (ORANGE_F, ORANGE_S, "Trainable attention LoRA 0.442 M"),
             (MINT_F, MINT_S, "Trainable MGL head 0.605 M"),
             (TEAL_F, TEAL_S, "Classifier & recipe")]
    size, gap, sw_w, sw_h = 10.6, 34.0, 16.0, 12.0
    widths = [sw_w + 6 + text_width(s, size) for _, _, s in items]
    total = sum(widths) + gap * (len(items) - 1)
    x = (W - total) / 2
    for (fill, stroke, s), w in zip(items, widths):
        f.rect(x, 626, sw_w, sw_h, fill=fill, stroke=stroke, sw=1.4, rx=4)
        f.text(x + sw_w + 7, 636, s, size, "start", False, MUTED)
        x += w + gap


# ----------------------------------------------------------------------------
def build() -> Fig:
    f = Fig()
    panel_a(f)
    panel_b(f)
    panel_c(f)
    legend(f)
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--svg", default=os.path.join(here, "figures", "output",
                                                  "fig1_architecture.svg"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    f = build()
    bad = f.audit()
    os.makedirs(os.path.dirname(a.svg), exist_ok=True)
    with open(a.svg, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f.svg())
    print(f"[write] {a.svg}  ({os.path.getsize(a.svg)/1024:.1f} kB)")
    if a.check and bad:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
