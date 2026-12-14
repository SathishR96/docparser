"""Classical computer vision: a second pair of eyes next to the model.

* detect_shapes   closed outlines in a diagram and their geometric shape
                  (rectangle, rounded, stadium, diamond, parallelogram,
                  trapezoid, hexagon, circle, document, cylinder). Used to
                  vote on the model's shape choices and to spot boxes the
                  model missed.
* detect_grid     ruling lines of a bordered table: row/column count, merged
                  cells and cell boxes. Used to check the model's table and to
                  split very tall tables.
* row_gaps        whitespace gaps between rows of a borderless table.
* overlay_marks   draw each node's box and id on the picture ("set of marks"),
                  so the model traces arrows between visible, named boxes.
* tiles           overlapping tiles for diagrams too big to read in one view.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ir import BBox, Shape

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _read_gray(path: str) -> Optional[np.ndarray]:
    if cv2 is None:
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def iou(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    u = a.w * a.h + b.w * b.h - inter
    return inter / u if u > 0 else 0.0


# ------------------------------------------------------------------- shapes
@dataclass
class CvShape:
    bbox: BBox
    shape: Shape
    confidence: float
    features: dict = field(default_factory=dict)


def _side_profiles(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Depth of the outline from each bbox side, sampled along that side,
    normalised by the shape's size across that side."""
    h, w = mask.shape
    cols, rows = mask.any(axis=0), mask.any(axis=1)
    top = np.where(cols, mask.argmax(axis=0), h).astype(float) / h
    bottom = np.where(cols, mask[::-1].argmax(axis=0), h).astype(float) / h
    left = np.where(rows, mask.argmax(axis=1), w).astype(float) / w
    right = np.where(rows, mask[:, ::-1].argmax(axis=1), w).astype(float) / w
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def _at(p: np.ndarray, f: float) -> float:
    n = len(p)
    i = min(n - 1, max(0, int(f * (n - 1))))
    k = max(1, n // 40)
    return float(np.median(p[max(0, i - k): i + k + 1]))


@dataclass
class Side:
    kind: str            # flat | slant+ | slant- | pointed | convex | wavy | other
    flat_mid: bool       # middle half of the side touches the bbox
    e0: float            # depth near the start / end of the side
    e1: float
    m: float
    bend: float = 0.0    # for U-shaped sides: 0 = straight halves, larger = rounder


TOL = 0.05


def side_kind(p: np.ndarray, px: float = 100.0) -> Side:
    """Describe one side from its depth profile (0 = touches the bbox), in
    units of the shape's size across that side (`px` pixels)."""
    n = len(p)
    if n < 8:
        return Side("other", False, 0, 0, 0)
    e0, e1 = _at(p, 0.02), _at(p, 0.98)
    q0, q1, m = _at(p, 0.25), _at(p, 0.75), _at(p, 0.5)
    flat_mid = max(q0, m, q1) < TOL
    core = p[n // 12: n - n // 12]
    noise = 1.5 / max(px, 1)                       # ~1.5 px
    touching = float((p > noise).mean())             # share of the side away from the bbox
    D = max(e0, e1)
    if core.max() < TOL and touching < 0.5:
        return Side("flat", True, e0, e1, m)         # straight, maybe rounded corners
    x = np.linspace(0, 1, len(core))
    a, b = np.polyfit(x, core, 1)
    resid = float(np.abs(core - (a * x + b)).mean())
    if abs(a) > 0.08 and resid < 0.03 and min(e0, e1) < 0.07:
        return Side("slant+" if a > 0 else "slant-", flat_mid, e0, e1, m)
    if m < 0.03 and e0 > 0.05 and e1 > 0.05 and touching >= 0.5:
        # a U: straight halves = point (diamond, hexagon); curved = round
        i = int(np.argmin(np.convolve(p, np.ones(3) / 3, mode="same")[n // 4: 3 * n // 4])) + n // 4
        devs = []
        for seg in (p[: i + 1], p[i:]):
            if len(seg) < 4:
                continue
            xs = np.linspace(0, 1, len(seg))
            chord = seg[0] + (seg[-1] - seg[0]) * xs
            devs.append(float(np.abs(seg - chord).max() / max(abs(seg[0] - seg[-1]), 1e-6)))
        bend = max(devs) if devs else 0
        return Side("pointed" if bend < 0.2 else "convex", flat_mid, e0, e1, m, bend)
    k = max(3, len(core) // 12)
    sm = np.convolve(core, np.ones(k) / k, mode="valid")
    d = np.sign(np.diff(sm))
    d = d[d != 0]
    turns = int(np.sum(d[1:] != d[:-1])) if len(d) > 1 else 0
    if 1 <= turns <= 5 and (sm.max() - sm.min()) > 0.05:
        return Side("wavy", flat_mid, e0, e1, m)
    return Side("other", flat_mid, e0, e1, m)


def classify_mask(mask: np.ndarray, gray: Optional[np.ndarray] = None) -> tuple[Shape, float, dict]:
    """Classify one filled shape mask (bool array cropped to its bbox) from
    what each of its four sides looks like, the way a person names a shape
    from its outline. `ink` (same crop of the strokes) reveals inner lines."""
    h, w = mask.shape
    if h < 8 or w < 8:
        return Shape.UNKNOWN, 0.0, {}
    extent = float(mask.mean())
    aspect = w / h
    S = {k: side_kind(p, h if k in ("top", "bottom") else w) for k, p in _side_profiles(mask).items()}
    t, b, l, r = S["top"], S["bottom"], S["left"], S["right"]
    q = max(2, min(h, w) // 4)
    cf = float(np.mean([mask[:q, :q].mean(), mask[:q, -q:].mean(), mask[-q:, :q].mean(), mask[-q:, -q:].mean()]))
    feats = {"extent": round(extent, 3), "aspect": round(aspect, 2), "corner_fill": round(cf, 3),
             "sides": "/".join(x.kind for x in (t, b, l, r))}
    fm = lambda *xs: all(x.flat_mid for x in xs)  # noqa: E731
    deep_ends = lambda x: (x.e0 + x.e1) / 2 > 0.1  # noqa: E731
    tips = all(x.m < 0.06 and deep_ends(x) for x in (t, b, l, r))

    u = lambda x: x.kind in ("pointed", "convex")  # noqa: E731
    if all(u(x) for x in (t, b, l, r)) and 0.4 <= extent <= 0.66:
        n_pt = sum(x.kind == "pointed" for x in (t, b, l, r))
        return Shape.DECISION, 0.92 if n_pt >= 3 else 0.8, feats
    if tips and 0.7 <= extent <= 0.85 and all(x.kind in ("convex", "other") for x in (t, b, l, r)):
        return (Shape.CIRCLE, 0.88, feats) if 0.8 <= aspect <= 1.25 else (Shape.TERMINATOR, 0.65, feats)
    if fm(t, b) and u(l) and u(r) and 0.65 <= extent <= 0.92 and (l.bend + r.bend) / 2 < 0.24:
        return Shape.HEXAGON, 0.85 if l.kind == r.kind == "pointed" else 0.65, feats
    if fm(t, b) and l.kind.startswith("slant") and r.kind.startswith("slant"):
        if l.kind == r.kind:     # both sides move inward the same way: trapezoid
            return (Shape.MANUAL_OPERATION if l.kind == "slant+" else Shape.TRAPEZOID_ALT), 0.85, feats
        return (Shape.IO if l.kind == "slant-" else Shape.IO_ALT), 0.85, feats
    if fm(t, b) and l.kind == "convex" and r.kind == "convex":
        return Shape.TERMINATOR, 0.85, feats
    if fm(t, b) and l.flat_mid and l.e0 < TOL and l.e1 < TOL and r.kind == "convex":
        return Shape.DELAY, 0.8, feats
    if fm(l, r) and t.kind == "convex" and b.kind == "convex" and extent > 0.8:
        return Shape.DATABASE, 0.8, feats
    if t.kind.startswith("slant") and fm(b, r) and l.m < TOL and l.e1 < TOL:
        return Shape.MANUAL_INPUT, 0.8, feats
    if fm(t) and l.m < TOL and r.m < TOL and not b.flat_mid and extent > 0.8:
        return Shape.DOCUMENT, 0.7, feats
    if fm(t, b, l, r) and extent > 0.88:
        if gray is not None and _has_side_bars(gray):
            return Shape.SUBROUTINE, 0.8, feats
        if cf < 0.985:
            return Shape.ROUNDED, 0.75 if cf < 0.97 else 0.55, feats
        return Shape.PROCESS, 0.9, feats
    return Shape.UNKNOWN, 0.2, feats


def _has_side_bars(gray: np.ndarray) -> bool:
    """Vertical strokes just inside both side edges (predefined process).
    A bar must contrast with its row in >= 85% of the rows, which text
    (a few rows only) never does."""
    h, w = gray.shape
    if w < 30 or h < 12:
        return False
    rows = gray[int(h * 0.12): int(h * 0.88)].astype(np.int16)
    med = np.median(rows, axis=1, keepdims=True)
    dark = np.abs(rows - med) > 25

    def bar(lo: float, hi: float) -> bool:
        best = 0.0
        for x in range(int(lo * w), max(int(lo * w) + 1, int(hi * w))):
            best = max(best, float(dark[:, max(0, x - 1): x + 2].any(axis=1).mean()))
        return best > 0.85
    return bar(0.05, 0.2) and bar(0.8, 0.95)


def _ink(gray: np.ndarray, hsv: Optional[np.ndarray]) -> np.ndarray:
    g = cv2.medianBlur(gray, 3)
    bg = float(np.percentile(g, 90))
    ink = (g < bg - 45).astype(np.uint8) * 255
    if hsv is not None:
        ink |= ((hsv[..., 1] > 60) & (hsv[..., 2] > 40)).astype(np.uint8) * 255
    return ink


def detect_shapes(path: str, min_area_frac: float = 0.0006, max_area_frac: float = 0.5) -> list[CvShape]:
    """Find closed shapes two ways and merge:
    A) outlined shapes: the hole inside a closed outline (connectors attach
       outside, so the hole is clean);
    B) filled shapes: solid regions after an opening that erases thin
       strokes (outlines, connectors, text)."""
    if cv2 is None:
        return []
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, W = gray.shape
    total = H * W
    ink = _ink(gray, hsv)
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    cands: list[tuple[np.ndarray, str]] = []
    cs, hier = cv2.findContours(ink_c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for i, c in enumerate(cs):
            if hier[0][i][3] != -1:                  # a hole = interior of an outline
                cands.append((c, "hole"))
    # two strengths: the small one keeps sharp corners, the large one cuts
    # filled shapes apart where thick or overlapping connectors join them
    for k in sorted({max(5, int(round(min(H, W) / 150)) | 1), max(9, int(round(min(H, W) / 70)) | 1)}):
        solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        cs2, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cands += [(c, f"solid{k}") for c in cs2]

    out: list[CvShape] = []
    for c, how in cands:
        x, y, w, h = cv2.boundingRect(c)
        a = cv2.contourArea(c)
        if a < total * min_area_frac or a > total * max_area_frac or w < 16 or h < 12:
            continue
        hull_a = cv2.contourArea(cv2.convexHull(c))
        solidity = a / max(hull_a, 1)
        if solidity < 0.8:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [c - [x, y]], -1, 1, thickness=-1)
        if how != "hole":
            # shave off arrowheads / connector stubs stuck to a filled shape
            sk = max(3, int(0.15 * min(w, h)))
            m2 = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (sk, sk)))
            ys, xs = np.nonzero(m2)
            if len(xs) == 0:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            mask = m2[y0:y1, x0:x1]
            x, y, w, h = x + x0, y + y0, x1 - x0, y1 - y0
        if how == "hole":
            # the hole is inside the stroke: grow it back to the outline's middle
            mask = cv2.copyMakeBorder(mask, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))[2:-2, 2:-2]
        shape, conf, feats = classify_mask(mask.astype(bool), gray[y:y + h, x:x + w])
        if shape == Shape.UNKNOWN:
            continue
        feats.update(solidity=round(solidity, 3), via=how)
        out.append(CvShape(BBox(x, y, x + w, y + h), shape, conf, feats))
    out.sort(key=lambda s: -s.confidence)
    kept: list[CvShape] = []
    for s in out:
        if any(iou(s.bbox, k.bbox) > 0.75 for k in kept):
            continue
        kept.append(s)
    return kept


def vote_shape(node_bbox: BBox, model_shape: Shape, cv_shapes: list[CvShape],
               min_conf: float = 0.7) -> tuple[Shape, Optional[CvShape], str]:
    """Return (shape to use, matched cv shape, reason). Geometry wins over the
    model only for outlines geometry measures reliably and only when sure."""
    best, bi = None, 0.0
    for s in cv_shapes:
        v = iou(node_bbox, s.bbox)
        if v > bi:
            best, bi = s, v
    if best is None or bi < 0.5:
        return model_shape, None, ""
    if best.shape == model_shape:
        return model_shape, best, "agree"
    # measured on the benchmark (python -m doc2md.bench): these are ~100% precise
    # when confident; process / rounded / terminator / subroutine are not, so
    # for those the model keeps the final say
    reliable = {Shape.DECISION, Shape.CIRCLE, Shape.DATABASE, Shape.IO, Shape.IO_ALT,
                Shape.MANUAL_OPERATION, Shape.TRAPEZOID_ALT, Shape.HEXAGON}
    if best.shape in reliable and best.confidence >= min_conf and model_shape not in (Shape.NOTE, Shape.TEXT):
        return best.shape, best, f"geometry says {best.shape.value}, model said {model_shape.value}"
    return model_shape, best, "kept model shape"


# --------------------------------------------------------------------- table
@dataclass
class Grid:
    rows: int
    cols: int
    row_lines: list[int]
    col_lines: list[int]
    spans: dict[tuple[int, int], tuple[int, int]]
    covered: set[tuple[int, int]]

    def cell_box(self, r: int, c: int) -> BBox:
        rs, cs = self.spans.get((r, c), (1, 1))
        return BBox(self.col_lines[c], self.row_lines[r], self.col_lines[c + cs], self.row_lines[r + rs])


def _cluster(vals: list[int], tol: int) -> list[int]:
    vals = sorted(vals)
    groups: list[list[int]] = []
    for v in vals:
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [int(np.median(g)) for g in groups]


def detect_grid(path: str) -> Optional[Grid]:
    """Ruled-table structure. None for borderless tables."""
    gray = _read_gray(path)
    if gray is None:
        return None
    H, W = gray.shape
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, W // 25), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, H // 25)))
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    hl = cv2.dilate(hl, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    vl = cv2.dilate(vl, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    hy = [y for y in range(H) if hl[y].sum() > 255 * W * 0.25]
    vx = [x for x in range(W) if vl[:, x].sum() > 255 * H * 0.25]
    rows_y = _cluster(hy, 4)
    cols_x = _cluster(vx, 4)
    if len(rows_y) < 3 or len(cols_x) < 3:
        return None
    R, C = len(rows_y) - 1, len(cols_x) - 1

    def hline(y: int, x0: int, x1: int) -> bool:      # is there a rule on y between x0..x1 ?
        band = hl[max(0, y - 3): y + 4, x0 + 3: max(x0 + 4, x1 - 3)]
        return band.size > 0 and (band.max(axis=0) > 0).mean() > 0.6

    def vline(x: int, y0: int, y1: int) -> bool:
        band = vl[y0 + 3: max(y0 + 4, y1 - 3), max(0, x - 3): x + 4]
        return band.size > 0 and (band.max(axis=1) > 0).mean() > 0.6

    # union-find over cells: no rule between neighbours = same merged cell
    parent = {(r, c): (r, c) for r in range(R) for c in range(C)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for r in range(R):
        for c in range(C):
            if c + 1 < C and not vline(cols_x[c + 1], rows_y[r], rows_y[r + 1]):
                parent[find((r, c + 1))] = find((r, c))
            if r + 1 < R and not hline(rows_y[r + 1], cols_x[c], cols_x[c + 1]):
                parent[find((r + 1, c))] = find((r, c))
    groups: dict = {}
    for cell in parent:
        groups.setdefault(find(cell), []).append(cell)
    spans, covered = {}, set()
    for cells in groups.values():
        r0, c0 = min(x[0] for x in cells), min(x[1] for x in cells)
        r1, c1 = max(x[0] for x in cells), max(x[1] for x in cells)
        if len(cells) != (r1 - r0 + 1) * (c1 - c0 + 1):
            continue   # not rectangular: leave unmerged
        if len(cells) > 1:
            spans[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1)
            covered |= {x for x in cells if x != (r0, c0)}
    return Grid(R, C, rows_y, cols_x, spans, covered)


def row_gaps(path: str, min_gap: int = 6) -> list[int]:
    """y positions of horizontal whitespace bands (borderless table rows)."""
    gray = _read_gray(path)
    if gray is None:
        return []
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ink = bw.sum(axis=1) > 0
    gaps, start = [], None
    for y, v in enumerate(ink):
        if not v and start is None:
            start = y
        elif v and start is not None:
            if y - start >= min_gap:
                gaps.append((start + y) // 2)
            start = None
    return gaps


# ---------------------------------------------------------------- overlays
_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 140, 140), (240, 50, 230), (128, 128, 0), (0, 0, 128), (170, 110, 40)]


def _tag_font(size: int):
    """A readable font for the id tags on every OS: the model has to read them."""
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arialbd.ttf", "arial.ttf", "Arial Bold.ttf",
                 "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc", "LiberationSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1: scalable built-in font
    except TypeError:
        return ImageFont.load_default()


def overlay_marks(path: str, marks: list[tuple[str, BBox]], out_path: str) -> str:
    """Outline each node and put its id in a tag at its top-left corner."""
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)
    size = max(12, int(min(img.size) / 45))
    font = _tag_font(size)
    for i, (nid, b) in enumerate(marks):
        col = _COLORS[i % len(_COLORS)]
        draw.rectangle([b.x0, b.y0, b.x1, b.y1], outline=col, width=max(2, size // 6))
        tb = draw.textbbox((0, 0), nid, font=font)
        tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 6
        tx = max(0, b.x0 - 2)
        ty = b.y0 - th - 1 if b.y0 - th - 1 >= 0 else b.y0 + 1
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=col)
        draw.text((tx + 3, ty + 1), nid, fill=(255, 255, 255), font=font)
    img.save(out_path)
    return out_path


def tiles(w: int, h: int, tile: int, overlap: float = 0.18) -> list[BBox]:
    if w <= tile * 1.15 and h <= tile * 1.15:
        return [BBox(0, 0, w, h)]
    step = int(tile * (1 - overlap))
    xs = list(range(0, max(1, w - tile), step)) + [max(0, w - tile)]
    ys = list(range(0, max(1, h - tile), step)) + [max(0, h - tile)]
    out = []
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            out.append(BBox(x, y, min(w, x + tile), min(h, y + tile)))
    return out
