"""Scan clean-up before any model looks at a page.

What a person does with a bad photocopy, done with OpenCV:
  * turn the page the right way up (90° steps from line structure;
    180° optionally confirmed by the model)
  * straighten small skews (projection-profile search)
  * flatten uneven lighting / shadows (background division)
  * stretch weak contrast (CLAHE), remove speckle noise
  * enlarge low-resolution scans so small print is legible
Every step is measured first and only applied when needed, and what was done
is returned so it shows up in the trace.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

try:
    import cv2
except ImportError as _e:  # pragma: no cover - OpenCV is a hard dependency in pyproject
    # also raised when a security policy blocks OpenCV's DLL: keep working without it
    cv2 = None
    log.warning("OpenCV unavailable (%s): scan clean-up and geometric shape/table checks are off; "
                "the model does that work alone", _e)


@dataclass
class CleanInfo:
    rotation: int = 0          # degrees applied in 90° steps (clockwise)
    skew: float = 0.0          # degrees corrected
    steps: list[str] = field(default_factory=list)
    scale: float = 1.0


def _binarize(gray: np.ndarray) -> np.ndarray:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def _profile_score(bw: np.ndarray, angle: float) -> float:
    h, w = bw.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    prof = rot.sum(axis=1, dtype=np.float64)
    return float(np.var(prof))


def estimate_skew(gray: np.ndarray, max_angle: float = 12.0) -> float:
    """Angle (degrees, counter-clockwise positive as in OpenCV) that makes text
    lines horizontal. Coarse 1° search, then 0.1° refinement."""
    h, w = gray.shape
    f = 1200.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else gray
    bw = _binarize(small)
    if bw.mean() < 1:           # blank page
        return 0.0
    best = max(np.arange(-max_angle, max_angle + 0.01, 1.0), key=lambda a: _profile_score(bw, a))
    fine = max(np.arange(best - 1, best + 1.001, 0.1), key=lambda a: _profile_score(bw, a))
    return round(float(fine), 2)


def estimate_quarter_turn(gray: np.ndarray) -> int:
    """0 or 90: text lines produce a much spikier row profile than column
    profile. 180/270 cannot be told apart from geometry alone."""
    h, w = gray.shape
    f = 1000.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else gray
    bw = _binarize(small)
    ys, xs = np.nonzero(bw)
    if len(xs) < 50:
        return 0
    bw = bw[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]      # content area only

    def spiky(p: np.ndarray) -> float:                             # scale-free
        return float(np.var(p / (p.mean() + 1e-9)))
    rows = spiky(bw.sum(axis=1, dtype=np.float64))
    cols = spiky(bw.sum(axis=0, dtype=np.float64))
    return 90 if cols > rows * 1.5 else 0


def rotate_quarter(img: np.ndarray, deg: int) -> np.ndarray:
    deg %= 360
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def deskew(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=border)


def noise_level(gray: np.ndarray) -> float:
    return float(np.mean(np.abs(gray.astype(np.int16) - cv2.medianBlur(gray, 3).astype(np.int16))))


def background_unevenness(gray: np.ndarray) -> float:
    k = max(15, (min(gray.shape) // 20) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return float(np.std(bg))


def clean(img_bgr: np.ndarray, cfg: dict | None = None, page_height_in: float | None = None) -> tuple[np.ndarray, CleanInfo]:
    cfg = cfg or {}
    info = CleanInfo()
    img = img_bgr
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if cfg.get("fix_orientation", True):
        q = estimate_quarter_turn(gray)
        if q:
            img = rotate_quarter(img, 90)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            info.rotation = 90
            info.steps.append("rotated 90°")

    if cfg.get("deskew", True):
        a = estimate_skew(gray, cfg.get("max_skew", 12.0))
        if abs(a) >= cfg.get("min_skew", 0.3):
            img = deskew(img, a)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            info.skew = a
            info.steps.append(f"deskewed {a:+.2f}°")

    if cfg.get("flatten_background", True) and background_unevenness(gray) > cfg.get("unevenness_threshold", 12):
        k = max(15, (min(gray.shape) // 20) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        chans = []
        for ch in cv2.split(img):
            bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kernel)
            chans.append(cv2.divide(ch, bg, scale=255))
        img = cv2.merge(chans)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        info.steps.append("flattened uneven lighting")

    if cfg.get("denoise", True) and noise_level(gray) > cfg.get("noise_threshold", 6.0):
        img = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        info.steps.append("denoised")

    # weak contrast = ink and paper close together (faded print, grey photocopy)
    lo, hi = np.percentile(gray, [1, 99])
    if cfg.get("contrast", True) and (hi - lo) < cfg.get("contrast_threshold", 130):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        info.steps.append("contrast enhanced")

    # low-resolution scans: under ~150 dpi small print is unreadable for the model
    min_px = cfg.get("min_long_side_px", 2000)
    if cfg.get("upscale", True) and max(img.shape[:2]) < min_px:
        f = min(3.0, min_px / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        info.scale = f
        info.steps.append(f"upscaled x{f:.1f}")
    return img, info


def clean_file(path: str, out_path: str, cfg: dict | None = None) -> CleanInfo:
    if cv2 is None:
        return CleanInfo(steps=["opencv missing: no clean-up"])
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return CleanInfo(steps=["unreadable image"])
    out, info = clean(img, cfg)
    ok, buf = cv2.imencode(".png", out)
    if ok:
        buf.tofile(out_path)
    return info


def is_blank(path: str, std_threshold: float = 4.0) -> bool:
    if cv2 is None:
        return False
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return img is None or float(np.std(img)) < std_threshold


def rotate_file(path: str, deg: int) -> None:
    if cv2 is None:
        from PIL import Image
        with Image.open(path) as im:
            im.rotate(-deg, expand=True).save(path)   # PIL turns counter-clockwise
        return
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".png", rotate_quarter(img, deg))
    if ok:
        buf.tofile(path)


def dhash(path: str, size: int = 12) -> str:
    """Perceptual hash: identical-looking pictures get the same key even when
    re-encoded or slightly resized."""
    from PIL import Image
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return f"{im.size[0] // 16}x{im.size[1] // 16}:" + "".join("1" if b else "0" for b in bits)
