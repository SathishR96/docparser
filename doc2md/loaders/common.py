from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import pymupdf
from PIL import Image

from ..ir import BBox

log = logging.getLogger(__name__)

def _soffice_candidates() -> list[str]:
    """Where LibreOffice lives on Windows, macOS and the common Linux installs
    (distro package, snap, flatpak-exported, tarball in /opt)."""
    import glob
    home = os.path.expanduser("~")
    c = [os.environ.get("DOC2MD_SOFFICE", ""), "soffice", "libreoffice"]
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        c.append(os.path.join(base, "LibreOffice", "program", "soffice.exe"))
    c += ["/Applications/LibreOffice.app/Contents/MacOS/soffice",
          os.path.join(home, "Applications/LibreOffice.app/Contents/MacOS/soffice"),
          "/usr/bin/soffice", "/usr/lib/libreoffice/program/soffice", "/usr/lib64/libreoffice/program/soffice",
          "/snap/bin/libreoffice", "/var/lib/flatpak/exports/bin/org.libreoffice.LibreOffice",
          os.path.join(home, ".local/share/flatpak/exports/bin/org.libreoffice.LibreOffice")]
    c += sorted(glob.glob("/opt/libreoffice*/program/soffice"), reverse=True)
    return [x for x in c if x]


def find_soffice() -> Optional[str]:
    for c in _soffice_candidates():
        p = shutil.which(c) or (c if os.path.isfile(c) and os.access(c, os.X_OK) else None)
        if p:
            return p
    return None


def office_to_pdf(path: str, outdir: str, timeout: int = 180) -> Optional[str]:
    """Render DOCX/PPTX to PDF with LibreOffice, so pages can be shown to the
    vision model and to the critic. Returns None when LibreOffice is missing.
    Each run gets its own throw-away LibreOffice profile, so it works while
    LibreOffice is open on the desktop and when several conversions run at once."""
    import tempfile
    exe = find_soffice()
    if not exe:
        return None
    Path(outdir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="doc2md_lo_") as prof:
        try:
            subprocess.run([exe, f"-env:UserInstallation={Path(prof).resolve().as_uri()}", "--headless",
                            "--norestore", "--convert-to", "pdf", "--outdir", str(Path(outdir).resolve()),
                            str(Path(path).resolve())],
                           check=True, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except (subprocess.SubprocessError, OSError) as e:
            log.warning("LibreOffice conversion failed: %s", e)
            return None
    out = Path(outdir) / (Path(path).stem + ".pdf")
    return str(out) if out.exists() else None


def render_pdf_pages(pdf_path: str, outdir: str, dpi: int = 200) -> list[tuple[str, int, int]]:
    Path(outdir).mkdir(parents=True, exist_ok=True)
    res = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=dpi)
            p = str(Path(outdir) / f"page_{i:03d}.png")
            pix.save(p)
            res.append((p, pix.width, pix.height))
    return res


def crop(image_path: str, bbox: BBox, out_path: str, pad: float = 8) -> str:
    img = Image.open(image_path)
    w, h = img.size
    box = (max(0, int(bbox.x0 - pad)), max(0, int(bbox.y0 - pad)),
           min(w, int(bbox.x1 + pad)), min(h, int(bbox.y1 + pad)))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.crop(box).save(out_path)
    return out_path


def save_image_blob(blob: bytes, out_path: str) -> Optional[str]:
    """Save an embedded picture as PNG (EMF/WMF and other formats PIL can't
    open are kept as-is and skipped for vision work)."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        import io
        img = Image.open(io.BytesIO(blob))
        img.load()
        if img.mode not in ("RGB", "L", "RGBA"):
            img = img.convert("RGB")
        img.save(out_path)
        return out_path
    except Exception:  # noqa: BLE001 - unknown image formats are common in Office files
        raw = str(Path(out_path).with_suffix(".bin"))
        Path(raw).write_bytes(blob)
        return None
