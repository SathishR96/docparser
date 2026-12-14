from __future__ import annotations

from pathlib import Path

from ..ir import Document


def load(path: str, workdir: str, cfg: dict | None = None) -> Document:
    cfg = cfg or {}
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        from .pdf import load_pdf
        return load_pdf(path, workdir, dpi=cfg.get("dpi", 200),
                        scanned_char_threshold=cfg.get("scanned_char_threshold", 40))
    if ext == ".docx":
        from .docx_loader import load_docx
        return load_docx(path, workdir)
    if ext == ".pptx":
        from .pptx_loader import load_pptx
        return load_pptx(path, workdir, include_notes=cfg.get("include_notes", True))
    raise ValueError(f"unsupported file type: {ext} (pdf, docx, pptx)")
