"""IBM Docling: layout model, table-structure model and OCR, in this process.

Runs on CPU or GPU. Models come from the Hugging Face Hub on first use.
"""
from __future__ import annotations

import threading
from typing import Optional

from ..ir import BBox, Document, Page, Table
from .base import Item, PageParser, ParserSetupError

KINDS = {"title": "title", "section_header": "heading", "paragraph": "text", "text": "text",
         "list_item": "list_item", "caption": "caption", "footnote": "footnote", "formula": "formula",
         "code": "code", "page_header": "header_footer", "page_footer": "header_footer", "reference": "text"}


class DoclingParser(PageParser):
    name = "docling"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.calls = 0
        self._conv: dict[str, object] = {}
        self._docs: dict[str, object] = {}
        self._lock = threading.Lock()             # Docling's models are not thread-safe

    def ready(self) -> None:
        try:
            import docling.document_converter  # noqa: F401
        except ImportError as e:
            raise ParserSetupError("docling is not installed: pip install -e \".[docling]\"") from e

    def version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version
        for n in ("docling", "docling-slim"):
            try:
                return f"{n} {version(n)}"
            except PackageNotFoundError:
                continue
        return "docling"

    def _converter(self, ocr: bool):
        key = "ocr" if ocr else "digital"
        if key not in self._conv:
            self.ready()
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
            opt = PdfPipelineOptions()
            opt.do_ocr = ocr
            opt.do_table_structure = True
            langs = self.cfg.get("ocr_lang")
            if ocr and langs:
                opt.ocr_options.lang = list(langs)
            if self.cfg.get("device"):
                opt.accelerator_options.device = self.cfg["device"]          # cpu | cuda | mps | auto
            self._conv[key] = DocumentConverter(format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=opt),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=opt)})
        return self._conv[key]

    def digital_page(self, doc: Document, page: Page) -> list[Item]:
        # the whole file once: Docling reads the text layer itself, which beats OCR on our render
        with self._lock:
            if doc.path not in self._docs:
                self.calls += 1
                try:
                    self._docs = {doc.path: self._converter(False).convert(doc.path).document}
                except ParserSetupError:
                    raise
                except Exception as e:  # noqa: BLE001 - remembered: the other pages must not convert it all again
                    self._docs = {doc.path: e}
            d = self._docs[doc.path]
            if isinstance(d, Exception):
                raise RuntimeError(f"Docling could not convert the file: {d}") from d
            return self._items(d, page.number, page.width, page.height)

    def page_image(self, image_path: str, page: Page) -> list[Item]:
        from PIL import Image
        with Image.open(image_path) as im:
            w, h = im.size
        with self._lock:
            self.calls += 1
            d = self._converter(True).convert(image_path).document
            return self._items(d, 1, w, h)

    # -- DoclingDocument -> items -------------------------------------------
    def _items(self, d, page_no: int, width: float, height: float) -> list[Item]:
        from docling_core.types.doc import ContentLayer
        pg = d.pages.get(page_no)
        if pg is None or not pg.size or not pg.size.width:
            return []
        sx, sy = width / pg.size.width, height / pg.size.height
        out: list[Item] = []
        for it, _depth in d.iterate_items(page_no=page_no,
                                          included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}):
            prov = next((p for p in (getattr(it, "prov", None) or []) if p.page_no == page_no), None)
            if prov is None:
                continue
            b = prov.bbox.to_top_left_origin(page_height=pg.size.height)
            box = BBox(b.l * sx, b.t * sy, b.r * sx, b.b * sy)
            label = getattr(it.label, "value", str(it.label))
            if getattr(it, "data", None) is not None and hasattr(it.data, "table_cells"):
                t = self._table(it)
                if t:
                    t.caption = it.caption_text(d) or ""
                    out.append(Item("table", box, table=t))
                continue
            if label in ("picture", "chart"):
                out.append(Item("chart" if label == "chart" else "picture", box, text=it.caption_text(d) or ""))
                continue
            text = (getattr(it, "text", "") or "").strip()
            if text:
                kind = KINDS.get(label, "text")
                out.append(Item(kind, box, text=text,
                                level=1 if kind == "title" else int(getattr(it, "level", 1) or 1) + 1
                                if kind == "heading" else 0))
        return out

    @staticmethod
    def _table(it) -> Optional[Table]:
        data = it.data
        n, m = data.num_rows, data.num_cols
        if not n or not m:
            return None
        rows: list[list[Optional[str]]] = [["" for _ in range(m)] for _ in range(n)]
        spans, head = {}, set()
        for c in data.table_cells:
            r0, c0 = c.start_row_offset_idx, c.start_col_offset_idx
            r1, c1 = min(n, c.end_row_offset_idx), min(m, c.end_col_offset_idx)
            for r in range(r0, r1):
                for k in range(c0, c1):
                    rows[r][k] = None
            rows[r0][c0] = " ".join((c.text or "").split())
            if r1 - r0 > 1 or c1 - c0 > 1:
                spans[(r0, c0)] = (r1 - r0, c1 - c0)
            if c.column_header:
                head.add(r0)
        hr = 0
        while hr in head:
            hr += 1
        return Table(rows=rows, header_rows=max(1, min(hr, n - 1)) if n > 1 else 1, spans=spans)
