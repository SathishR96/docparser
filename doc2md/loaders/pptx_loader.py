"""PPTX loader: one Page per slide.

* title placeholder -> heading; body placeholders/text boxes -> bullets with level
* autoshapes + connectors (incl. inside groups) -> exact-shape Graph
* tables with merges; charts -> data tables; SmartArt -> Graph
* pictures -> regions for the vision agents; speaker notes kept
"""
from __future__ import annotations

import logging
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

from ..drawingml import first_desc, ln, smartart_graph, soup_from
from ..ir import BBox, Block, BlockKind, Document, Page, Table
from ..shapes import build_graph
from .common import save_image_blob

log = logging.getLogger(__name__)
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
TITLE_TYPES = {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE, PP_PLACEHOLDER.VERTICAL_TITLE}


def _is_placeholder_el(el) -> bool:
    nv = next((c for c in el if ln(c).startswith("nv")), None)
    return nv is not None and first_desc(nv, "ph") is not None


def _pptx_table(tbl) -> Table:
    rows, spans = [], {}
    for r, row in enumerate(tbl.rows):
        out = []
        for c, cell in enumerate(row.cells):
            if cell.is_spanned:
                out.append(None)
                continue
            out.append(cell.text)
            if cell.is_merge_origin:
                spans[(r, c)] = (cell.span_height, cell.span_width)
        rows.append(out)
    return Table(rows=rows, header_rows=1, spans=spans)


def _chart_table(chart) -> Table | None:
    try:
        plot = chart.plots[0]
        cats = [str(c) for c in plot.categories]
        series = list(plot.series)
        rows = [["Category"] + [s.name or f"Series {i + 1}" for i, s in enumerate(series)]]
        for i, cat in enumerate(cats):
            rows.append([cat] + [("" if s.values[i] is None else f"{s.values[i]:g}") for s in series])
        title = chart.chart_title.text_frame.text if chart.has_title else ""
        return Table(rows=rows, caption=f"Chart: {title}" if title else "Chart data")
    except Exception as e:  # noqa: BLE001
        log.debug("chart read failed: %s", e)
        return None


def load_pptx(path: str, workdir: str, include_notes: bool = True) -> Document:
    wd = Path(workdir)
    (wd / "assets").mkdir(parents=True, exist_ok=True)
    prs = Presentation(path)
    sw, sh = prs.slide_width or 1, prs.slide_height or 1
    doc = Document(path=path, kind="pptx", title=prs.core_properties.title or "")
    for sno, slide in enumerate(prs.slides, 1):
        pg = Page(number=sno, width=sw, height=sh)
        blocks: list[Block] = []

        def bb(shape) -> BBox:
            l, t = shape.left or 0, shape.top or 0
            return BBox(l, t, l + (shape.width or 0), t + (shape.height or 0))

        # 1. drawn diagram (non-placeholder autoshapes and connectors, groups included)
        soup = soup_from(slide.shapes._spTree, skip=lambda el: _is_placeholder_el(el)
                         or ln(el) in ("pic", "graphicFrame"))
        diagram_ids: set[str] = set()
        if soup.looks_like_diagram():
            g = build_graph(soup)
            ys = [s.bbox for s in soup.shapes] or [BBox(0, 0, 0, 0)]
            dbox = BBox(min(b.x0 for b in ys), min(b.y0 for b in ys), max(b.x1 for b in ys), max(b.y1 for b in ys))
            blocks.append(Block(BlockKind.DIAGRAM, graph=g, bbox=dbox, page=sno, source="native-pptx"))
            diagram_ids = {s.id for s in soup.shapes} | {c.id for c in soup.connectors}

        # 2. everything else, shape by shape
        img_no = 0
        for shape in slide.shapes:
            sid = str(shape.shape_id)
            if sid in diagram_ids:
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP and any(str(s.shape_id) in diagram_ids for s in shape.shapes):
                continue
            box = bb(shape)
            if shape.is_placeholder and shape.placeholder_format.type in TITLE_TYPES and shape.has_text_frame:
                if shape.text_frame.text.strip():
                    blocks.append(Block(BlockKind.HEADING, text=shape.text_frame.text.strip().replace("\n", " "),
                                        level=1 if sno == 1 else 2, bbox=box, page=sno, source="native-pptx"))
                continue
            if shape.has_text_frame and shape.text_frame.text.strip():
                paras = [p for p in shape.text_frame.paragraphs if "".join(r.text for r in p.runs).strip()]
                bullets = shape.is_placeholder and shape.placeholder_format.type in (PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT)
                for p in paras:
                    t = "".join(r.text for r in p.runs).strip()
                    if bullets or p.level > 0 or len(paras) > 1:
                        blocks.append(Block(BlockKind.LIST_ITEM, text=t, level=p.level, bbox=box, page=sno,
                                            source="native-pptx"))
                    else:
                        blocks.append(Block(BlockKind.PARAGRAPH, text=t, bbox=box, page=sno, source="native-pptx"))
                continue
            if getattr(shape, "has_table", False) and shape.has_table:
                blocks.append(Block(BlockKind.TABLE, table=_pptx_table(shape.table), bbox=box, page=sno,
                                    source="native-pptx"))
                continue
            if getattr(shape, "has_chart", False) and shape.has_chart:
                t = _chart_table(shape.chart)
                if t:
                    blocks.append(Block(BlockKind.TABLE, table=t, bbox=box, page=sno, source="native-pptx-chart"))
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                img_no += 1
                out = save_image_blob(shape.image.blob, str(wd / "assets" / f"s{sno:03d}_img{img_no}.png"))
                if out:
                    blocks.append(Block(BlockKind.REGION, image_path=out, bbox=box, page=sno,
                                        source="native-pptx", meta={"hint": "embedded_image"}))
                continue
            gd = first_desc(shape._element, "graphicData")
            if gd is not None and gd.get("uri", "").endswith("/diagram"):
                rel = first_desc(gd, "relIds")
                try:
                    dm = slide.part.related_part(rel.get(f"{{{R_NS}}}dm")).blob
                    lo_id = rel.get(f"{{{R_NS}}}lo")
                    lo = slide.part.related_part(lo_id).blob if lo_id else None
                    g, lines = smartart_graph(dm, lo)
                    if g is not None:
                        blocks.append(Block(BlockKind.DIAGRAM, graph=g, bbox=box, page=sno,
                                            source="native-pptx-smartart"))
                    for line in lines:
                        depth = (len(line) - len(line.lstrip())) // 2
                        blocks.append(Block(BlockKind.LIST_ITEM, text=line.strip()[2:], level=depth, bbox=box,
                                            page=sno, source="native-pptx-smartart"))
                except Exception as e:  # noqa: BLE001
                    log.warning("SmartArt on slide %d not read: %s", sno, e)

        # reading order: title first, then top-to-bottom, left-to-right
        blocks.sort(key=lambda b: (b.kind != BlockKind.HEADING, b.bbox.y0 if b.bbox else 0,
                                   b.bbox.x0 if b.bbox else 0))
        if include_notes and slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip() if slide.notes_slide.notes_text_frame else ""
            if notes:
                blocks.append(Block(BlockKind.PARAGRAPH, text=f"> **Speaker notes:** {notes}", page=sno,
                                    source="native-pptx"))
        pg.blocks = blocks
        doc.pages.append(pg)
    return doc
