"""DOCX loader: walks the body in order (paragraphs, tables, drawings).

* headings / lists / bold from styles and numbering
* tables with real row/col spans (gridSpan, vMerge)
* drawing groups and canvases -> exact-shape Graph via shapes.build_graph
* loose anchored shapes between two headings are pooled into one drawing
* SmartArt -> Graph from its data model
* pictures -> regions for the vision agents
"""
from __future__ import annotations

import logging
from pathlib import Path

import docx
from lxml import etree

from ..drawingml import desc, first_desc, ln, smartart_graph, soup_from, text_of
from ..ir import Block, BlockKind, Document, Page, Table
from ..shapes import Soup, build_graph
from .common import save_image_blob

log = logging.getLogger(__name__)
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _w(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def _table(tbl) -> Table:
    rows: list[list] = []
    spans: dict = {}
    vmerge_open: dict[int, tuple[int, int]] = {}   # grid col -> (row, col) of anchor
    for r, tr in enumerate(x for x in tbl if ln(x) == "tr"):
        row: list = []
        col = 0
        for tc in (x for x in tr if ln(x) == "tc"):
            pr = tc.find(_w("tcPr"))
            span = 1
            vm = None
            if pr is not None:
                gs = pr.find(_w("gridSpan"))
                if gs is not None:
                    span = int(gs.get(_w("val"), 1))
                v = pr.find(_w("vMerge"))
                if v is not None:
                    vm = v.get(_w("val"), "continue")
            text = "\n".join(t for t in (text_of(p) for p in tc if ln(p) == "p") if t)
            if vm == "continue" and col in vmerge_open:
                ar, ac = vmerge_open[col]
                rs, cs = spans.get((ar, ac), (1, span))
                spans[(ar, ac)] = (rs + 1, cs)
                row.extend([None] * span)
            else:
                row.append(text)
                row.extend([None] * (span - 1))
                if span > 1:
                    spans[(r, col)] = (1, span)
                if vm == "restart":
                    vmerge_open[col] = (r, col)
                    spans.setdefault((r, col), (1, span))
                else:
                    vmerge_open.pop(col, None)
            col += span
        rows.append(row)
    ncols = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    # Word rarely marks header rows; the first row is the best guess
    return Table(rows=rows, header_rows=1,
                 spans={k: v for k, v in spans.items() if v != (1, 1)})


def _para_text(p) -> str:
    """Runs with **bold** / *italic* kept."""
    out = []
    for r in p.iter(_w("r")):
        t = "".join((x.text or "") if ln(x) == "t" else ("\t" if ln(x) == "tab" else
                    ("\n" if ln(x) in ("br", "cr") else "")) for x in r)
        if not t:
            continue
        rpr = r.find(_w("rPr"))
        b = rpr is not None and rpr.find(_w("b")) is not None and rpr.find(_w("b")).get(_w("val"), "1") not in ("0", "false")
        i = rpr is not None and rpr.find(_w("i")) is not None and rpr.find(_w("i")).get(_w("val"), "1") not in ("0", "false")
        if t.strip() and b:
            t = f"**{t.strip()}** " if t.endswith(" ") else f"**{t.strip()}**"
        elif t.strip() and i:
            t = f"*{t.strip()}*"
        out.append(t)
    return "".join(out).replace("****", "").strip()


def load_docx(path: str, workdir: str) -> Document:
    wd = Path(workdir)
    (wd / "assets").mkdir(parents=True, exist_ok=True)
    d = docx.Document(path)
    doc = Document(path=path, kind="docx", title=d.core_properties.title or "")
    page = Page(number=1)
    doc.pages.append(page)
    part = d.part
    styles = {s.style_id: s.name for s in d.styles}
    pending_anchor = Soup()
    img_no = 0

    def flush_anchor() -> None:
        nonlocal pending_anchor
        if pending_anchor.shapes or pending_anchor.connectors:
            if pending_anchor.looks_like_diagram():
                g = build_graph(pending_anchor)
                g.notes.append("built from separately anchored shapes; positions are approximate")
                page.blocks.append(Block(BlockKind.DIAGRAM, graph=g, source="native-docx", confidence=0.7))
            else:
                for s in pending_anchor.shapes:
                    if s.text.strip():
                        page.blocks.append(Block(BlockKind.PARAGRAPH, text=s.text, source="native-docx"))
        pending_anchor = Soup()

    def handle_drawing(dr) -> None:
        nonlocal img_no
        gd = first_desc(dr, "graphicData")
        uri = gd.get("uri", "") if gd is not None else ""
        if uri.endswith("/diagram"):                                   # SmartArt
            rel = first_desc(gd, "relIds")
            try:
                data = part.related_parts[rel.get(f"{{{R_NS}}}dm")].blob
                lo = rel.get(f"{{{R_NS}}}lo")
                layout = part.related_parts[lo].blob if lo in part.related_parts else None
                g, lines = smartart_graph(data, layout)
            except Exception as e:  # noqa: BLE001
                log.warning("SmartArt read failed: %s", e)
                return
            if g is not None:
                page.blocks.append(Block(BlockKind.DIAGRAM, graph=g, source="native-docx-smartart"))
            for line in lines:
                depth = (len(line) - len(line.lstrip())) // 2
                page.blocks.append(Block(BlockKind.LIST_ITEM, text=line.strip()[2:], level=depth,
                                         source="native-docx-smartart"))
            return
        if uri.endswith("/chart"):
            page.blocks.append(Block(BlockKind.PARAGRAPH, text="*[chart: data not extracted]*",
                                     source="native-docx"))
            return
        blip = first_desc(dr, "blip")
        holder = first_desc(dr, "wgp")
        if holder is None:
            holder = first_desc(dr, "wpc")
        if holder is not None:
            soup = soup_from(holder)
            if soup.looks_like_diagram():
                page.blocks.append(Block(BlockKind.DIAGRAM, graph=build_graph(soup), source="native-docx"))
            else:
                for s in soup.shapes:
                    if s.text:
                        page.blocks.append(Block(BlockKind.PARAGRAPH, text=s.text, source="native-docx"))
            # pictures inside a group still get looked at
        if blip is not None and holder is None:
            rid = blip.get(f"{{{R_NS}}}embed")
            if rid and rid in part.related_parts:
                img_no += 1
                ip = part.related_parts[rid]
                out = save_image_blob(ip.blob, str(wd / "assets" / f"image{img_no}.png"))
                if out:
                    page.blocks.append(Block(BlockKind.REGION, image_path=out, source="native-docx",
                                             meta={"hint": "embedded_image"}))
            return
        wsp = first_desc(dr, "wsp")
        if wsp is not None and holder is None:
            # a single anchored shape: pool it with its neighbours
            anchor = first_desc(dr, "anchor")
            if anchor is not None:
                x = y = 0.0
                for pos in desc(anchor, "positionH"):
                    off = first_desc(pos, "posOffset")
                    x = float(off.text) if off is not None and off.text else 0.0
                for pos in desc(anchor, "positionV"):
                    off = first_desc(pos, "posOffset")
                    y = float(off.text) if off is not None and off.text else 0.0
                ext = first_desc(anchor, "extent")
                cx, cy = float(ext.get("cx", 0)), float(ext.get("cy", 0))
                sub = soup_from(etree.fromstring(
                    f'<g xmlns:x="urn:x">{etree.tostring(wsp).decode()}</g>'))
                for s in sub.shapes:
                    s.bbox.x0, s.bbox.y0, s.bbox.x1, s.bbox.y1 = x, y, x + cx, y + cy
                    pending_anchor.shapes.append(s)
                for c in sub.connectors:
                    fh = c.start[0] > c.end[0]
                    fv = c.start[1] > c.end[1]
                    c.start = (x + (cx if fh else 0), y + (cy if fv else 0))
                    c.end = (x + (0 if fh else cx), y + (0 if fv else cy))
                    pending_anchor.connectors.append(c)
            else:
                t = text_of(wsp)
                if t:
                    page.blocks.append(Block(BlockKind.PARAGRAPH, text=t, source="native-docx"))

    body = d.element.body
    for el in _body_items(body):
        name = ln(el)
        if name == "tbl":
            flush_anchor()
            page.blocks.append(Block(BlockKind.TABLE, table=_table(el), source="native-docx"))
            continue
        if name != "p":
            continue
        for dr in (x for x in el.iter() if ln(x) in ("drawing",)):
            handle_drawing(dr)
        for pict in (x for x in el.iter() if ln(x) == "pict"):          # legacy VML
            t = text_of(pict)
            if t:
                page.blocks.append(Block(BlockKind.PARAGRAPH, text=t, source="native-docx-vml"))
        text = _para_text(el)
        if not text:
            continue
        ppr = el.find(_w("pPr"))
        sid = ""
        if ppr is not None and ppr.find(_w("pStyle")) is not None:
            sid = ppr.find(_w("pStyle")).get(_w("val"), "")
        sname = styles.get(sid, sid).lower()
        numpr = ppr.find(_w("numPr")) if ppr is not None else None
        if sname.startswith("heading") or sname == "title":
            flush_anchor()
            try:
                lvl = 0 if sname == "title" else int(sname.split()[-1])
            except ValueError:
                lvl = 2
            page.blocks.append(Block(BlockKind.HEADING, text=text.replace("**", ""), level=lvl,
                                     source="native-docx"))
        elif numpr is not None or "list" in sname:
            lvl_el = numpr.find(_w("ilvl")) if numpr is not None else None
            lvl = int(lvl_el.get(_w("val"), 0)) if lvl_el is not None else 0
            page.blocks.append(Block(BlockKind.LIST_ITEM, text=text, level=lvl, source="native-docx",
                                     meta={"ordered": "number" in sname}))
        elif sname == "caption":
            page.blocks.append(Block(BlockKind.PARAGRAPH, text=f"*{text}*", source="native-docx"))
        else:
            page.blocks.append(Block(BlockKind.PARAGRAPH, text=text, source="native-docx"))
    flush_anchor()
    return doc


def _body_items(body):
    """Top-level paragraphs and tables, descending into content controls."""
    for el in body:
        n = ln(el)
        if n == "sdt":
            content = next((c for c in el if ln(c) == "sdtContent"), None)
            if content is not None:
                yield from _body_items(content)
        elif n in ("p", "tbl"):
            yield el
