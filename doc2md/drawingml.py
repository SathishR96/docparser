"""Read DrawingML (shared by PPTX slides and DOCX drawings) into a shape Soup,
and SmartArt data models into a Graph.

Works on lxml elements by local-name so the same code covers p:sp / p:cxnSp /
p:grpSp (PowerPoint) and wps:wsp / wpg:wgp / wpg:grpSp / wpc:wpc (Word).
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Optional

from lxml import etree

from .ir import BBox, Edge, Graph, Node, Shape
from .shapes import LINE_PRESETS, RawConnector, RawShape, Soup

Transform = Callable[[float, float], tuple[float, float]]
IDENT: Transform = lambda x, y: (x, y)  # noqa: E731


def ln(el) -> str:
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def child(el, name: str):
    for c in el:
        if ln(c) == name:
            return c
    return None


def desc(el, name: str) -> Iterable:
    return (d for d in el.iter() if ln(d) == name)


def first_desc(el, name: str):
    return next(desc(el, name), None)


def text_of(el) -> str:
    """Paragraph-aware text of a shape (a:p or w:p paragraphs, a:t / w:t runs)."""
    paras = []
    for p in el.iter():
        if ln(p) == "p":
            # skip paragraphs nested inside another counted paragraph
            parent = p.getparent()
            nested = False
            while parent is not None and parent is not el:
                if ln(parent) == "p":
                    nested = True
                    break
                parent = parent.getparent()
            if nested:
                continue
            t = "".join((x.text or "") for x in p.iter() if ln(x) == "t")
            if t.strip():
                paras.append(t.strip())
    if not paras:
        t = "".join((x.text or "") for x in el.iter() if ln(x) == "t")
        return t.strip()
    return "\n".join(paras)


def _xfrm(el):
    for pr in ("spPr", "grpSpPr"):
        sp = child(el, pr)
        if sp is not None:
            x = child(sp, "xfrm")
            if x is not None:
                return x
    x = child(el, "xfrm")  # p:graphicFrame keeps it at top level
    return x


def _box(xf) -> Optional[tuple[float, float, float, float, float, bool, bool]]:
    if xf is None:
        return None
    off, ext = child(xf, "off"), child(xf, "ext")
    if off is None or ext is None:
        return None
    x, y = float(off.get("x", 0)), float(off.get("y", 0))
    w, h = float(ext.get("cx", 0)), float(ext.get("cy", 0))
    rot = float(xf.get("rot", 0)) / 60000.0
    return x, y, w, h, rot, xf.get("flipH") in ("1", "true"), xf.get("flipV") in ("1", "true")


def _group_transform(grp, parent: Transform) -> Transform:
    xf = _xfrm(grp)
    if xf is None:
        return parent
    off, ext = child(xf, "off"), child(xf, "ext")
    choff, chext = child(xf, "chOff"), child(xf, "chExt")
    if None in (off, ext, choff, chext):
        return parent
    ox, oy = float(off.get("x")), float(off.get("y"))
    ex, ey = float(ext.get("cx")) or 1, float(ext.get("cy")) or 1
    cx, cy = float(choff.get("x")), float(choff.get("y"))
    cex, cey = float(chext.get("cx")) or 1, float(chext.get("cy")) or 1

    def t(x: float, y: float) -> tuple[float, float]:
        return parent(ox + (x - cx) * ex / cex, oy + (y - cy) * ey / cey)
    return t


def _line_props(sp) -> dict:
    spPr = child(sp, "spPr")
    out = {"border": None, "fill": None, "head": False, "tail": False, "dashed": False,
           "thick": False, "arrow_info": False}
    if spPr is None:
        return out
    if child(spPr, "noFill") is not None:
        out["fill"] = False
    elif any(child(spPr, k) is not None for k in ("solidFill", "gradFill", "pattFill", "blipFill")):
        out["fill"] = True
    lnel = child(spPr, "ln")
    if lnel is not None:
        if child(lnel, "noFill") is not None:
            out["border"] = False
        elif child(lnel, "solidFill") is not None or lnel.get("w"):
            out["border"] = True
        he, te = child(lnel, "headEnd"), child(lnel, "tailEnd")
        if he is not None or te is not None:
            out["arrow_info"] = True
        out["head"] = he is not None and he.get("type", "none") != "none"
        out["tail"] = te is not None and te.get("type", "none") != "none"
        dash = child(lnel, "prstDash")
        out["dashed"] = dash is not None and dash.get("val", "solid") != "solid"
        out["thick"] = float(lnel.get("w", 0) or 0) >= 38100   # >= 3 pt
    return out


def _endpoints(x, y, w, h, rot, fh, fv) -> tuple[tuple[float, float], tuple[float, float]]:
    sx, ex = (x + w, x) if fh else (x, x + w)
    sy, ey = (y + h, y) if fv else (y, y + h)
    if rot:
        cx, cy = x + w / 2, y + h / 2
        a = math.radians(rot)

        def r(px, py):
            dx, dy = px - cx, py - cy
            return cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a)
        return r(sx, sy), r(ex, ey)
    return (sx, sy), (ex, ey)


def soup_from(container, transform: Transform = IDENT, soup: Optional[Soup] = None,
              skip: Optional[Callable] = None) -> Soup:
    """Walk a p:spTree / wpg:wgp / wpc:wpc / group and collect shapes and connectors."""
    soup = soup or Soup()
    for el in container:
        name = ln(el)
        if skip and skip(el):
            continue
        if name in ("grpSp", "wgp", "wpc"):
            soup_from(el, _group_transform(el, transform), soup, skip)
            continue
        if name not in ("sp", "wsp", "cxnSp"):
            continue
        b = _box(_xfrm(el))
        if b is None:
            continue
        x, y, w, h, rot, fh, fv = b
        cnv = first_desc(el, "cNvPr")
        sid = cnv.get("id") if cnv is not None else str(id(el))
        geom = first_desc(el, "prstGeom")
        preset = geom.get("prst", "") if geom is not None else ""
        props = _line_props(el)
        is_conn = name == "cxnSp" or first_desc(el, "cNvCnPr") is not None or preset in LINE_PRESETS
        if is_conn:
            (p0, p1) = _endpoints(x, y, w, h, rot, fh, fv)
            p0, p1 = transform(*p0), transform(*p1)
            st, en = first_desc(el, "stCxn"), first_desc(el, "endCxn")
            soup.connectors.append(RawConnector(
                id=sid, start=p0, end=p1,
                start_id=st.get("id") if st is not None else None,
                end_id=en.get("id") if en is not None else None,
                head_arrow=props["head"], tail_arrow=props["tail"] if props["arrow_info"] else True,
                dashed=props["dashed"], thick=props["thick"], text=text_of(el),
                arrow_info_present=props["arrow_info"]))
            continue
        (ax, ay), (bx, by) = transform(x, y), transform(x + w, y + h)
        bbox = BBox(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        cnvsp = first_desc(el, "cNvSpPr")
        is_tb = (cnvsp is not None and cnvsp.get("txBox") in ("1", "true"))
        has_style = child(el, "style") is not None
        border = props["border"] if props["border"] is not None else has_style
        fill = props["fill"] if props["fill"] is not None else has_style
        if is_tb and props["border"] is None:
            border = False
        if not preset and first_desc(el, "custGeom") is not None:
            preset = "custom"
        soup.shapes.append(RawShape(id=sid, preset=preset, text=text_of(el), bbox=bbox,
                                    has_border=bool(border), has_fill=bool(fill), is_textbox=is_tb))
    return soup


# ------------------------------------------------------------------ SmartArt
def smartart_graph(data_xml: bytes, layout_xml: Optional[bytes] = None) -> tuple[Optional[Graph], list[str]]:
    """SmartArt keeps its logical structure in the data part: points (boxes)
    and parOf connections. Returns (graph, bullet_lines). For list-type layouts
    the graph is None and the text comes back as nested bullets instead."""
    root = etree.fromstring(data_xml)
    layout = ""
    if layout_xml:
        lroot = etree.fromstring(layout_xml)
        layout = (lroot.get("uniqueId") or "").lower()
    pts: dict[str, dict] = {}
    for pt in desc(root, "pt"):
        typ = pt.get("type", "node")
        if typ not in ("node", "doc"):
            continue
        tb = child(pt, "t")
        txt = text_of(tb) if tb is not None else ""
        pts[pt.get("modelId")] = {"type": typ, "text": txt}
    par: list[tuple[str, str, int]] = []
    for cx in desc(root, "cxn"):
        if cx.get("type", "parOf") != "parOf":
            continue
        s, d = cx.get("srcId"), cx.get("destId")
        if s in pts and d in pts:
            par.append((s, d, int(cx.get("srcOrd", 0))))
    doc_ids = {k for k, v in pts.items() if v["type"] == "doc"}
    children: dict[str, list[tuple[int, str]]] = {}
    for s, d, o in par:
        children.setdefault(s, []).append((o, d))
    for v in children.values():
        v.sort()
    tops = [d for o, d in sorted(children.get(next(iter(doc_ids), ""), []))]

    if "list" in layout and not any(k in layout for k in ("process", "cycle", "hierarchy")):
        lines: list[str] = []

        def walk(nid: str, depth: int) -> None:
            if pts[nid]["text"]:
                lines.append("  " * depth + "- " + pts[nid]["text"].replace("\n", " "))
            for _, c in children.get(nid, []):
                walk(c, depth + 1)
        for t in tops:
            walk(t, 0)
        return None, lines

    g = Graph(kind="block", notes=[f"SmartArt layout: {layout.rsplit('/', 1)[-1] or 'unknown'}"])
    for k in [k for k in pts if k not in doc_ids]:
        g.nodes.append(Node(id=f"sa{len(g.nodes) + 1}", label=pts[k]["text"], shape=Shape.ROUNDED))
        pts[k]["nid"] = g.nodes[-1].id
    hier = any(k in layout for k in ("hierarchy", "orgchart", "hchart"))
    if hier or not any(k in layout for k in ("process", "cycle", "arrow", "chevron")):
        for s, d, _ in par:
            if s in doc_ids:
                continue
            g.edges.append(Edge(pts[s]["nid"], pts[d]["nid"], arrow_end=not hier))
        g.direction = "TD"
    else:
        seq = [pts[t]["nid"] for t in tops]
        for a, b in zip(seq, seq[1:]):
            g.edges.append(Edge(a, b))
        if "cycle" in layout and len(seq) > 2:
            g.edges.append(Edge(seq[-1], seq[0]))
        # sub-points become child boxes hanging off their step
        for t in tops:
            for _, c in children.get(t, []):
                g.edges.append(Edge(pts[t]["nid"], pts[c]["nid"], arrow_end=False))
        g.direction = "LR" if "process" in layout or "chevron" in layout else "TD"
    g.nodes = [n for n in g.nodes if n.label or any(e.source == n.id or e.target == n.id for e in g.edges)]
    return g, []
