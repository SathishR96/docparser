"""Turn the raw drawing objects of a PPTX slide or DOCX drawing into a Graph.

This is the deterministic "reading the drawing like a person" step for native
Office files, where the exact shape geometry is available and no model is
needed:

* preset geometry (flowChartDecision, can, hexagon, ...) -> exact Shape
* glued connectors -> edges; unglued ones -> snap each end to the nearest box
* block arrows (rightArrow, downArrow ...) between boxes -> edges
* chevron / homePlate rows with no connectors -> a sequence
* borderless text next to a connector -> that edge's label
* a box that encloses other boxes -> container / swimlane (subgraph)
* overall direction from the average edge vector
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

from .ir import BBox, Edge, Graph, Group, LineStyle, Node, Shape

PRESET_TO_SHAPE: dict[str, Shape] = {
    "rect": Shape.PROCESS, "flowChartProcess": Shape.PROCESS, "flowChartInternalStorage": Shape.PROCESS,
    "roundRect": Shape.ROUNDED, "flowChartAlternateProcess": Shape.ROUNDED, "snipRoundRect": Shape.ROUNDED,
    "round2SameRect": Shape.ROUNDED, "round1Rect": Shape.ROUNDED,
    "flowChartTerminator": Shape.TERMINATOR,
    "diamond": Shape.DECISION, "flowChartDecision": Shape.DECISION,
    "parallelogram": Shape.IO, "flowChartInputOutput": Shape.IO,
    "flowChartPredefinedProcess": Shape.SUBROUTINE,
    "can": Shape.DATABASE, "flowChartMagneticDisk": Shape.DATABASE, "flowChartMagneticDrum": Shape.DATABASE,
    "flowChartDirectAccessStorage": Shape.DATABASE, "flowChartMagneticTape": Shape.DATABASE,
    "flowChartConnector": Shape.CIRCLE, "flowChartSummingJunction": Shape.CIRCLE, "flowChartOr": Shape.CIRCLE,
    "donut": Shape.DOUBLE_CIRCLE,
    "hexagon": Shape.HEXAGON, "flowChartPreparation": Shape.HEXAGON, "octagon": Shape.HEXAGON,
    "flowChartDocument": Shape.DOCUMENT, "foldedCorner": Shape.DOCUMENT,
    "flowChartMultidocument": Shape.MULTI_DOCUMENT,
    "flowChartManualInput": Shape.MANUAL_INPUT,
    "flowChartManualOperation": Shape.MANUAL_OPERATION,
    "trapezoid": Shape.TRAPEZOID_ALT,
    "flowChartDelay": Shape.DELAY,
    "flowChartOffpageConnector": Shape.OFF_PAGE, "pentagon": Shape.OFF_PAGE,
    "flowChartPunchedTape": Shape.FLAG, "wave": Shape.FLAG, "homePlate": Shape.FLAG, "chevron": Shape.FLAG,
    "flowChartOnlineStorage": Shape.STORED_DATA,
    "cloud": Shape.CLOUD, "cloudCallout": Shape.CLOUD,
    "wedgeRectCallout": Shape.NOTE, "wedgeRoundRectCallout": Shape.NOTE, "wedgeEllipseCallout": Shape.NOTE,
    "borderCallout1": Shape.NOTE, "callout1": Shape.NOTE, "bracePair": Shape.NOTE, "leftBrace": Shape.NOTE,
}

BLOCK_ARROWS = {
    "rightArrow": (1, 0), "leftArrow": (-1, 0), "upArrow": (0, -1), "downArrow": (0, 1),
    "notchedRightArrow": (1, 0), "stripedRightArrow": (1, 0),
    "leftRightArrow": (1, 0), "upDownArrow": (0, 1),
}
LINE_PRESETS = {"line", "straightConnector1", "bentConnector2", "bentConnector3", "bentConnector4",
                "bentConnector5", "curvedConnector2", "curvedConnector3", "curvedConnector4",
                "curvedConnector5"}
SEQUENCE_PRESETS = {"chevron", "homePlate"}


@dataclass
class RawShape:
    id: str
    preset: str                 # DrawingML prstGeom value ('' if custom geometry)
    text: str
    bbox: BBox
    has_border: bool = True     # False for plain text boxes
    has_fill: bool = True
    is_textbox: bool = False


@dataclass
class RawConnector:
    id: str
    start: tuple[float, float]
    end: tuple[float, float]
    start_id: Optional[str] = None      # glued shape ids, when the file records them
    end_id: Optional[str] = None
    head_arrow: bool = False            # arrow at the start point
    tail_arrow: bool = True             # arrow at the end point
    dashed: bool = False
    thick: bool = False
    text: str = ""
    arrow_info_present: bool = False


@dataclass
class Soup:
    shapes: list[RawShape] = field(default_factory=list)
    connectors: list[RawConnector] = field(default_factory=list)

    def looks_like_diagram(self) -> bool:
        boxes = [s for s in self.shapes if self._is_box(s)]
        arrows = [s for s in self.shapes if s.preset in BLOCK_ARROWS]
        seq = [s for s in self.shapes if s.preset in SEQUENCE_PRESETS]
        if len(seq) >= 3:
            return True
        return len(boxes) >= 2 and (len(self.connectors) + len(arrows)) >= 1

    @staticmethod
    def _is_box(s: RawShape) -> bool:
        return (s.preset not in BLOCK_ARROWS and s.preset not in LINE_PRESETS
                and not s.is_textbox and (s.has_border or s.has_fill))


def _seg_dist(px: float, py: float, a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _encloses(outer: BBox, inner: BBox, pad: float = 0) -> bool:
    return (outer.x0 - pad <= inner.x0 and outer.y0 - pad <= inner.y0
            and outer.x1 + pad >= inner.x1 and outer.y1 + pad >= inner.y1)


def _shape_for(s: RawShape) -> Shape:
    shp = PRESET_TO_SHAPE.get(s.preset, Shape.PROCESS if s.preset else Shape.PROCESS)
    if s.preset == "ellipse":
        ratio = s.bbox.w / max(s.bbox.h, 1e-6)
        shp = Shape.CIRCLE if 0.75 <= ratio <= 1.33 else Shape.TERMINATOR
    if not s.has_border and not s.has_fill:
        shp = Shape.TEXT
    return shp


def build_graph(soup: Soup) -> Graph:
    g = Graph()
    boxes = [s for s in soup.shapes if Soup._is_box(s)]
    free_text = [s for s in soup.shapes if s.is_textbox or (not s.has_border and not s.has_fill)]
    block_arrows = [s for s in soup.shapes if s.preset in BLOCK_ARROWS]
    connectors = list(soup.connectors)
    # line-preset shapes drawn as plain shapes become connectors
    for s in soup.shapes:
        if s.preset in LINE_PRESETS:
            connectors.append(RawConnector(s.id, (s.bbox.x0, s.bbox.y0), (s.bbox.x1, s.bbox.y1)))

    # 1. containers: a box that fully encloses >= 2 other boxes
    containers: list[RawShape] = []
    for s in boxes:
        inside = [o for o in boxes if o is not s and _encloses(s.bbox, o.bbox, pad=1)]
        if len(inside) >= 2:
            containers.append(s)
    nodes_raw = [s for s in boxes if s not in containers]
    containers.sort(key=lambda c: c.bbox.w * c.bbox.h, reverse=True)

    def owner(b: BBox, exclude: Optional[RawShape] = None) -> Optional[RawShape]:
        best = None
        for c in containers:
            if c is not exclude and _encloses(c.bbox, b, pad=1):
                if best is None or c.bbox.w * c.bbox.h < best.bbox.w * best.bbox.h:
                    best = c
        return best

    for c in containers:
        par = owner(c.bbox, exclude=c)
        g.groups.append(Group(id=f"grp_{c.id}", label=c.text.strip(), parent=f"grp_{par.id}" if par else None))

    # 2. nodes in reading order
    med_h = sorted(s.bbox.h for s in nodes_raw)[len(nodes_raw) // 2] if nodes_raw else 1.0
    row_tol = med_h * 0.5
    nodes_raw.sort(key=lambda s: (round(s.bbox.cy / max(row_tol, 1e-6)), s.bbox.cx))
    raw_to_node: dict[str, str] = {}
    for i, s in enumerate(nodes_raw, 1):
        nid = f"n{i}"
        raw_to_node[s.id] = nid
        own = owner(s.bbox)
        g.nodes.append(Node(id=nid, label=s.text.strip(), shape=_shape_for(s), bbox=s.bbox,
                            group=f"grp_{own.id}" if own else None))

    def nearest_node(x: float, y: float, limit: float) -> Optional[str]:
        best, bd = None, limit
        for s in nodes_raw:
            d = s.bbox.distance_to(x, y)
            if d < bd:
                best, bd = s, d
        return raw_to_node[best.id] if best else None

    snap = max(med_h * 0.75, 1e-6)

    # 3. connectors -> edges
    edge_geom: list[tuple[Edge, tuple, tuple]] = []
    for c in connectors:
        src = raw_to_node.get(c.start_id or "") or nearest_node(*c.start, limit=snap)
        tgt = raw_to_node.get(c.end_id or "") or nearest_node(*c.end, limit=snap)
        if not src or not tgt or src == tgt and not (c.start_id and c.end_id):
            if src and tgt is None or tgt and src is None:
                g.notes.append(f"connector {c.id} has a loose end (not attached to any shape)")
            continue
        head, tail = c.head_arrow, c.tail_arrow
        if not c.arrow_info_present:
            head, tail = False, True    # flowchart convention: points from start to end
        e = Edge(source=src, target=tgt, label=c.text.strip(),
                 style=LineStyle.DOTTED if c.dashed else (LineStyle.THICK if c.thick else LineStyle.SOLID),
                 arrow_start=head, arrow_end=tail)
        g.edges.append(e)
        edge_geom.append((e, c.start, c.end))

    # 4. block arrows between boxes
    for a in block_arrows:
        dx, dy = BLOCK_ARROWS[a.preset]
        bb = a.bbox
        cands_back, cands_fwd = [], []
        for s in nodes_raw:
            if dx:   # horizontal arrow: boxes overlapping vertically
                if s.bbox.y1 < bb.y0 - med_h * 0.3 or s.bbox.y0 > bb.y1 + med_h * 0.3:
                    continue
                gap_back = (bb.x0 - s.bbox.x1) if dx > 0 else (s.bbox.x0 - bb.x1)
                gap_fwd = (s.bbox.x0 - bb.x1) if dx > 0 else (bb.x0 - s.bbox.x1)
            else:
                if s.bbox.x1 < bb.x0 - med_h * 0.3 or s.bbox.x0 > bb.x1 + med_h * 0.3:
                    continue
                gap_back = (bb.y0 - s.bbox.y1) if dy > 0 else (s.bbox.y0 - bb.y1)
                gap_fwd = (s.bbox.y0 - bb.y1) if dy > 0 else (bb.y0 - s.bbox.y1)
            if gap_back >= -med_h * 0.3:
                cands_back.append((gap_back, s))
            if gap_fwd >= -med_h * 0.3:
                cands_fwd.append((gap_fwd, s))
        if cands_back and cands_fwd:
            src = min(cands_back, key=lambda t: t[0])[1]
            tgt = min(cands_fwd, key=lambda t: t[0])[1]
            if src is not tgt:
                both = a.preset in ("leftRightArrow", "upDownArrow")
                g.edges.append(Edge(raw_to_node[src.id], raw_to_node[tgt.id], label=a.text.strip(),
                                    arrow_start=both, arrow_end=True))

    # 5. chevron / homePlate process rows with nothing connecting them
    seq = [s for s in nodes_raw if s.preset in SEQUENCE_PRESETS]
    if len(seq) >= 2 and not g.edges:
        seq.sort(key=lambda s: (round(s.bbox.cy / max(row_tol, 1e-6)), s.bbox.cx))
        for a, b in zip(seq, seq[1:]):
            g.edges.append(Edge(raw_to_node[a.id], raw_to_node[b.id]))
        g.kind = "block"

    # 6. free text: edge label, container title, or note.
    # Assign globally, closest pairs first, so a label near two crossing lines
    # goes to the one it really sits on; "Yes"/"No" prefer decision branches
    # and the part of the line near the decision.
    label_dist = med_h * 0.9
    texts = []
    for t in free_text:
        txt = t.text.strip()
        if txt and not any(s.bbox.contains(t.bbox.cx, t.bbox.cy) for s in nodes_raw):
            texts.append(t)
    branchy = re.compile(r"^(yes|no|y|n|true|false|ok|fail|pass|valid|invalid|[<>=]=?.*)$", re.I)
    pairs = []
    for ti, t in enumerate(texts):
        cx, cy = t.bbox.cx, t.bbox.cy
        for ei, (e, p0, p1) in enumerate(edge_geom):
            d = _seg_dist(cx, cy, p0, p1)
            if d >= label_dist:
                continue
            src = g.node(e.source)
            if branchy.match(t.text.strip()) and src is not None and src.shape == Shape.DECISION:
                # distance along the line from its start: branch labels sit near the decision
                along = math.hypot(cx - p0[0], cy - p0[1]) / (math.hypot(p1[0] - p0[0], p1[1] - p0[1]) + 1e-9)
                d *= 0.6 + 0.4 * min(1.0, along)
            pairs.append((d, ti, ei))
    pairs.sort()
    used_t, used_e = set(), set()
    for d, ti, ei in pairs:
        if ti in used_t or ei in used_e or edge_geom[ei][0].label:
            continue
        edge_geom[ei][0].label = texts[ti].text.strip()
        used_t.add(ti)
        used_e.add(ei)
    for ti, t in enumerate(texts):
        if ti in used_t:
            continue
        txt = t.text.strip()
        cx, cy = t.bbox.cx, t.bbox.cy
        # labels like "Yes" next to a decision often sit off the line, near the diamond
        near = nearest_node(cx, cy, limit=label_dist)
        outs = [e for e in g.edges if e.source == near and not e.label]
        n = g.node(near) if near else None
        if n is not None and n.shape == Shape.DECISION and outs:
            nb = n.bbox

            def score(e: Edge) -> float:
                tn = g.node(e.target)
                if not tn or not tn.bbox or not nb:
                    return 1e9
                vx, vy = tn.bbox.cx - nb.cx, tn.bbox.cy - nb.cy
                lx, ly = cx - nb.cx, cy - nb.cy
                return -((vx * lx + vy * ly) / (math.hypot(vx, vy) * math.hypot(lx, ly) + 1e-9))
            min(outs, key=score).label = txt
            continue
        g.notes.append(txt)

    # 7. direction
    if g.edges:
        # count edges by their dominant axis: the main flow wins, side branches don't
        horiz = vert = 0
        for e in g.edges:
            a, b = g.node(e.source), g.node(e.target)
            if a and b and a.bbox and b.bbox:
                if abs(b.bbox.cx - a.bbox.cx) > abs(b.bbox.cy - a.bbox.cy):
                    horiz += 1
                else:
                    vert += 1
        g.direction = "LR" if horiz > vert else "TD"
    if g.groups and len(g.groups) >= 2 and all(gr.parent is None for gr in g.groups):
        g.kind = "swimlane"
    return g
