"""The agents. Each one does one job a human document converter would do.

  PerceiverAgent  skims a page (or a busy picture) and marks out its regions
  ClassifierAgent decides what an unknown picture is
  ReaderAgent     reads (OCRs) a text region exactly
  DiagramAgent    lists the boxes, then traces the arrows, then self-checks
  TableAgent      transcribes a table; spots tables that are really flowcharts
  CriticAgent     compares a result with the original and lists differences
  ImageAgent      writes alt text for pictures that hold nothing to transcribe
  Supervisor      routes every block to the right agents, runs the
                  draft -> review -> fix loop, keeps the best version, and
                  flags anything still doubtful for a human
"""
from __future__ import annotations

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Optional

from . import cvision, mermaid, preprocess, prompts, tables
from .models import ModelSetupError
from .ir import BBox, Block, BlockKind, Document, Graph, Node, Page, Shape, Table
from .parsers import PageParser, build_parser
from .parsers.merge import digital_blocks, scanned_blocks
from .tools import Context, model_box_to_image, native_spans_in, native_text_in

log = logging.getLogger(__name__)


class Agent:
    name = "agent"

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.vlm = ctx.vlm

    def trace(self, event: str, **data) -> None:
        self.ctx.trace(self.name, event, **data)

    def ask(self, prompt: str, images: list[str], validate=None, max_tokens: Optional[int] = None):
        self.trace("ask", task=prompt.split("\n", 1)[0], images=images)
        if "[x0, y0, x1, y1]" in prompt:
            prompt = prompts.in_coord_order(prompt, self.ctx.coord_mode)
        out = self.vlm.ask_json(prompt, images, system=prompts.SYSTEM, validate=validate,
                                retries=self.ctx.cfg.get("json_retries", 2), max_tokens=max_tokens)
        self.trace("answer", data=out)
        return out

    def coord(self, image_path: str) -> str:
        w, h = self.ctx.use(self.name, "sent_size", image_path=image_path)
        return prompts.coord_rule(self.ctx.coord_mode, w, h)

    def to_px(self, box, image_path: str) -> Optional[BBox]:
        from PIL import Image
        sent = self.ctx.use(self.name, "sent_size", image_path=image_path)
        with Image.open(image_path) as im:
            size = im.size
        return model_box_to_image(box, self.ctx.coord_mode, sent, size)


# ----------------------------------------------------------------- perceiver
class PerceiverAgent(Agent):
    name = "perceiver"

    def run(self, image_path: str, page: Optional[Page], offset: BBox) -> list[Block]:
        hint = prompts.native_text_hint(native_text_in(page, offset)[:40])

        def check(d):
            if not isinstance(d, dict) or not isinstance(d.get("regions"), list):
                return 'expected {"regions": [...]}'
            return None
        data = self.ask(prompts.layout(self.coord(image_path), hint), [image_path], validate=check)
        out: list[Block] = []
        for r in sorted(data.get("regions", []), key=lambda r: r.get("reading_order", 0) or 0):
            box = self.to_px(r.get("bbox"), image_path)
            if not box:
                continue
            # back into page coordinates
            pbox = BBox(box.x0 + offset.x0, box.y0 + offset.y0, box.x1 + offset.x0, box.y1 + offset.y0)
            kind = str(r.get("type", "paragraph")).lower()
            cp = self.ctx.use(self.name, "crop_region", image_path=image_path, bbox=box, stem=f"region_{kind}")
            out.append(Block(BlockKind.REGION, bbox=pbox, image_path=cp, page=page.number if page else 0,
                             source="vlm", level=int(r.get("level", 0) or 0), meta={"type": kind}))
        self.trace("regions", n=len(out), types=[b.meta["type"] for b in out])
        return out


class ClassifierAgent(Agent):
    name = "classifier"
    KINDS = {"flowchart", "block_diagram", "table", "table_flowchart", "chart", "text", "mixed", "photo"}

    def run(self, image_path: str) -> str:
        d = self.ask(prompts.CLASSIFY, [image_path],
                     validate=lambda d: None if isinstance(d, dict) and d.get("kind") in self.KINDS
                     else f"kind must be one of {sorted(self.KINDS)}")
        return d["kind"]


class ReaderAgent(Agent):
    name = "reader"

    def run(self, image_path: str, native: list[str]) -> str:
        d = self.ask(prompts.ocr(prompts.native_text_hint(native)), [image_path],
                     validate=lambda d: None if isinstance(d, dict) and "markdown" in d else 'expected {"markdown": ...}')
        return str(d.get("markdown", "")).strip()


class ImageAgent(Agent):
    name = "image"

    def run(self, image_path: str, context: str = "") -> tuple[str, str]:
        d = self.ask(prompts.describe_image(context), [image_path])
        alt, txt = str(d.get("alt", "")).strip(), str(d.get("text", "")).strip()
        self.last_decorative = bool(d.get("decorative", False))
        return alt, txt


def _tokens(text: str) -> list[str]:
    """Words and numbers, normalised: what a grounding check compares."""
    return re.findall(r"[^\W_]+(?:[.,][0-9]+)*%?|[€$£¥]", (text or "").lower().replace("\u2019", "'"))


class ChartAgent(Agent):
    """Reads a chart as data: categories x series, with printed values pinned
    to their labels by the document's own text positions, and a one-line
    reading of what the chart says. Never estimates unprinted values."""
    name = "chart"

    def run(self, image_path: str, spans: list[dict], context: str = "") -> dict:
        def ok(d):
            if not isinstance(d, dict) or not isinstance(d.get("categories"), list) \
                    or not isinstance(d.get("series"), list):
                return 'expected {"categories": [...], "series": [{"name": ..., "values": [...]}], ...}'
            n = len(d["categories"])
            for sr in d["series"]:
                vals = sr.get("values") if isinstance(sr, dict) else None
                if not isinstance(vals, list) or len(vals) != n:
                    return (f"series {sr.get('name') if isinstance(sr, dict) else sr!r} has "
                            f"{len(vals) if isinstance(vals, list) else 'no'} values but there are {n} categories; "
                            "give exactly one value per category (\"\" where there is none)")
            return None
        d = self.ask(prompts.chart(context, prompts.positioned_text(spans)), [image_path], validate=ok)
        d["ungrounded"] = []
        if spans and d.get("values_shown", True):
            have = set(t for s in spans for t in _tokens(s["text"]))
            for sr in d["series"]:
                for v in sr["values"]:
                    for t in _tokens(str(v)):
                        if any(ch.isdigit() for ch in t) and t not in have:
                            d["ungrounded"].append(str(v))
        return d

    @staticmethod
    def to_table(d: dict) -> Optional[Table]:
        cats = [str(c) for c in d.get("categories", [])]
        series = [s for s in d.get("series", []) if isinstance(s, dict)]
        if not cats or not series or not d.get("values_shown", True):
            return None
        if not any(str(v).strip() for s in series for v in s.get("values", [])):
            return None
        head_label = d.get("unit") or ""
        names = [str(s.get("name") or (d.get("unit") or "Value")) for s in series]
        rows = [[head_label] + names]
        for i, c in enumerate(cats):
            rows.append([c] + [str(s["values"][i]) if i < len(s["values"]) else "" for s in series])
        return Table(rows=rows, header_rows=1, caption=str(d.get("title") or ""))


# ------------------------------------------------------------------- diagram
def _valid_graph(d) -> Optional[str]:
    if not isinstance(d, dict) or not isinstance(d.get("nodes"), list) or not d["nodes"]:
        return 'expected {"nodes": [...]} with at least one node'
    return None


class DiagramAgent(Agent):
    """Reads a diagram the way a careful person does:
    1. list the boxes (whole view, plus overlapping close-up tiles when the
       picture is too big to read at once), merging duplicates;
    2. measure each outline with geometry and let it overrule the model on
       shapes geometry is known to get right; note boxes the model missed;
    3. draw an id tag on every box and trace the arrows between tagged boxes,
       optionally twice in two different ways, keeping disagreements as
       questions for the critic."""
    name = "diagram"

    def _nodes(self, image_path: str, native: list[str], tile: bool = False) -> tuple[dict, list[Node]]:
        hint = prompts.native_text_hint(native)
        d = self.ask(prompts.diagram_nodes(self.coord(image_path), hint, tile=tile), [image_path],
                     validate=_valid_graph)
        g = Graph.from_dict({**d, "edges": []})
        for n in g.nodes:
            n.bbox = self.to_px(n.bbox.as_list(), image_path) if n.bbox else None
        return d, g.nodes

    def run(self, image_path: str, native: list[str]) -> Graph:
        cfg = self.ctx.cfg
        meta, nodes = self._nodes(image_path, native)
        from PIL import Image
        with Image.open(image_path) as im:
            W, H = im.size
        sw, sh = self.ctx.use(self.name, "sent_size", image_path=image_path)
        if cfg.get("tile_diagrams", True) and sw / W < float(cfg.get("tile_below_scale", 0.6)):
            side = int((sw * sh) ** 0.5)
            boxes = self.ctx.use(self.name, "tiles", w=W, h=H, tile=side)
            self.trace("tiling", tiles=len(boxes), scale=round(sw / W, 2))
            for tb in boxes:
                tp = self.ctx.use(self.name, "crop_region", image_path=image_path, bbox=tb, stem="tile", pad=0)
                _, tn = self._nodes(tp, native, tile=True)
                for n in tn:
                    if n.bbox:
                        trunc = (n.bbox.x0 < 4 and tb.x0 > 0) or (n.bbox.y0 < 4 and tb.y0 > 0) or \
                                (n.bbox.x1 > tb.w - 4 and tb.x1 < W) or (n.bbox.y1 > tb.h - 4 and tb.y1 < H)
                        n.bbox = BBox(n.bbox.x0 + tb.x0, n.bbox.y0 + tb.y0, n.bbox.x1 + tb.x0, n.bbox.y1 + tb.y0)
                        n.group = None if n.group not in {gr.get("id") for gr in meta.get("groups", []) or []} else n.group
                        nodes = _merge_node(nodes, n, truncated=trunc)
        nodes = [n for n in nodes if n.label.strip() or n.bbox]
        # reading order + stable ids
        nodes.sort(key=lambda n: ((n.bbox.cy // max(H / 25, 1)) if n.bbox else 0, n.bbox.cx if n.bbox else 0))
        for i, n in enumerate(nodes, 1):
            n.id = f"n{i}"
        g = Graph.from_dict({k: v for k, v in meta.items() if k in ("direction", "title", "groups")})
        g.nodes = nodes
        _snap_labels(g, native)

        # geometry second opinion
        if cfg.get("cv_shapes", True):
            found = self.ctx.use(self.name, "detect_shapes", image_path=image_path)
            for n in g.nodes:
                if not n.bbox:
                    continue
                shape, match, why = cvision.vote_shape(n.bbox, n.shape, found, cfg.get("cv_min_conf", 0.8))
                if shape != n.shape:
                    self.trace("shape_vote", node=n.id, label=n.label, model=n.shape.value, geometry=shape.value)
                    n.shape = shape
            for c in found:
                if c.confidence >= 0.8 and not any(n.bbox and cvision.iou(n.bbox, c.bbox) > 0.3 for n in g.nodes) \
                        and not any(n.bbox and _contains(c.bbox, n.bbox) for n in g.nodes):
                    g.hints.append(f"geometry found a {c.shape.value} outline at {c.bbox.as_list()} (pixels) that "
                                   "is not in the transcription - a missed box?")

        # arrows between tagged boxes
        marked = None
        if cfg.get("mark_boxes", True) and any(n.bbox for n in g.nodes):
            marked = self.ctx.use(self.name, "overlay", image_path=image_path,
                                  marks=[(n.id, n.bbox) for n in g.nodes if n.bbox])
        g.edges = self._edges(g, image_path, marked, "trace")
        if int(cfg.get("edge_votes", 2)) >= 2:
            second = self._edges(g, image_path, marked, "per_node")
            a = {(e.source, e.target) for e in g.edges}
            b = {(e.source, e.target) for e in second}
            for e in second:
                if (e.source, e.target) not in a:
                    g.edges.append(e)
                    g.hints.append(f"only one of two readings saw an arrow {e.source} -> {e.target} "
                                   f"('{_lab(g, e.source)}' -> '{_lab(g, e.target)}'): is it there?")
                else:
                    mine = next(x for x in g.edges if (x.source, x.target) == (e.source, e.target))
                    mine.label = mine.label or e.label
            for e in g.edges:
                if (e.source, e.target) in a - b:
                    g.hints.append(f"only one of two readings saw an arrow {e.source} -> {e.target} "
                                   f"('{_lab(g, e.source)}' -> '{_lab(g, e.target)}'): is it there?")
            self.trace("edge_votes", agreed=len(a & b), only_first=len(a - b), only_second=len(b - a))
        g.hints = g.hints[:25]
        self.last_marked = marked
        return g

    def _edges(self, g: Graph, image_path: str, marked: Optional[str], mode: str) -> list:
        listing = "\n".join(f'- {n.id}: {n.shape.value} "{n.label}"' for n in g.nodes)
        ids = {n.id for n in g.nodes}

        def edges_ok(d):
            if not isinstance(d, dict) or not isinstance(d.get("edges"), list):
                return 'expected {"edges": [...]}'
            bad = [e for e in d["edges"] if isinstance(e, dict)
                   and (e.get("source") not in ids or e.get("target") not in ids)]
            if bad:
                return f"these edges use ids that are not in the node list: {bad[:5]}; valid ids: {sorted(ids)}"
            return None
        imgs = [marked, image_path] if marked else [image_path]
        d = self.ask(prompts.diagram_edges(listing, marked=bool(marked), mode=mode), imgs, validate=edges_ok)
        edges = Graph.from_dict({"nodes": [], "edges": d.get("edges", [])}).edges
        seen, out = set(), []
        for e in edges:
            if (e.source, e.target) not in seen and e.source in ids and e.target in ids:
                seen.add((e.source, e.target))
                out.append(e)
        return out

    def refine(self, image_path: str, g: Graph, issues: list[dict], zooms: list[str]) -> Graph:
        issues_text = "\n".join(f"- [{i.get('type', i.get('severity', ''))}] {i.get('detail', i.get('message', ''))}"
                                for i in issues)
        gj = json.dumps(_graph_for_prompt(g), ensure_ascii=False, indent=1)
        d = self.ask(prompts.refine_diagram(gj, issues_text, len(zooms)), [image_path, *zooms],
                     validate=_valid_graph)
        new = Graph.from_dict(d)
        for n in new.nodes:  # keep pixel bboxes for nodes the model kept
            old = g.node(n.id)
            n.bbox = old.bbox if old else None
        new.hints = []
        return new


def _lab(g: Graph, nid: str) -> str:
    n = g.node(nid)
    return (n.label[:30] if n else nid).replace("\n", " ")


def _same_row(a: list, b: list) -> bool:
    norm = lambda r: [" ".join(str(x or "").lower().split()) for x in r]  # noqa: E731
    return norm(a) == norm(b)


def _contains(outer: BBox, inner: BBox) -> bool:
    return outer.x0 <= inner.x0 + 2 and outer.y0 <= inner.y0 + 2 and outer.x1 >= inner.x1 - 2 and outer.y1 >= inner.y1 - 2


def _merge_node(nodes: list[Node], new: Node, truncated: bool) -> list[Node]:
    """Add a node seen in a tile unless it is one already known (same place,
    or same text overlapping); a complete view beats a cut-off one."""
    import difflib
    for i, n in enumerate(nodes):
        if not n.bbox or not new.bbox:
            continue
        ov = cvision.iou(n.bbox, new.bbox)
        same_text = difflib.SequenceMatcher(None, n.label.lower(), new.label.lower()).ratio() > 0.6
        inside = n.bbox.contains(new.bbox.cx, new.bbox.cy) or new.bbox.contains(n.bbox.cx, n.bbox.cy)
        if ov > 0.35 or (inside and same_text):
            if not truncated and (new.bbox.w * new.bbox.h) >= 0.8 * (n.bbox.w * n.bbox.h):
                # the tile saw it whole and closer: trust its text and shape
                nodes[i] = Node(n.id, new.label if len(new.label) >= len(n.label) * 0.8 else n.label,
                                new.shape if new.shape != Shape.UNKNOWN else n.shape, n.bbox, n.group)
            return nodes
    if not truncated:
        nodes.append(new)
    return nodes


def _graph_for_prompt(g: Graph) -> dict:
    d = g.to_dict()
    for n in d["nodes"]:
        n.pop("bbox", None)
        n["shape"] = n["shape"].value if hasattr(n["shape"], "value") else n["shape"]
    for e in d["edges"]:
        e["style"] = e["style"].value if hasattr(e["style"], "value") else e["style"]
    d.pop("notes", None)
    return d


def _snap_labels(g: Graph, native: list[str]) -> None:
    """If the page has a real text layer, replace near-miss OCR labels with the
    exact native string (like a person double-checking spelling)."""
    if not native:
        return
    import difflib
    pool = [s.strip() for s in native if s.strip()]
    for n in g.nodes:
        flat = " ".join(n.label.split())
        if not flat or flat in pool:
            continue
        m = difflib.get_close_matches(flat, pool, n=1, cutoff=0.85)
        if m:
            n.label = m[0]


# --------------------------------------------------------------------- table
class TableAgent(Agent):
    name = "table"

    def run(self, image_path: str, native: list[str]) -> tuple[Table, bool]:
        """Transcribe a table. A ruled grid found by geometry fixes the row and
        column count the answer must have (checked, with retries) and supplies
        merged cells; very tall tables are read in bands, each with the header
        on top, like a person moving a ruler down the page."""
        cfg = self.ctx.cfg
        grid = self.ctx.use(self.name, "detect_grid", image_path=image_path) if cfg.get("cv_tables", True) else None
        per_call = int(cfg.get("table_rows_per_call", 30))
        if grid is not None:
            self.trace("grid", rows=grid.rows, cols=grid.cols, merges=len(grid.spans))
        bands = self._bands(image_path, grid, per_call)
        if len(bands) > 1:
            self.trace("bands", n=len(bands))
            rows_all: list[list] = []
            is_flow = False
            header = None
            for i, (bp, n_rows) in enumerate(bands):
                t, f = self._read(bp, native, grid.cols if grid else None, n_rows,
                                  extra="The top row(s) are the table header, repeated for context." if i else "")
                is_flow = is_flow or f
                body = t.rows
                if i == 0:
                    header = t.rows[: max(1, t.header_rows)]
                elif header and body[: len(header)] == header or (header and body and _same_row(body[0], header[0])):
                    body = body[len(header):]
                rows_all.extend(body)
            ncols = max(len(r) for r in rows_all)
            rows_all = [r + [""] * (ncols - len(r)) for r in rows_all]
            return Table(rows=rows_all, header_rows=len(header or [1])), is_flow
        t, f = self._read(image_path, native, grid.cols if grid else None, grid.rows if grid else None)
        if grid is not None and not t.spans and grid.spans and len(t.rows) == grid.rows:
            for (r, c), (rs, cs) in grid.spans.items():
                if c < len(t.rows[r]):
                    t.spans[(r, c)] = (rs, cs)
                    for rr in range(r, min(r + rs, len(t.rows))):
                        for cc in range(c, min(c + cs, len(t.rows[rr]))):
                            if (rr, cc) != (r, c):
                                t.rows[rr][cc] = None
        return t, f

    def _bands(self, image_path: str, grid, per_call: int) -> list[tuple[str, Optional[int]]]:
        from PIL import Image
        with Image.open(image_path) as im:
            W, H = im.size
            cuts: list[int] = []
            if grid is not None and grid.rows > per_call:
                lines = grid.row_lines
                head_y = lines[1]
                cuts = [lines[i] for i in range(1, len(lines) - 1, per_call)][1:]
                rows_per = [per_call] * len(cuts)
            elif grid is None and H > 2.2 * W and H > 1800:
                gaps = self.ctx.use(self.name, "row_gaps", image_path=image_path)
                if not gaps:
                    return [(image_path, None)]
                head_y = gaps[0]
                step = 1400
                cuts, last = [], 0
                for g in gaps:
                    if g - last >= step:
                        cuts.append(g)
                        last = g
            else:
                return [(image_path, None)]
            if not cuts:
                return [(image_path, None)]
            bounds = [0] + cuts + [H]
            header = im.crop((0, 0, W, head_y))
            out = []
            for i in range(len(bounds) - 1):
                y0, y1 = bounds[i], bounds[i + 1]
                part = im.crop((0, y0, W, y1))
                if i > 0:
                    canvas = Image.new("RGB", (W, header.height + part.height + 6), "white")
                    canvas.paste(header, (0, 0))
                    canvas.paste(part, (0, header.height + 6))
                    part = canvas
                p = self.ctx.new_asset("table_band")
                part.save(p)
                n = None
                if grid is not None:
                    n = sum(1 for y in grid.row_lines[:-1] if y0 <= y < y1) + (1 if i > 0 else 0)
                out.append((p, n))
            return out

    def _read(self, image_path: str, native: list[str], cols: Optional[int], rows: Optional[int],
              extra: str = "") -> tuple[Table, bool]:
        def ok(d):
            if not isinstance(d, dict) or not isinstance(d.get("rows"), list) or not d["rows"]:
                return 'expected {"rows": [[...]]}'
            rr = [r for r in d["rows"] if isinstance(r, list)]
            if cols and any(len(r) != cols for r in rr):
                bad = sorted({len(r) for r in rr})
                return (f"the table has {cols} columns (ruling lines), but rows have {bad} cells. Every row must "
                        f"have exactly {cols} entries; use null for positions covered by a merged cell")
            if rows and len(rr) != rows:
                return f"the table has {rows} rows (ruling lines) but you returned {len(rr)}"
            return None
        hint = prompts.native_text_hint(native)
        if cols:
            hint += f"\nGeometry: the table grid has {cols} columns" + (f" and {rows} rows." if rows else ".")
        if extra:
            hint += "\n" + extra
        try:
            d = self.ask(prompts.table(hint), [image_path], validate=ok)
        except ValueError as e:
            # geometry and model disagree even after retries: take the model's answer, flag it
            self.trace("grid_mismatch", error=str(e))
            d = self.ask(prompts.table(prompts.native_text_hint(native)), [image_path],
                         validate=lambda d: None if isinstance(d, dict) and d.get("rows") else 'expected {"rows": ...}')
            d["_mismatch"] = str(e)
        rows_ = [[None if c is None else str(c) for c in r] for r in d["rows"] if isinstance(r, list)]
        ncols = max(len(r) for r in rows_)
        rows_ = [r + [""] * (ncols - len(r)) for r in rows_]
        spans = {}
        for m in d.get("merges", []) or []:
            try:
                r, c = int(m["row"]), int(m["col"])
                rs, cs = int(m.get("rowspan", 1)), int(m.get("colspan", 1))
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= r < len(rows_) and 0 <= c < ncols and (rs > 1 or cs > 1):
                spans[(r, c)] = (rs, cs)
                for rr in range(r, min(r + rs, len(rows_))):
                    for cc in range(c, min(c + cs, ncols)):
                        if (rr, cc) != (r, c):
                            rows_[rr][cc] = None
        t = Table(rows=rows_, header_rows=int(d.get("header_rows", 1) or 0), spans=spans,
                  caption=str(d.get("caption", "") or ""))
        return t, bool(d.get("is_flow", False))

    def to_flow(self, t: Table, image_path: Optional[str]) -> Optional[Graph]:
        g = self.ctx.use(self.name, "table_to_graph", table=t)
        if g is not None:
            self.trace("rule_based_flow", nodes=len(g.nodes), edges=len(g.edges))
            return g
        d = self.ask(prompts.table_to_flow(tables.to_markdown(t)), [image_path] if image_path else [],
                     validate=_valid_graph)
        return Graph.from_dict(d)


# -------------------------------------------------------------------- critic
class CriticAgent(Agent):
    name = "critic"

    def review_diagram(self, image_path: str, g: Graph) -> dict:
        lint = self.ctx.use(self.name, "lint_graph", graph=g)
        lint_text = "\n".join(f"- {i['severity']}: {i['message']}" for i in lint)
        render = self.ctx.use(self.name, "render_graph", graph=g) if self.ctx.cfg.get("render_for_critic", True) else None
        marked = None
        if self.ctx.cfg.get("mark_boxes", True) and any(n.bbox for n in g.nodes):
            marked = self.ctx.use(self.name, "overlay", image_path=image_path,
                                  marks=[(n.id, n.bbox) for n in g.nodes if n.bbox])
        imgs = [image_path] + ([marked] if marked else []) + ([render] if render else [])
        hints = "\n".join(f"- {h}" for h in g.hints)
        prompt = prompts.critic_diagram(mermaid.describe(g), lint_text, bool(render), hints, bool(marked))
        d = self.ask(prompt.replace("(same coordinates as the nodes)", "").replace(
            'to "zoom".', f'to "zoom". {self.coord(image_path)}'), imgs,
                     validate=lambda d: None if isinstance(d, dict) and d.get("verdict") in ("pass", "fail")
                     else 'expected {"verdict": "pass"|"fail", ...}')
        d.setdefault("issues", [])
        d["lint"] = lint
        try:
            d["score"] = float(d.get("score", 10 if d["verdict"] == "pass" else 5))
        except (TypeError, ValueError):
            d["score"] = 5.0
        return d

    def review_table(self, image_path: str, t: Table) -> dict:
        d = self.ask(prompts.critic_table(tables.to_markdown(t)), [image_path],
                     validate=lambda d: None if isinstance(d, dict) and d.get("verdict") in ("pass", "fail")
                     else 'expected {"verdict": "pass"|"fail", ...}')
        d.setdefault("issues", [])
        return d


# ---------------------------------------------------------------- supervisor
# ------------------------------------------------------------------- whole page
class PageComposer(Agent):
    """Looks at the whole page, like a reader does after reading every part:
    puts the pieces in the order the eye follows and joins what belongs
    together (label/value tiles, grids, people cards, legends with numbers,
    sentences split across pieces). It may only regroup what was extracted:
    every word and number it writes must come from the pieces it uses."""
    name = "composer"

    @staticmethod
    def _norm_box(b: Optional[BBox], page: Page) -> str:
        if not b or not page.width or not page.height:
            return "?"
        f = lambda v, m: round(v / m * 1000)  # noqa: E731
        return f"{f(b.x0, page.width)},{f(b.y0, page.height)}-{f(b.x1, page.width)},{f(b.y1, page.height)}"

    @staticmethod
    def _kind(b: Block) -> str:
        if b.kind == BlockKind.TABLE:
            return "chart" if b.meta.get("chart") else "table"
        if b.kind == BlockKind.IMAGE and b.meta.get("chart"):
            return "chart"
        return b.kind.value

    @staticmethod
    def source_text(b: Block) -> str:
        """The words a regrouping may use from this piece (document text only)."""
        if b.kind == BlockKind.IMAGE:
            return str(b.meta.get("image_text", "") or "")
        if b.kind == BlockKind.TABLE and b.table:
            return " ".join(str(c or "") for r in b.table.rows for c in r)
        if b.kind == BlockKind.DIAGRAM and b.graph:
            return " ".join(n.label for n in b.graph.nodes)
        return b.text or ""

    def listing(self, page: Page, blocks: list[Block]) -> str:
        out = []
        for i, b in enumerate(blocks, 1):
            k = self._kind(b)
            if b.kind == BlockKind.TABLE and b.table:
                rows = [" | ".join(str(c or "") for c in r) for r in b.table.rows[:3]]
                body = f"{len(b.table.rows)} rows; {b.table.caption} " + " / ".join(rows)
            elif b.kind == BlockKind.DIAGRAM and b.graph:
                body = f"{len(b.graph.nodes)} boxes: " + "; ".join(n.label for n in b.graph.nodes[:12])
            elif b.kind == BlockKind.IMAGE:
                body = f"picture: {b.text or 'no description'}"
                if b.meta.get("image_text"):
                    body += f" | text in it: {b.meta['image_text']}"
            else:
                body = b.text
                if body.startswith("**") and body.endswith("**") and len(body) > 4:
                    body = body[2:-2]          # bold is said in the kind, not with markup
                    k += ", bold"
                elif b.meta.get("bold"):
                    k += ", bold"
            body = " ".join(str(body).split())[:400]
            out.append(f'b{i} [{k}] at {self._norm_box(b.bbox, page)}: "{body}"')
        return "\n".join(out)

    def validate_plan(self, d, blocks: list[Block]) -> Optional[str]:
        if not isinstance(d, dict) or not isinstance(d.get("plan"), list) or not d["plan"]:
            return 'expected {"plan": [...]}'
        n = len(blocks)
        valid = {f"b{i}" for i in range(1, n + 1)}
        seen: list[str] = []
        problems: list[str] = []
        written: list[str] = []
        for st in d["plan"]:
            if not isinstance(st, dict) or st.get("op") not in ("keep", "table", "list", "paragraph", "drop"):
                return f"unknown step {st!r}: op must be keep, table, list, paragraph or drop"
            ids = [str(x) for x in st.get("ids", []) if str(x) in valid]
            bad = [str(x) for x in st.get("ids", []) if str(x) not in valid]
            if bad:
                problems.append(f"unknown ids {bad}")
            seen += ids
            op = st["op"]
            if op in ("table", "list", "paragraph"):
                rigid = [i for i in ids if self._kind(blocks[int(i[1:]) - 1]) in ("table", "chart", "diagram")]
                if rigid:
                    problems.append(f"{rigid} are tables/charts/diagrams: they can only be kept or dropped")
                src = set(t for i in ids for t in _tokens(self.source_text(blocks[int(i[1:]) - 1])))
                txt = self._step_text(st)
                written.append(txt)
                new = [t for t in _tokens(txt) if t not in src]
                if new:
                    problems.append(f"{op} with ids {ids} contains words/numbers that are not in those pieces: "
                                    f"{sorted(set(new))[:12]}. Copy text only from the pieces you list")
                need = [t for i in ids for t in _tokens(self.source_text(blocks[int(i[1:]) - 1]))]
                got = set(_tokens(txt))
                if need:
                    missing = [t for t in need if t not in got]
                    if len(missing) > 0.15 * len(need):
                        problems.append(f"{op} with ids {ids} leaves out text of those pieces: "
                                        f"{sorted(set(missing))[:12]}")
        dup = sorted({i for i in seen if seen.count(i) > 1}, key=lambda x: int(x[1:]))
        missing_ids = sorted(valid - set(seen), key=lambda x: int(x[1:]))
        if dup:
            problems.append(f"ids used more than once: {dup}")
        if missing_ids:
            problems.append(f"ids missing from the plan (every piece must appear once): {missing_ids}")
        everything = set(t for w in written for t in _tokens(w))
        for st in d["plan"]:
            if isinstance(st, dict) and st.get("op") == "keep":
                for i in st.get("ids", []):
                    if str(i) in valid:
                        everything |= set(_tokens(self.source_text(blocks[int(str(i)[1:]) - 1])))
        for st in d["plan"]:
            if not isinstance(st, dict) or st.get("op") != "drop":
                continue
            for i in st.get("ids", []):
                if str(i) not in valid:
                    continue
                b = blocks[int(str(i)[1:]) - 1]
                toks = _tokens(self.source_text(b))
                if b.kind == BlockKind.IMAGE and not b.meta.get("chart"):
                    continue          # photos/decoration; their text must be used elsewhere
                if self._kind(b) in ("table", "chart", "diagram"):
                    problems.append(f"{i} is a {self._kind(b)}: keep it")
                elif len(toks) > 4 and not all(t in everything for t in toks):
                    problems.append(f"{i} is not a duplicate or page furniture: keep it or use its text")
        img_text = [t for st in d["plan"] if isinstance(st, dict) and st.get("op") == "drop"
                    for i in st.get("ids", []) if str(i) in valid
                    for t in _tokens(str(blocks[int(str(i)[1:]) - 1].meta.get("image_text", "")))]
        lost = [t for t in img_text if t not in everything]
        if len(lost) > 3:
            problems.append(f"dropped pictures carry text that appears nowhere else: {sorted(set(lost))[:10]}; "
                            "put it in a table (e.g. name | role) or keep the picture")
        return "; ".join(problems) if problems else None

    @staticmethod
    def _step_text(st: dict) -> str:
        if st["op"] == "table":
            cells = [str(c) for c in st.get("header", []) or []]
            cells += [str(c) for r in st.get("rows", []) or [] if isinstance(r, list) for c in r]
            return " ".join(cells + [str(st.get("caption", "") or "")])
        if st["op"] == "list":
            return " ".join([str(st.get("title", "") or "")] + [str(x) for x in st.get("items", []) or []])
        return str(st.get("text", "") or "")

    def run(self, page: Page, blocks: list[Block]) -> list[Block]:
        d = self.ask(prompts.compose_page(self.listing(page, blocks)), [page.image_path],
                     validate=lambda d: self.validate_plan(d, blocks))
        out: list[Block] = []
        for st in d["plan"]:
            ids = [int(str(i)[1:]) - 1 for i in st.get("ids", []) if re.fullmatch(r"b\d+", str(i))]
            ids = [i for i in ids if 0 <= i < len(blocks)]
            used = [blocks[i] for i in ids]
            box = None
            boxes = [b.bbox for b in used if b.bbox]
            if boxes:
                box = BBox(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                           max(b.x1 for b in boxes), max(b.y1 for b in boxes))
            op = st["op"]
            if op == "keep":
                out += used
            elif op == "drop":
                self.trace("drop", ids=[f"b{i + 1}" for i in ids], reason=st.get("reason", ""))
            elif op == "table":
                header = [str(c) for c in st.get("header", []) or []]
                rows = [[str(c) for c in r] for r in st.get("rows", []) or [] if isinstance(r, list)]
                width = max([len(header)] + [len(r) for r in rows] + [1])
                allr = ([header + [""] * (width - len(header))] if header else []) + \
                       [r + [""] * (width - len(r)) for r in rows]
                if allr:
                    out.append(Block(BlockKind.TABLE, table=Table(rows=allr, header_rows=1 if header else 0,
                                                                  caption=str(st.get("caption", "") or "")),
                                     bbox=box, page=page.number, source="composed"))
            elif op == "list":
                if st.get("title"):
                    out.append(Block(BlockKind.PARAGRAPH, text=f"**{st['title']}**", bbox=box,
                                     page=page.number, source="composed"))
                for it in st.get("items", []) or []:
                    out.append(Block(BlockKind.LIST_ITEM, text=str(it), bbox=box, page=page.number,
                                     source="composed"))
            elif op == "paragraph" and st.get("text"):
                out.append(Block(BlockKind.PARAGRAPH, text=str(st["text"]), bbox=box, page=page.number,
                                 source="composed"))
        self.trace("composed", page=page.number, steps=[st.get("op") for st in d["plan"]])
        return out


def log_fail(ctx: Context, page: Page, e: Exception) -> None:
    log.warning("page %s: parser failed (%s); using the built-in reading", page.number, e)
    ctx.trace("parser", "failed", page=page.number, error=str(e)[:300])
    page.parser_failed = True


class Supervisor:
    """Routes blocks and runs the review loops. Pages run in parallel."""

    def __init__(self, ctx: Context, parser: Optional[PageParser] = None):
        self.ctx = ctx
        self.cfg = ctx.cfg
        pcfg = {"cache_dir": ctx.cfg["model"].get("cache_dir"), **(ctx.cfg.get("parser") or {})}
        self.parser = parser or build_parser(pcfg)
        self.doc: Optional[Document] = None
        self.perceiver = PerceiverAgent(ctx)
        self.classifier = ClassifierAgent(ctx)
        self.reader = ReaderAgent(ctx)
        self.diagram = DiagramAgent(ctx)
        self.table = TableAgent(ctx)
        self.critic = CriticAgent(ctx)
        self.image = ImageAgent(ctx)
        self.chart = ChartAgent(ctx)
        self.composer = PageComposer(ctx)
        self._esc: Optional[dict] = None
        self._esc_lock = threading.Lock()
        self._dedup_lock = threading.Lock()
        self._dedup_wait: dict[str, threading.Event] = {}
        self._dedup_done: dict[str, list[Block]] = {}

    @property
    def has_model(self) -> bool:
        return self.cfg["model"].get("backend") != "none"

    def run(self, doc: Document) -> Document:
        self.doc = doc
        if self.parser and doc.kind != "pdf":
            self.ctx.trace("supervisor", "parser_not_used", reason=f"{doc.kind}: the native reader is exact")
            self.parser = None
        if self.parser:
            self.parser.ready()
        workers = max(1, int(self.cfg.get("workers", 1)))
        if workers == 1:
            for p in doc.pages:
                self._page(p)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(self._page, doc.pages))
        return doc

    # -- per page -------------------------------------------------------
    def _crop(self, page: Page, image_path: str):
        def crop(box: BBox, name: str) -> str:
            return self.ctx.use("parser", "crop_region", image_path=image_path, bbox=box,
                                stem=f"p{page.number:03d}_{name}")
        return crop

    def _parse_digital(self, page: Page) -> None:
        """Let the parser lay the page out; the PDF's own text and drawings
        correct it. If it fails, the built-in reading stands."""
        try:
            items = self.parser.digital_page(self.doc, page)
            if not items:
                raise ValueError("the parser found nothing on this page")
            page.blocks, log = digital_blocks(items, page.blocks, page, self.parser.name,
                                              self._crop(page, page.image_path))
            self.ctx.trace("parser", "merged", page=page.number, items=len(items), **log)
        except ModelSetupError:
            raise
        except Exception as e:  # noqa: BLE001
            log_fail(self.ctx, page, e)

    def _parse_scan(self, page: Page, img: str) -> Optional[list[Block]]:
        try:
            items = self.parser.page_image(img, page)
            if not items:
                raise ValueError("the parser found nothing on this page")
        except ModelSetupError:
            raise
        except Exception as e:  # noqa: BLE001
            log_fail(self.ctx, page, e)
            return None
        figures: list[Block] = []
        if self.has_model and self.cfg.get("parser", {}).get("check_figures", True):
            # parsers tend to read a flowchart as loose words: the Perceiver points diagrams out
            try:
                figures = [r for r in self.perceiver.run(img, page, BBox(0, 0, page.width, page.height))
                           if r.meta["type"] in ("flowchart", "block_diagram", "table_flowchart", "chart")]
            except ModelSetupError:
                raise
            except Exception as e:  # noqa: BLE001
                self.ctx.trace("parser", "figure_check_failed", page=page.number, error=str(e)[:300])
        blocks = scanned_blocks(items, figures, page, self.parser.name, self._crop(page, img))
        self.ctx.trace("parser", "scan", page=page.number, items=len(items), figures=len(figures))
        return blocks

    def _scan_block(self, page: Page, b: Block) -> list[Block]:
        """One block of a parsed scan: text is done, the rest goes to its agent."""
        if b.kind == BlockKind.TABLE:
            if self.has_model:
                b.table = self._review_table(b, b.table)
                return self._native_table(b, force_flow=bool(b.meta.get("force_flow")), vision_checked=True)
            return [b]
        if b.kind == BlockKind.REGION:
            if b.meta.get("type"):
                return self._typed_region(page, b, b.meta["type"])
            return self._block(page, b)
        return [b]

    def _page(self, page: Page) -> None:
        out: list[Block] = []
        if self.parser and not page.is_scanned:
            self._parse_digital(page)
        for b in page.blocks:
            try:
                out.extend(self._block(page, b))
            except ModelSetupError:
                raise
            except Exception as e:  # noqa: BLE001 - one bad region must not sink the document
                log.exception("block failed on page %s", page.number)
                self.ctx.trace("supervisor", "error", page=page.number, error=str(e))
                b.review.append(f"automatic conversion failed: {e}")
                if b.kind == BlockKind.REGION:
                    out.append(replace(b, kind=BlockKind.IMAGE, text=""))
                else:
                    out.append(b)
        if self._should_compose(page, out):
            try:
                out = self.composer.run(page, out)
            except ModelSetupError:
                raise
            except Exception as e:  # noqa: BLE001 - keep the piece-by-piece result
                self.ctx.trace("supervisor", "compose_failed", page=page.number, error=str(e)[:300])
        page.blocks = out

    def _should_compose(self, page: Page, blocks: list[Block]) -> bool:
        mode = self.cfg.get("compose_pages", "auto")
        if mode is False or mode == "off" or self.cfg["model"].get("backend") == "none":
            return False
        if not page.image_path or not blocks:
            return False
        if mode is True or mode == "on":
            return True
        # auto: pages laid out in pieces (slides, dashboards, cards); plain prose is left alone
        short = sum(1 for b in blocks if b.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING) and len(b.text) < 60)
        return len(blocks) >= int(self.cfg.get("compose_min_blocks", 5)) and short >= 3

    def _context(self, page: Page, b: Block) -> str:
        """What a reader knows when they reach this picture: the page title and the text near it."""
        title = next((x.text for x in page.blocks if x.kind == BlockKind.HEADING and x.text), "")
        near = []
        if b.bbox:
            for x in page.blocks:
                if x is b or not x.bbox or x.kind not in (BlockKind.PARAGRAPH, BlockKind.HEADING, BlockKind.LIST_ITEM):
                    continue
                d = abs(x.bbox.cy - b.bbox.cy) + abs(x.bbox.cx - b.bbox.cx)
                near.append((d, x.text))
        near = [t for _, t in sorted(near)[:4] if t != title]
        parts = []
        if title:
            parts.append(f'It is on a page titled "{title}".')
        if near:
            parts.append("Text near it: " + " / ".join(t[:120] for t in near) + ".")
        return " ".join(parts)

    def _block(self, page: Page, b: Block) -> list[Block]:
        if b.kind == BlockKind.DIAGRAM and b.graph is not None:
            return [self._native_diagram(b)]
        if b.kind == BlockKind.TABLE and b.table is not None:
            return self._native_table(b)
        if b.kind != BlockKind.REGION:
            return [b]
        hint = b.meta.get("hint")
        if hint == "scanned_page" and self.parser:
            img = self._clean_scan(page, b.image_path)
            parsed = self._parse_scan(page, img)
            if parsed is not None:
                out: list[Block] = []
                for x in parsed:
                    try:
                        out += self._scan_block(page, x)
                    except ModelSetupError:
                        raise
                    except Exception as e:  # noqa: BLE001 - one bad region must not sink the page
                        log.exception("parsed region failed on page %s", page.number)
                        x.review.append(f"automatic conversion failed: {e}")
                        out.append(replace(x, kind=BlockKind.IMAGE, text="") if x.kind == BlockKind.REGION else x)
                return out
            b = replace(b, image_path=img, meta={**b.meta, "cleaned": True})
        if hint == "scanned_page":
            if self.cfg["model"].get("backend") == "none":
                return [replace(b, kind=BlockKind.IMAGE, text="scanned page",
                                review=["scanned page not read: no model configured (backend: none)"])]
            img = b.image_path if b.meta.get("cleaned") else self._clean_scan(page, b.image_path)
            regions = self.perceiver.run(img, page, BBox(0, 0, page.width, page.height))
            return self._regions(page, regions)
        if not b.image_path:
            return [b]
        # decorative bits (rules, bullets, tiny icons, blank boxes) are not content
        from PIL import Image
        with Image.open(b.image_path) as im:
            w, h = im.size
        if w * h < int(self.cfg.get("min_image_area", 64 * 64)) or max(w, h) / max(1, min(w, h)) > 15 \
                or preprocess.is_blank(b.image_path):
            self.ctx.trace("supervisor", "skip_image", path=b.image_path, size=[w, h])
            return []
        if self.cfg["model"].get("backend") == "none":
            # offline: keep the picture and the document's own text inside it;
            # say plainly that nobody looked at it
            words = " · ".join(native_text_in(page, b.bbox)) if b.bbox else ""
            res = [replace(b, kind=BlockKind.IMAGE, text="", meta={**b.meta, "image_text": words},
                           review=["not interpreted: no model configured (backend: none)"])]
            if b.meta.get("parser_table"):
                res.append(replace(b, kind=BlockKind.TABLE, table=b.meta["parser_table"], image_path=None,
                                   review=[f"chart values read by {b.source}, not checked"], meta={"chart": True}))
            return res
        if self.cfg.get("clean_images", True):
            out = self.ctx.new_asset("clean")
            # A picture from a digital file is already clean: flattening the background or
            # stretching contrast bleaches solid colour (pie slices, sky) and over-exposes
            # photos. Only enlarge small ones; the scan steps are for scans.
            ccfg = {**self.cfg.get("clean", {}), "fix_orientation": False, "deskew": False}
            if b.source != "scan":
                ccfg.update(flatten_background=False, denoise=False, contrast=False,
                            min_long_side_px=self.cfg.get("clean", {}).get("min_long_side_px_digital", 1200))
            info = preprocess.clean_file(b.image_path, out, ccfg)
            if info.steps:
                self.ctx.trace("supervisor", "cleaned_image", steps=info.steps)
                b = replace(b, image_path=out, meta={**b.meta, "original_image": b.image_path})
        return self._dedup(b, lambda: self._understand(page, b))

    def _understand(self, page: Page, b: Block) -> list[Block]:
        kind = self.classifier.run(b.image_path)     # a parser's "chart" may be a flowchart: look
        if kind == "mixed":
            off = b.bbox or BBox(0, 0, 0, 0)
            return self._regions(page, self.perceiver.run(b.image_path, page, off))
        return self._typed_region(page, b, kind)

    def _regions(self, page: Page, regions: list[Block]) -> list[Block]:
        """Regions of one page in parallel, results kept in reading order."""
        n = max(1, int(self.cfg.get("region_workers", 3)))
        if n == 1 or len(regions) < 2:
            res: list[Block] = []
            for r in regions:
                res.extend(self._safe_typed(page, r))
            return res
        with ThreadPoolExecutor(n) as ex:
            parts = list(ex.map(lambda r: self._safe_typed(page, r), regions))
        return [b for part in parts for b in part]

    def _safe_typed(self, page: Page, r: Block) -> list[Block]:
        try:
            return self._typed_region(page, r, r.meta["type"])
        except ModelSetupError:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("region failed on page %s", page.number)
            self.ctx.trace("supervisor", "error", page=page.number, error=str(e))
            return [replace(r, kind=BlockKind.IMAGE, text="", review=[f"automatic conversion failed: {e}"])]

    def _clean_scan(self, page: Page, path: str) -> str:
        cfg = {**self.cfg.get("clean", {})}
        out = self.ctx.new_asset(f"page{page.number:03d}_clean")
        info = preprocess.clean_file(path, out, cfg)
        if self.cfg.get("check_upside_down", True) and self.has_model:
            try:
                d = self.perceiver.ask(prompts.ORIENTATION, [out], max_tokens=64,
                                       validate=lambda d: None if isinstance(d, dict) and d.get("rotation") in
                                       (0, 90, 180, 270) else 'expected {"rotation": 0|90|180|270}')
                rot = int(d["rotation"])
                if rot:
                    preprocess.rotate_file(out, rot)
                    info.steps.append(f"rotated {rot}° (model)")
            except ValueError:
                pass
        self.ctx.trace("supervisor", "cleaned_scan", page=page.number, steps=info.steps)
        from PIL import Image
        with Image.open(out) as im:
            page.width, page.height = im.size
        page.image_path = out
        return out

    def _dedup(self, b: Block, work) -> list[Block]:
        """The same picture (logo, repeated diagram) is understood once."""
        if not self.cfg.get("dedupe_images", True):
            return work()
        key = preprocess.dhash(b.image_path)
        with self._dedup_lock:
            ev = self._dedup_wait.get(key)
            owner = ev is None
            if owner:
                ev = self._dedup_wait[key] = threading.Event()
        if not owner:
            ev.wait()
            cached = self._dedup_done.get(key)
            if cached is not None:
                self.ctx.trace("supervisor", "duplicate_image", path=b.image_path)
                return [replace(x, page=b.page, bbox=b.bbox if len(cached) == 1 else x.bbox) for x in cached]
            return work()
        try:
            res = work()
            self._dedup_done[key] = res
            return res
        finally:
            ev.set()

    def _typed_region(self, page: Page, b: Block, kind: str) -> list[Block]:
        native = native_text_in(page, b.bbox)
        if kind in ("header_footer",):
            return []
        if kind in ("title", "heading"):
            text = self.reader.run(b.image_path, native).lstrip("# ").strip()
            return [replace(b, kind=BlockKind.HEADING, text=text, level=max(1, b.level or (1 if kind == "title" else 2)))]
        if kind in ("paragraph", "list", "caption", "text", "formula"):
            md = self.reader.run(b.image_path, native)
            return [replace(b, kind=BlockKind.PARAGRAPH, text=md, meta={**b.meta, "markdown": True})]
        if kind in ("flowchart", "block_diagram"):
            return [self._vision_diagram(b, native, kind)]
        if kind in ("table", "table_flowchart"):
            t, is_flow = self.table.run(b.image_path, native)
            t = self._review_table(b, t)
            blk = replace(b, kind=BlockKind.TABLE, table=t, source="vlm")
            return self._native_table(blk, force_flow=is_flow or kind == "table_flowchart", vision_checked=True)
        if kind == "chart":
            d = self.chart.run(b.image_path, native_spans_in(page, b.bbox), self._context(page, b))
            title = str(d.get("title") or "")
            summary = str(d.get("summary") or "").strip()
            res = [replace(b, kind=BlockKind.IMAGE, text=f"Chart: {title}" if title else "Chart",
                           meta={**b.meta, "chart": True})]
            if summary:
                res.append(replace(b, kind=BlockKind.PARAGRAPH, text=f"*{summary}*", image_path=None,
                                   source="vlm", meta={"markdown": True, "chart": True}))
            t = ChartAgent.to_table(d)
            review = []
            if not d.get("values_shown", True):
                review.append("the chart prints no values; none were estimated")
            if d.get("ungrounded"):
                review.append("values not found in the document text, check them: "
                              + ", ".join(sorted(set(d["ungrounded"]))[:8]))
            elif not native_spans_in(page, b.bbox):
                review.append("values read from a chart image")
            if t is not None:
                res.append(replace(b, kind=BlockKind.TABLE, table=t, image_path=None, source="vlm",
                                   review=review, meta={"chart": True}))
            elif review:
                res[0].review = review
            for n in d.get("notes", []) or []:
                res.append(replace(b, kind=BlockKind.PARAGRAPH, text=str(n), image_path=None, source="vlm",
                                   meta={"chart": True}))
            return res
        alt, txt = self.image.run(b.image_path, self._context(page, b))
        if getattr(self.image, "last_decorative", False) and not txt:
            self.ctx.trace("supervisor", "decorative_image", path=b.image_path)
            return []
        return [replace(b, kind=BlockKind.IMAGE, text=alt, meta={**b.meta, "image_text": txt})]

    # -- diagrams -------------------------------------------------------
    def _native_diagram(self, b: Block) -> Block:
        issues = mermaid.lint(b.graph)
        self.ctx.trace("supervisor", "native_diagram", source=b.source, nodes=len(b.graph.nodes),
                       edges=len(b.graph.edges), lint=issues)
        b.review += [i["message"] for i in issues if i["severity"] in ("error", "warning")]
        return b

    def _vision_diagram(self, b: Block, native: list[str], kind: str) -> Block:
        out = self._diagram_loop(self.diagram, self.critic, b, native, kind)
        esc = self._escalation()
        if esc and out.confidence < float(self.cfg.get("escalate_below", 0.7)):
            self.ctx.trace("supervisor", "escalate", confidence=out.confidence,
                           model=self.cfg["escalation_model"].get("model"))
            alt = self._diagram_loop(esc["diagram"], esc["critic"], b, native, kind)
            if alt.confidence > out.confidence:
                out = alt
        return out

    def _escalation(self) -> Optional[dict]:
        """A stronger model (e.g. 72B) for diagrams the default one could not
        get right; built once, on first need."""
        if not self.cfg.get("escalation_model"):
            return None
        with self._esc_lock:
            if self._esc is None:
                from .models import LazyVLM
                from .tools import Context, build_tools
                m2 = {**self.cfg["model"], **self.cfg["escalation_model"]}
                c2 = Context(cfg={**self.cfg, "model": m2}, vlm=LazyVLM(m2),
                             workdir=self.ctx.workdir, trace_path=self.ctx.trace_path)
                build_tools(c2)
                self._esc = {"diagram": DiagramAgent(c2), "critic": CriticAgent(c2), "ctx": c2}
        return self._esc

    def _diagram_loop(self, diagram: "DiagramAgent", critic: "CriticAgent", b: Block, native: list[str],
                      kind: str) -> Block:
        img = b.image_path
        g = diagram.run(img, native)
        if kind == "block_diagram":
            g.kind = "block"
        rounds = int(self.cfg.get("max_review_rounds", 2))
        best, best_score, last_review = g, -1.0, None
        for rnd in range(rounds + 1):
            review = critic.review_diagram(img, g)
            errors = [i for i in review["lint"] if i["severity"] == "error"]
            score = review["score"] - 2 * len(errors)
            self.ctx.trace("supervisor", "diagram_review", round=rnd, score=score, verdict=review["verdict"],
                           issues=review["issues"], lint=review["lint"])
            if score > best_score:
                best, best_score, last_review = g, score, review
            elif rnd > 0:
                self.ctx.trace("supervisor", "revert", reason="fix scored lower than previous version")
            if review["verdict"] == "pass" and not errors:
                best, last_review = g, review
                best_score = max(best_score, score)
                break
            if rnd == rounds:
                break
            zooms = []
            for z in (review.get("zoom") or [])[:3]:
                zb = diagram.to_px(z, img)
                if zb:
                    zooms.append(self.ctx.use("supervisor", "zoom", image_path=img, bbox=zb))
            problems = review["issues"] + [i for i in review["lint"] if i["severity"] != "info"]
            g = diagram.refine(img, best, problems, zooms)
        out = replace(b, kind=BlockKind.DIAGRAM, graph=best, source="vlm",
                      confidence=max(0.0, min(1.0, best_score / 10)))
        if last_review and last_review["verdict"] != "pass":
            out.review = [str(i.get("detail", i)) for i in last_review["issues"]] + \
                         [i["message"] for i in last_review["lint"] if i["severity"] == "error"]
        return out

    # -- tables ---------------------------------------------------------
    def _review_table(self, b: Block, t: Table) -> Table:
        if not self.cfg.get("review_tables", True):
            return t
        rv = self.critic.review_table(b.image_path, t)
        if rv["verdict"] == "pass":
            return t
        self.ctx.trace("supervisor", "table_retry", issues=rv["issues"])
        native = []
        hint = "\n".join(f"- {i.get('detail', i)}" for i in rv["issues"])
        t2, _ = self.table.run(b.image_path, native + [f"(reviewer note) {hint}"])
        rv2 = self.critic.review_table(b.image_path, t2)
        if rv2["verdict"] == "pass" or len(rv2["issues"]) < len(rv["issues"]):
            return t2
        b.review += [str(i.get("detail", i)) for i in rv["issues"]]
        return t

    def _native_table(self, b: Block, force_flow: bool = False, vision_checked: bool = False) -> list[Block]:
        t = b.table
        score = self.ctx.use("supervisor", "table_flow_score", table=t)
        if not force_flow and score < float(self.cfg.get("flow_table_threshold", 0.3)):
            return [b]
        g = self.table.to_flow(t, b.image_path)
        if g is None or not g.edges:
            return [b]
        mode = self.cfg.get("table_flow_output", "both")
        diag = replace(b, kind=BlockKind.DIAGRAM, graph=g, table=None,
                       review=[i["message"] for i in mermaid.lint(g) if i["severity"] == "error"],
                       meta={**b.meta, "from_table": True})
        if mode == "flowchart":
            return [diag]
        if mode == "table":
            return [b]
        return [diag, b]
