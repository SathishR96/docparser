"""Intermediate representation shared by loaders, agents and the Markdown writer.

Everything a loader or an agent finds is turned into these objects first; the
Markdown writer only ever sees the IR. That keeps "understanding" (agents) and
"rendering" (mermaid.py / markdown.py) separate, so a better model never needs
a new renderer and a new output format never needs new agents.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional


class Shape(str, Enum):
    """Canonical flowchart shapes. Every source (PPTX preset geometry, DOCX
    DrawingML, VLM output) is normalised to one of these."""
    PROCESS = "process"                  # rectangle
    ROUNDED = "rounded"                  # rounded rectangle
    TERMINATOR = "terminator"            # stadium / pill: start / end
    DECISION = "decision"                # diamond
    IO = "io"                            # parallelogram (data / input-output)
    IO_ALT = "io_alt"                    # parallelogram leaning the other way
    SUBROUTINE = "subroutine"            # predefined process (double-sided rect)
    DATABASE = "database"                # cylinder / magnetic disk
    CIRCLE = "circle"                    # connector / on-page reference
    DOUBLE_CIRCLE = "double_circle"
    HEXAGON = "hexagon"                  # preparation
    DOCUMENT = "document"                # wavy-bottom document
    MULTI_DOCUMENT = "multi_document"
    MANUAL_INPUT = "manual_input"        # sloped top
    MANUAL_OPERATION = "manual_operation"  # trapezoid
    TRAPEZOID_ALT = "trapezoid_alt"
    DELAY = "delay"                      # D shape
    OFF_PAGE = "off_page"                # off-page connector (pentagon)
    FLAG = "flag"                        # asymmetric / punched tape
    STORED_DATA = "stored_data"
    CLOUD = "cloud"
    NOTE = "note"                        # free-floating comment / annotation
    TEXT = "text"                        # label with no border
    UNKNOWN = "unknown"

    @classmethod
    def parse(cls, value: Any) -> "Shape":
        if isinstance(value, Shape):
            return value
        v = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "rect": cls.PROCESS, "rectangle": cls.PROCESS, "box": cls.PROCESS,
            "round_rect": cls.ROUNDED, "rounded_rectangle": cls.ROUNDED,
            "stadium": cls.TERMINATOR, "pill": cls.TERMINATOR, "start": cls.TERMINATOR,
            "end": cls.TERMINATOR, "oval_terminal": cls.TERMINATOR,
            "diamond": cls.DECISION, "rhombus": cls.DECISION,
            "parallelogram": cls.IO, "data": cls.IO, "input_output": cls.IO,
            "predefined_process": cls.SUBROUTINE, "cylinder": cls.DATABASE,
            "disk": cls.DATABASE, "db": cls.DATABASE, "oval": cls.CIRCLE,
            "ellipse": cls.CIRCLE, "connector": cls.CIRCLE, "preparation": cls.HEXAGON,
            "doc": cls.DOCUMENT, "documents": cls.MULTI_DOCUMENT,
            "trapezoid": cls.MANUAL_OPERATION, "annotation": cls.NOTE, "comment": cls.NOTE,
            "label": cls.TEXT,
        }
        if v in aliases:
            return aliases[v]
        try:
            return cls(v)
        except ValueError:
            return cls.UNKNOWN


class LineStyle(str, Enum):
    SOLID = "solid"
    DOTTED = "dotted"
    THICK = "thick"


@dataclass
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    def contains(self, x: float, y: float, pad: float = 0) -> bool:
        return self.x0 - pad <= x <= self.x1 + pad and self.y0 - pad <= y <= self.y1 + pad

    def distance_to(self, x: float, y: float) -> float:
        dx = max(self.x0 - x, 0, x - self.x1)
        dy = max(self.y0 - y, 0, y - self.y1)
        return (dx * dx + dy * dy) ** 0.5

    def scale(self, sx: float, sy: Optional[float] = None) -> "BBox":
        sy = sx if sy is None else sy
        return BBox(self.x0 * sx, self.y0 * sy, self.x1 * sx, self.y1 * sy)

    def as_list(self) -> list[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]


@dataclass
class Node:
    id: str
    label: str
    shape: Shape = Shape.PROCESS
    bbox: Optional[BBox] = None
    group: Optional[str] = None          # id of the swimlane / container it belongs to


@dataclass
class Edge:
    source: str
    target: str
    label: str = ""
    style: LineStyle = LineStyle.SOLID
    arrow_start: bool = False
    arrow_end: bool = True


@dataclass
class Group:
    id: str
    label: str
    parent: Optional[str] = None


@dataclass
class Graph:
    """A flowchart / block diagram, independent of how it was found."""
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    direction: str = "TD"                # TD | LR | BT | RL
    title: str = ""
    kind: str = "flowchart"              # flowchart | block | swimlane | sequence-table
    notes: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)   # for reviewers (not rendered)

    def node(self, node_id: str) -> Optional[Node]:
        return next((n for n in self.nodes if n.id == node_id), None)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Graph":
        """Lenient parse of model output; unknown keys are ignored."""
        g = cls(direction=str(d.get("direction", "TD")).upper() or "TD",
                title=str(d.get("title", "") or ""),
                kind=str(d.get("kind", "flowchart") or "flowchart"),
                notes=[str(x) for x in d.get("notes", []) or []])
        if g.direction == "TB":
            g.direction = "TD"
        if g.direction not in {"TD", "LR", "BT", "RL"}:
            g.direction = "TD"
        for i, n in enumerate(d.get("nodes", []) or []):
            if not isinstance(n, dict):
                continue
            bb = n.get("bbox")
            g.nodes.append(Node(
                id=str(n.get("id") or f"n{i + 1}"),
                label=str(n.get("label", n.get("text", "")) or ""),
                shape=Shape.parse(n.get("shape")),
                bbox=BBox(*map(float, bb)) if isinstance(bb, (list, tuple)) and len(bb) == 4 else None,
                group=n.get("group") or None,
            ))
        for e in d.get("edges", []) or []:
            if not isinstance(e, dict):
                continue
            src, tgt = e.get("source", e.get("from")), e.get("target", e.get("to"))
            if src is None or tgt is None:
                continue
            style = str(e.get("style", "solid")).lower()
            g.edges.append(Edge(
                source=str(src), target=str(tgt), label=str(e.get("label", "") or ""),
                style=LineStyle(style) if style in {s.value for s in LineStyle} else LineStyle.SOLID,
                arrow_start=bool(e.get("arrow_start", False)),
                arrow_end=bool(e.get("arrow_end", True)),
            ))
        for gr in d.get("groups", []) or []:
            if isinstance(gr, dict) and gr.get("id"):
                g.groups.append(Group(id=str(gr["id"]), label=str(gr.get("label", "")),
                                      parent=gr.get("parent") or None))
        return g


@dataclass
class Table:
    """rows[r][c] is the cell text. spans maps (r, c) -> (rowspan, colspan) for
    the top-left cell of a merged region; cells covered by a merge are None."""
    rows: list[list[Optional[str]]]
    header_rows: int = 1
    spans: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    caption: str = ""

    @property
    def has_merges(self) -> bool:
        return any(rs > 1 or cs > 1 for rs, cs in self.spans.values())


class BlockKind(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    DIAGRAM = "diagram"
    IMAGE = "image"              # picture with no diagram/table inside: described
    CODE = "code"
    REGION = "region"            # not yet understood: needs an agent (scanned crop etc.)


@dataclass
class Block:
    kind: BlockKind
    text: str = ""
    level: int = 0                       # heading level / list depth
    table: Optional[Table] = None
    graph: Optional[Graph] = None
    image_path: Optional[str] = None     # crop on disk, for agents and for the .md
    bbox: Optional[BBox] = None          # in page pixel space of the page image
    page: int = 0
    source: str = ""                     # native-pptx | native-docx | native-pdf | vlm | ...
    confidence: float = 1.0
    review: list[str] = field(default_factory=list)   # unresolved critic findings
    meta: dict = field(default_factory=dict)


@dataclass
class Page:
    number: int                          # 1-based
    image_path: Optional[str] = None     # full-page render (needed for VLM work)
    width: float = 0                     # image pixel size
    height: float = 0
    is_scanned: bool = False
    blocks: list[Block] = field(default_factory=list)
    native_text_spans: list[dict] = field(default_factory=list)  # {"text", "bbox"} in image px
    parser_failed: bool = False          # the chosen page parser gave up; built-in reading used


@dataclass
class Document:
    path: str
    kind: str                            # pdf | docx | pptx
    title: str = ""
    pages: list[Page] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
