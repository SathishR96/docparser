"""Tools the agents use, plus the shared run context and trace.

Every tool call is recorded in the trace (trace.jsonl in the output folder),
so you can see, per region, what the agents looked at, what they concluded,
what the critic objected to and what was changed.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image

from . import cvision, mermaid, tables
from .ir import BBox, Graph, Page, Table
from .models import VisionLM, prepare_image


log = logging.getLogger(__name__)


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]


@dataclass
class Context:
    cfg: dict
    vlm: VisionLM
    workdir: Path
    trace_path: Optional[Path] = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _n: int = 0
    tools: dict[str, Tool] = field(default_factory=dict)
    _coord: Optional[str] = None
    _coord_lock: threading.Lock = field(default_factory=threading.Lock)

    def trace(self, agent: str, event: str, **data: Any) -> None:
        if not self.trace_path:
            return
        rec = {"t": round(time.time(), 2), "agent": agent, "event": event, **data}
        with self._lock:
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def new_asset(self, stem: str, ext: str = ".png") -> str:
        with self._lock:
            self._n += 1
            n = self._n
        p = self.workdir / "assets" / f"{stem}_{n:04d}{ext}"
        p.parent.mkdir(parents=True, exist_ok=True)
        return str(p)

    def use(self, agent: str, tool: str, **kwargs: Any) -> Any:
        t = self.tools[tool]
        out = t.fn(**kwargs)
        self.trace(agent, "tool", tool=tool, args={k: v for k, v in kwargs.items()
                                                   if isinstance(v, (str, int, float, list, type(None)))})
        return out

    @property
    def coord_mode(self) -> str:
        """How this model writes boxes: norm1000 (x first, 0-1000), yx1000
        (y first, 0-1000: Gemma) or absolute (pixels: Qwen2.5-VL). `auto` starts
        from the model family and, on a vLLM server, measures it once."""
        mode = self.cfg.get("coord_mode", "auto")
        if mode != "auto":
            return mode
        if self._coord is None:
            with self._coord_lock:
                if self._coord is None:
                    guess = family_coord_mode(str(self.cfg.get("model", {}).get("model", "")))
                    if self.cfg.get("model", {}).get("backend") == "vllm" and self.cfg.get("probe_coords", True):
                        guess = self._probe_coords(guess)
                    self._coord = guess
        return self._coord

    def _probe_coords(self, guess: str) -> str:
        """Show the model one blue rectangle at a known place and see which
        convention its answer fits."""
        from PIL import ImageDraw

        from . import prompts
        size, true = (1200, 800), BBox(700, 100, 1000, 260)
        img = Image.new("RGB", size, "white")
        ImageDraw.Draw(img).rectangle(true.as_list(), fill=(30, 70, 200))
        sent = prepare_image(img, self.vlm.max_pixels).size
        best, best_iou = guess, 0.0
        for mode in [guess] + [m for m in ("norm1000", "yx1000", "absolute") if m != guess]:
            prompt = prompts.in_coord_order(prompts.probe_box(prompts.coord_rule(mode, *sent)), mode)
            try:
                d = self.vlm.ask_json(prompt, [img], system=prompts.SYSTEM, retries=0, max_tokens=200)
                got = model_box_to_image(d.get("bbox") if isinstance(d, dict) else None, mode, sent, size)
            except ValueError:
                got = None
            score = cvision.iou(got, true) if got else 0.0
            self.trace("setup", "probe_coords", mode=mode, iou=round(score, 2))
            if score > best_iou:
                best, best_iou = mode, score
            if score > 0.7:
                break
        if best_iou < 0.5:
            log.warning("the model located a plain rectangle poorly (overlap %.0f%%): diagram boxes and page "
                        "regions may be off; a layout parser (docling, nemotron_parse) helps here", best_iou * 100)
        return best


def family_coord_mode(model: str) -> str:
    m = model.lower()
    if "gemma" in m:
        return "yx1000"
    if "qwen2" in m:
        return "absolute"
    return "norm1000"


# --------------------------------------------------------------------- helpers
def model_box_to_image(box: list, mode: str, sent_size: tuple[int, int],
                       img_size: tuple[int, int]) -> Optional[BBox]:
    """Map a bbox from the model's coordinate space to the image's pixels."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    iw, ih = img_size
    if mode == "yx1000":
        x0, y0, x1, y1 = y0, x0, y1, x1
    if mode in ("norm1000", "yx1000"):
        sx, sy = iw / 1000.0, ih / 1000.0
    else:
        sx, sy = iw / sent_size[0], ih / sent_size[1]
    b = BBox(min(x0, x1) * sx, min(y0, y1) * sy, max(x0, x1) * sx, max(y0, y1) * sy)
    b = BBox(max(0, b.x0), max(0, b.y0), min(iw, b.x1), min(ih, b.y1))
    return b if b.w > 2 and b.h > 2 else None


def _crop(image_path: str, bbox: BBox, out_path: str, pad: float = 6, upscale_to: int = 0) -> str:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    box = (max(0, int(bbox.x0 - pad)), max(0, int(bbox.y0 - pad)),
           min(w, int(bbox.x1 + pad)), min(h, int(bbox.y1 + pad)))
    c = img.crop(box)
    if upscale_to and max(c.size) < upscale_to:
        f = upscale_to / max(c.size)
        c = c.resize((int(c.width * f), int(c.height * f)), Image.LANCZOS)
    c.save(out_path)
    return out_path


def native_text_in(page: Optional[Page], bbox: Optional[BBox]) -> list[str]:
    if not page or not bbox or not page.native_text_spans:
        return []
    out = []
    for s in page.native_text_spans:
        b = BBox(*s["bbox"])
        if bbox.contains(b.cx, b.cy, pad=4):
            out.append(s["text"])
    return out


def native_spans_in(page: Optional[Page], bbox: Optional[BBox]) -> list[dict]:
    """Text-layer strings inside bbox with their centre on a 0-1000 scale of
    that box: lets a model pin printed numbers to bars, slices and regions."""
    if not page or not bbox or not page.native_text_spans or bbox.w <= 0 or bbox.h <= 0:
        return []
    out = []
    for s in page.native_text_spans:
        b = BBox(*s["bbox"])
        if bbox.contains(b.cx, b.cy, pad=4):
            out.append({"text": s["text"], "x": round((b.cx - bbox.x0) / bbox.w * 1000),
                        "y": round((b.cy - bbox.y0) / bbox.h * 1000)})
    out.sort(key=lambda d: (d["y"], d["x"]))
    return out


def build_tools(ctx: Context) -> dict[str, Tool]:
    def crop_region(image_path: str, bbox: BBox, stem: str = "crop", upscale_to: int = 0, pad: float = 6) -> str:
        return _crop(image_path, bbox, ctx.new_asset(stem), pad=pad, upscale_to=upscale_to)

    def detect_shapes(image_path: str) -> list:
        return cvision.detect_shapes(image_path)

    def detect_grid(image_path: str):
        return cvision.detect_grid(image_path)

    def row_gaps(image_path: str) -> list[int]:
        return cvision.row_gaps(image_path)

    def overlay(image_path: str, marks: list) -> str:
        return cvision.overlay_marks(image_path, marks, ctx.new_asset("marked"))

    def tiles(w: int, h: int, tile: int) -> list[BBox]:
        return cvision.tiles(w, h, tile, ctx.cfg.get("tile_overlap", 0.18))

    def zoom(image_path: str, bbox: BBox) -> str:
        return _crop(image_path, bbox, ctx.new_asset("zoom"), pad=12, upscale_to=1200)

    def lint_graph(graph: Graph) -> list[dict]:
        return mermaid.lint(graph)

    def render_graph(graph: Graph) -> Optional[str]:
        code = mermaid.to_mermaid(graph, ctx.cfg.get("shape_mode", "auto"))
        return mermaid.render_png(code, ctx.new_asset("render"))

    def validate_mermaid(code: str) -> tuple[bool, str]:
        return mermaid.validate_with_mmdc(code)

    def table_flow(table: Table) -> Optional[Graph]:
        return tables.table_to_graph(table)

    def table_flow_score(table: Table) -> float:
        return tables.flow_score(table)

    def sent_size(image_path: str) -> tuple[int, int]:
        return prepare_image(image_path, ctx.vlm.max_pixels).size

    tools = [
        Tool("crop_region", "Cut a region out of a page image", crop_region),
        Tool("zoom", "Enlarge a small area to read fine print", zoom),
        Tool("lint_graph", "Structural checks on an extracted diagram", lint_graph),
        Tool("render_graph", "Render the Mermaid of a graph to PNG (needs mermaid-cli)", render_graph),
        Tool("validate_mermaid", "Parse Mermaid with mermaid-cli", validate_mermaid),
        Tool("table_to_graph", "Rule-based conversion of a table-flowchart", table_flow),
        Tool("table_flow_score", "How flowchart-like a table is (0..1)", table_flow_score),
        Tool("sent_size", "Image size as the model sees it", sent_size),
        Tool("detect_shapes", "Geometric outlines and their shapes (OpenCV)", detect_shapes),
        Tool("detect_grid", "Ruled table grid: rows, columns, merged cells", detect_grid),
        Tool("row_gaps", "Whitespace gaps between rows of a borderless table", row_gaps),
        Tool("overlay", "Draw node boxes with id tags on the picture", overlay),
        Tool("tiles", "Overlapping tiles for big pictures", tiles),
        Tool("native_text_in", "Native text-layer strings inside a bbox", native_text_in),
    ]
    ctx.tools = {t.name: t for t in tools}
    return ctx.tools
