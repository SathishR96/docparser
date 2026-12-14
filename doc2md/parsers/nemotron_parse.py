"""NVIDIA Nemotron Parse (3.5, also 2.0 / v1.x) on a vLLM server.

It takes control tokens, not instructions, and answers
  <x_0.1><y_0.2>text<x_0.9><y_0.3><class_Text>...
with boxes as fractions of the page, tables in LaTeX and charts as Markdown.
"""
from __future__ import annotations

import re
import threading
from typing import Optional

from PIL import Image

from ..ir import BBox, Page
from ..models import ModelSetupError, PermanentModelError, VisionLM, VLLMServer, _data_uri
from .base import Item, PageParser, ParserSetupError
from .markup import parse_table

TASK = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
_NUM = r"(\d+(?:\.\d+)?)"
BLOCK = re.compile(rf"<x_{_NUM}><y_{_NUM}>(.*?)<x_{_NUM}><y_{_NUM}><class_([^>]+)>", re.S)
KINDS = {"Title": "title", "Section-header": "heading", "Text": "text", "List-item": "list_item",
         "Caption": "caption", "Footnote": "footnote", "Formula": "formula", "Code": "code", "Table": "table",
         "Chart": "chart", "Picture": "picture", "Page-header": "header_footer", "Page-footer": "header_footer",
         "TOC": "text", "Bibliography": "text"}


class _Client(VisionLM):
    """Reuses VisionLM's caching and retries; the request itself is Parse's own."""
    name = "nemotron_parse"

    def __init__(self, cfg: dict):
        # the model works at up to 1664 x 2048: send no more, upscale nothing
        super().__init__(cfg.get("model") or "nvidia/Nemotron-3.5-Parse", max_pixels=1664 * 2048,
                         max_tokens=int(cfg.get("max_tokens") or 8744), cache_dir=cfg.get("cache_dir"))
        self.retry_attempts = int(cfg.get("retry_attempts", 4))
        self.server = VLLMServer(cfg.get("base_url") or "http://localhost:8003/v1", cfg.get("api_key"),
                                 cfg.get("timeout", 600))
        self.wanted = [cfg.get("served_name"), self.model]
        self.served: Optional[str] = None
        self.weights = self.model

    def resolve(self) -> None:
        if self.served is None:
            info = self.server.resolve(self.wanted)
            self.weights = info.get("root") or self.model
            self.model = self.weights                # cache key: answers belong to these weights
            self.served = info["id"]

    def _generate(self, prompt, images, system, max_tokens):
        self.resolve()
        d = self.server.chat({
            "model": self.served, "temperature": 0, "top_k": 1, "repetition_penalty": 1.1,
            "max_tokens": max_tokens, "skip_special_tokens": False,     # boxes and classes are special tokens
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _data_uri(images[0])}}]}]})
        c = d["choices"][0]
        if c.get("finish_reason") == "length":
            raise PermanentModelError("Nemotron Parse hit its token limit on this page")
        return c["message"].get("content") or ""


def clean_text(s: str) -> str:
    s = s.replace("<tbc>", "").replace(r"\<|unk|\>", "").replace(r"\unknown", "")
    return re.sub(r"</?s>|<pad>|<unk>", "", s).strip()


def parse_output(raw: str, width: float, height: float) -> list[Item]:
    out, seen = [], set()
    for m in BLOCK.finditer(raw or ""):
        x0, y0, body, x1, y1, cls = m.groups()
        key = (cls, x0, y0, x1, y1, body)
        if key in seen:                              # a looping model repeats itself
            continue
        seen.add(key)
        xs, ys = sorted((float(x0), float(x1))), sorted((float(y0), float(y1)))
        box = BBox(*(min(1.0, v) * s for v, s in zip((xs[0], ys[0], xs[1], ys[1]), (width, height) * 2)))
        kind, text, level, table = KINDS.get(cls, "text"), clean_text(body), 0, None
        if kind in ("title", "heading"):
            h = re.match(r"(#+)\s*", text)
            level = len(h.group(1)) if h else (1 if kind == "title" else 2)
            text = text[h.end():] if h else text
        elif kind == "list_item":
            text = re.sub(r"^\s*[-*•◦▪●‣]\s+", "", text)
        elif kind in ("table", "chart"):
            table = parse_table(text)
            t = re.search(r"(?m)^title:[ \t]*(.+)$", text) if kind == "chart" else None
            if table is not None and t:
                table.caption = t.group(1).strip()
            if table is None and kind == "table":
                kind = "text" if text else "picture"
        if text or kind in ("picture", "chart"):
            out.append(Item(kind, box, text=text, level=level, table=table))
    return out


class NemotronParseParser(PageParser):
    name = "nemotron_parse"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.client = _Client(cfg)
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        return self.client.calls

    def ready(self) -> None:
        try:
            self.client.resolve()
        except ModelSetupError as e:
            raise ParserSetupError(f"nemotron_parse: {e}") from e

    def version(self) -> str:
        return str(self.client.weights)

    def page_image(self, image_path: str, page: Page) -> list[Item]:
        self.ready()
        with Image.open(image_path) as im:
            img = im.convert("RGB")
        raw = self.client.chat(TASK, [img])
        items = parse_output(raw, *img.size)
        if not items and clean_text(re.sub(r"<[^>]+>", "", raw)):
            raise ValueError("Nemotron Parse answered without boxes: is the server dropping special tokens?")
        if int(self.cfg.get("passes", 2)) > 1:
            for it in items:
                if it.kind in ("table", "chart") and it.table:
                    self._refine(img, it)
        return items

    def _refine(self, img: Image.Image, it: Item) -> None:
        """Second look at a table or chart, filling the frame. Kept only when
        it reads at least as much, so a bad crop cannot lose cells."""
        pad = 12
        b = it.bbox
        crop = img.crop((max(0, int(b.x0 - pad)), max(0, int(b.y0 - pad)),
                         min(img.width, int(b.x1 + pad)), min(img.height, int(b.y1 + pad))))
        if min(crop.size) < 40:
            return
        try:
            found = [x for x in parse_output(self.client.chat(TASK, [crop]), *crop.size) if x.table]
        except ModelSetupError:
            raise
        except Exception:  # noqa: BLE001 - the first reading stands
            return
        size = lambda t: sum(1 for r in t.rows for c in r if (c or "").strip())  # noqa: E731
        if len(found) == 1 and size(found[0].table) >= size(it.table):
            found[0].table.caption = found[0].table.caption or it.table.caption
            it.table, it.text = found[0].table, found[0].text
