"""Page parsers: who decides what is where on a page.

  builtin         the pipeline's own way: PDF text layer + drawing clusters on
                  digital pages, the Perceiver agent on scanned ones.
  docling         IBM Docling (layout, table structure, OCR) in this process.
  nemotron_parse  NVIDIA Nemotron Parse on a vLLM server.

A parser only proposes. Digital pages are checked against the PDF's own text
and drawings (see merge.py), and everything after the parser (diagram, table,
chart, critic, composer agents) is the same whichever parser is used.
Office files keep their native readers: their XML already holds exact shapes.
"""
from __future__ import annotations

from typing import Optional

from .base import Item, PageParser, ParserSetupError

__all__ = ["Item", "PageParser", "ParserSetupError", "build_parser", "PARSERS"]
PARSERS = ("builtin", "docling", "nemotron_parse")


def build_parser(cfg: dict) -> Optional[PageParser]:
    """None means builtin."""
    name = (cfg or {}).get("name") or "builtin"
    if name == "builtin":
        return None
    if name == "docling":
        from .docling_parser import DoclingParser
        return DoclingParser(cfg)
    if name == "nemotron_parse":
        from .nemotron_parse import NemotronParseParser
        return NemotronParseParser(cfg)
    raise ParserSetupError(f"unknown parser {name!r}; choose one of {', '.join(PARSERS)}")
