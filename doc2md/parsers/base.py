"""What every page parser returns, and the interface it implements."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..ir import BBox, Document, Page, Table
from ..models import ModelSetupError


class ParserSetupError(ModelSetupError):
    """The parser cannot run at all (not installed, server down): stop and say so."""


# kinds: title heading text list_item caption footnote formula code table chart picture header_footer
TEXT_KINDS = {"title", "heading", "text", "list_item", "caption", "footnote", "formula", "code"}
FIGURE_KINDS = {"picture", "chart"}


@dataclass
class Item:
    """One thing the parser found, in reading order. bbox is in pixels of the page image."""
    kind: str
    bbox: BBox
    text: str = ""
    level: int = 0
    table: Optional[Table] = None


class PageParser:
    name = "parser"
    calls = 0

    def ready(self) -> None:
        """Raise ParserSetupError when the parser cannot be used."""

    def version(self) -> str:
        return ""

    def digital_page(self, doc: Document, page: Page) -> list[Item]:
        """A page with a text layer. Default: read its picture."""
        return self.page_image(page.image_path, page)

    def page_image(self, image_path: str, page: Page) -> list[Item]:
        """A scanned page, after clean-up."""
        raise NotImplementedError
