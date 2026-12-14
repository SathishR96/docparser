"""IR -> Markdown, with the finishing touches an editor would add:
a clean heading hierarchy, paragraphs re-joined across page breaks, every
diagram as a ```mermaid block, and review notes where the agents were unsure.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from . import mermaid, tables
from .ir import Block, BlockKind, Document


def _rel(path: str, md_dir: Path) -> str:
    try:
        return os.path.relpath(path, md_dir).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def _normalise_headings(blocks: list[Block]) -> None:
    """No level jumps (# then ###), and the top level used becomes #."""
    hs = [b for b in blocks if b.kind == BlockKind.HEADING]
    if not hs:
        return
    top = min(b.level for b in hs)
    prev = 0
    for b in hs:
        lvl = b.level - top + 1
        if lvl > prev + 1:
            lvl = prev + 1
        b.level = max(1, min(lvl, 6))
        prev = b.level


def _join_across_pages(blocks: list[Block]) -> list[Block]:
    out: list[Block] = []
    for b in blocks:
        if (out and b.kind == BlockKind.PARAGRAPH and out[-1].kind == BlockKind.PARAGRAPH
                and b.page != out[-1].page and not b.meta.get("markdown") and not out[-1].meta.get("markdown")
                and out[-1].text and not re.search(r"[.!?:;\"')\]]$", out[-1].text.strip())
                and b.text[:1].islower()):
            out[-1].text = out[-1].text.rstrip("-") + ("" if out[-1].text.endswith("-") else " ") + b.text
            continue
        out.append(b)
    return out


def _stitch_tables(blocks: list[Block]) -> list[Block]:
    """A table that runs onto the next page arrives as two tables: join them,
    dropping the header the printer repeated."""
    out: list[Block] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (prev is not None and b.kind == BlockKind.TABLE and prev.kind == BlockKind.TABLE
                and prev.table and b.table and b.page == prev.page + 1
                and max(map(len, prev.table.rows)) == max(map(len, b.table.rows))):
            t, n = prev.table, b.table
            norm = lambda r: [" ".join((x or "").lower().split()) for x in r]  # noqa: E731
            body = n.rows[n.header_rows:] if n.header_rows and norm(n.rows[0]) == norm(t.rows[0]) else n.rows
            off = len(t.rows) - (len(n.rows) - len(body))
            for (r, c), sp in n.spans.items():
                if r >= len(n.rows) - len(body):
                    t.spans[(r + off, c)] = sp
            t.rows.extend(body)
            prev.review += b.review
            prev.meta["stitched_pages"] = prev.meta.get("stitched_pages", [prev.page]) + [b.page]
            continue
        out.append(b)
    return out


def render(doc: Document, md_path: str, cfg: dict) -> str:
    md_dir = Path(md_path).parent
    shape_mode = cfg.get("shape_mode", "auto")
    with_src = cfg.get("source_comments", True)
    keep_images = cfg.get("embed_diagram_images", False)
    blocks = [b for p in doc.pages for b in p.blocks]
    _normalise_headings(blocks)
    blocks = _join_across_pages(blocks)
    if cfg.get("stitch_tables", True):
        blocks = _stitch_tables(blocks)
    lines: list[str] = []
    if doc.title and not (blocks and blocks[0].kind == BlockKind.HEADING):
        lines += [f"# {doc.title}", ""]
    cur_page = None
    list_open = False
    for b in blocks:
        if doc.kind in ("pdf", "pptx") and b.page and b.page != cur_page and with_src:
            cur_page = b.page
            unit = "slide" if doc.kind == "pptx" else "page"
            lines += [f"<!-- {unit} {b.page} -->", ""]
        if b.kind != BlockKind.LIST_ITEM and list_open:
            lines.append("")
            list_open = False

        if b.kind == BlockKind.HEADING:
            lines += [f"{'#' * b.level} {b.text.strip()}", ""]
        elif b.kind == BlockKind.PARAGRAPH:
            lines += [b.text.strip(), ""]
        elif b.kind == BlockKind.LIST_ITEM:
            marker = "1." if b.meta.get("ordered") else "-"
            lines.append(f"{'  ' * b.level}{marker} {b.text.strip()}")
            list_open = True
        elif b.kind == BlockKind.TABLE and b.table:
            lines += [tables.to_markdown(b.table), ""]
        elif b.kind == BlockKind.DIAGRAM and b.graph:
            g = b.graph
            code = mermaid.to_mermaid(g, shape_mode)
            if with_src:
                src = b.source + (" (from a table)" if b.meta.get("from_table") else "")
                conf = f", confidence {b.confidence:.0%}" if b.confidence < 1 else ""
                lines.append(f"<!-- diagram: {src}{conf}, {len(g.nodes)} nodes, {len(g.edges)} edges -->")
            lines += ["```mermaid", code, "```", ""]
            for n in g.notes:
                if not n.startswith(("converted from", "SmartArt layout", "built from")):
                    lines += [f"> {n}", ""]
            if keep_images and b.image_path:
                lines += [f"<details><summary>Original</summary>\n\n![diagram]({_rel(b.image_path, md_dir)})\n\n</details>", ""]
        elif b.kind == BlockKind.IMAGE:
            alt = (b.text or "image").replace("\n", " ").replace("]", ")")
            if b.image_path:
                lines.append(f"![{alt}]({_rel(b.image_path, md_dir)})")
            else:
                lines.append(f"*[image: {alt}]*")
            if b.meta.get("image_text"):
                lines += ["", f"> {b.meta['image_text']}"]
            lines.append("")
        elif b.kind == BlockKind.REGION and b.image_path:
            lines += [f"![unprocessed region]({_rel(b.image_path, md_dir)})", ""]
        if b.review and cfg.get("review_comments", True):
            for r in b.review[:8]:
                lines.append(f"<!-- REVIEW: {r.replace('--', '-')} -->")
            lines.append("")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:   # same bytes on every OS
        f.write(text)
    return text
