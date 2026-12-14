"""Parser items -> blocks, without losing what the built-in reader knows.

On a digital page the PDF itself is the truth: text is copied from its text
layer, a parser table is accepted only if it has the built-in table's words
and invents none, drawings the parser overlooked stay, and any sentence the
parser skipped is put back where it belongs.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Optional

from ..ir import BBox, Block, BlockKind, Page, Table
from .base import FIGURE_KINDS, TEXT_KINDS, Item

Crop = Callable[[BBox, str], str]          # (box, name) -> path of the crop
TEXT = (BlockKind.HEADING, BlockKind.PARAGRAPH, BlockKind.LIST_ITEM)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:[.,][0-9]+)*%?", re.sub(r"<[^>]+>", " ", text or "").lower())


def _squash(text: str) -> str:
    """Letters and digits only: "18 th" and "18th" are the same."""
    return re.sub(r"[\W_]+", "", re.sub(r"<[^>]+>", "", text or "").lower())


def table_text(t: Optional[Table]) -> str:
    return " ".join(str(c or "") for r in (t.rows if t else []) for c in r)


def inside(inner: BBox, outer: BBox) -> float:
    """Share of `inner` that lies in `outer`."""
    ix = max(0.0, min(inner.x1, outer.x1) - max(inner.x0, outer.x0))
    iy = max(0.0, min(inner.y1, outer.y1) - max(inner.y0, outer.y0))
    return ix * iy / max(1.0, inner.w * inner.h)


def _overlap(a: BBox, b: BBox) -> float:
    return max(inside(a, b), inside(b, a))


def _covered(need: list[str], have: Counter) -> float:
    if not need:
        return 1.0
    return sum(min(n, have[w]) for w, n in Counter(need).items()) / len(need)


def text_block(it: Item, page: Page, source: str) -> Block:
    if it.kind in ("title", "heading"):
        return Block(BlockKind.HEADING, text=" ".join(it.text.split()), level=max(1, it.level), bbox=it.bbox,
                     page=page.number, source=source)
    if it.kind == "list_item":
        return Block(BlockKind.LIST_ITEM, text=" ".join(it.text.split()), bbox=it.bbox, page=page.number,
                     source=source)
    text = it.text
    if it.kind == "code":
        text = f"```\n{text}\n```"
    elif it.kind == "formula" and "$" not in text:
        text = f"$$\n{text}\n$$"
    return Block(BlockKind.PARAGRAPH, text=text, bbox=it.bbox, page=page.number, source=source,
                 meta={"markdown": True} if it.kind in ("code", "formula") else {})


def figure_block(it: Item, page: Page, source: str, crop: Crop) -> Block:
    """Pictures and charts are still understood by the agents, not by the parser."""
    meta = {"hint": "parser_figure"}
    if it.table:
        meta["parser_table"] = it.table
    return Block(BlockKind.REGION, bbox=it.bbox, page=page.number, image_path=crop(it.bbox, it.kind),
                 source=source, meta=meta)


def scanned_blocks(items: list[Item], figures: list[Block], page: Page, source: str, crop: Crop) -> list[Block]:
    """A scanned page: nothing to check against, so the parser's reading is
    used as is. `figures` are diagrams the Perceiver saw; the ones the parser
    missed or took for loose text are added."""
    blocks: list[Block] = []
    found = [i.bbox for i in items if i.kind in FIGURE_KINDS]
    extra = [f for f in figures if not any(_overlap(f.bbox, b) > 0.5 for b in found)]
    tables = [f for f in extra if f.meta.get("type") == "table_flowchart"]
    extra = [f for f in extra if f not in tables]
    for it in items:
        if it.kind == "header_footer":
            continue
        if it.kind in TEXT_KINDS:
            if any(inside(it.bbox, f.bbox) > 0.6 for f in extra):
                continue                                          # a label inside that diagram
            blocks.append(text_block(it, page, source))
        elif it.kind == "table":
            if any(inside(it.bbox, f.bbox) > 0.6 for f in extra):
                continue
            flow = any(_overlap(it.bbox, f.bbox) > 0.5 for f in tables)
            blocks.append(Block(BlockKind.TABLE, table=it.table, bbox=it.bbox, page=page.number,
                                image_path=crop(it.bbox, "table"), source=source,
                                meta={"parser": True, "force_flow": flow}))
        else:
            blocks.append(figure_block(it, page, source, crop))
    for f in extra:
        insert(blocks, f)
    return blocks


def insert(blocks: list[Block], b: Block) -> None:
    """Put b before the first block that sits below it in the same column."""
    if b.bbox:
        for i, x in enumerate(blocks):
            if x.bbox and x.bbox.cy > b.bbox.cy and \
                    min(x.bbox.x1, b.bbox.x1) - max(x.bbox.x0, b.bbox.x0) > 0.2 * min(x.bbox.w, b.bbox.w):
                blocks.insert(i, b)
                return
    blocks.append(b)


def digital_blocks(items: list[Item], native: list[Block], page: Page, source: str, crop: Crop) -> tuple[list[Block], dict]:
    """A page with a text layer. Returns the blocks and what was corrected."""
    log = {"recovered": [], "ungrounded": [], "tables_kept_native": 0, "figures_kept_native": 0}
    page_area = max(1.0, page.width * page.height)
    spans = [(BBox(*s["bbox"]), s["text"]) for s in page.native_text_spans]
    page_words = Counter(w for _, t in spans for w in words(t))
    page_chars = _squash(" ".join(t for _, t in spans))
    for b in native:                                              # rebuilt cells can join split glyphs
        page_words.update(words(table_text(b.table)))
    regions = [b for b in native if b.kind == BlockKind.REGION]
    nat_tables = [b for b in native if b.kind == BlockKind.TABLE]

    # 1. figures
    figs: list[tuple[Item, list[Block]]] = []
    used_regions: set[int] = set()
    for it in items:
        if it.kind not in FIGURE_KINDS:
            continue
        on_it = sum(1 for b, _ in spans if it.bbox.contains(b.cx, b.cy))
        if it.kind == "picture" and it.bbox.w * it.bbox.h > 0.6 * page_area and on_it >= 3:
            continue                                              # a background photo
        if any(inside(it.bbox, t.bbox) > 0.8 for t in nat_tables):
            continue
        hits = [r for r in regions if id(r) not in used_regions and _overlap(r.bbox, it.bbox) > 0.5]
        used_regions.update(id(r) for r in hits)
        if len(hits) == 1 and 0.8 < (it.bbox.w * it.bbox.h) / max(1.0, hits[0].bbox.w * hits[0].bbox.h) < 4:
            blk = figure_block(it, page, source, crop)            # often includes the axis labels we cut off
            blk.meta["hint"] = hits[0].meta.get("hint", "parser_figure")
            figs.append((it, [blk]))
        elif hits:
            figs.append((it, hits))
        else:
            figs.append((it, [figure_block(it, page, source, crop)]))
    lost_regions = [r for r in regions if id(r) not in used_regions]
    log["figures_kept_native"] = len(lost_regions)
    taken = [b.bbox for _, bs in figs for b in bs] + [r.bbox for r in lost_regions]
    by_item = {id(it): bs for it, bs in figs}

    # 2. tables
    used_tables: set[int] = set()
    choice: dict[int, Optional[Block]] = {}
    for it in items:
        if it.kind != "table" or not it.table:
            continue
        hits = [t for t in nat_tables if _overlap(t.bbox, it.bbox) > 0.5]
        mine = words(table_text(it.table))
        grounded = _covered(mine, page_words) >= 0.97
        complete = all(_covered(words(table_text(t.table)), Counter(mine)) >= 0.97 for t in hits)
        if any(inside(it.bbox, t) > 0.6 for t in taken):
            choice[id(it)] = None
        elif grounded and complete:
            used_tables.update(id(t) for t in hits)
            choice[id(it)] = Block(BlockKind.TABLE, table=it.table, bbox=it.bbox, page=page.number,
                                   image_path=crop(it.bbox, "table"), source=source)
        elif hits:
            log["tables_kept_native"] += 1
            choice[id(it)] = None                                 # the native one goes in below
        else:
            b = Block(BlockKind.TABLE, table=it.table, bbox=it.bbox, page=page.number,
                      image_path=crop(it.bbox, "table"), source=source)
            extra = sorted({w for w in mine if w not in page_words})
            b.review.append("table has text that is not in the PDF's text layer, check: " + ", ".join(extra[:8]))
            choice[id(it)] = b
    lost_tables = [t for t in nat_tables if id(t) not in used_tables]
    table_boxes = [b.bbox for b in choice.values() if b] + [t.bbox for t in lost_tables]

    # 3. everything in the parser's order; text copied from the text layer
    out: list[Block] = []
    have: Counter = Counter()
    claimed: set[int] = set()
    for it in items:
        if id(it) in by_item:
            out += by_item[id(it)]
        elif it.kind == "table":
            if choice.get(id(it)):
                out.append(choice[id(it)])
                have.update(words(table_text(it.table)))
        elif it.kind in TEXT_KINDS:
            if any(inside(it.bbox, z) > 0.6 for z in taken + table_boxes):
                continue
            mine = [i for i, (b, _) in enumerate(spans) if i not in claimed and it.bbox.contains(b.cx, b.cy, pad=2)
                    and not any(z.contains(b.cx, b.cy) for z in taken + table_boxes)]
            exact = " ".join(spans[i][1] for i in mine)
            a, b_ = words(it.text), words(exact)
            blk = text_block(it, page, source)
            q = _squash(it.text)
            known = _covered(a, page_words) >= 0.7 or (len(q) >= 6 and q in page_chars)
            if not known and it.text.strip().isdigit() and not 0.15 < it.bbox.cy / page.height < 0.85:
                continue                                          # page number, already dropped by the loader
            if a and not known:
                log["ungrounded"].append(it.text[:80])
                blk.review.append("text seen on the page but not in the PDF's text layer")
            elif mine and Counter(a) != Counter(b_) and (
                    _covered(b_, Counter(a)) > 0.5 or q == _squash(exact)):
                # same passage, different spelling: the text layer wins (markup is lost, letters are right)
                blk.text = re.sub(r"^\s*[•●▪■◦]\s*", "", exact)
            claimed.update(mine)
            nh = next((n for n in native if n.kind == BlockKind.HEADING and n.bbox
                       and _overlap(n.bbox, it.bbox) > 0.5 and set(words(n.text)) & set(a)), None)
            if nh is not None and it.kind not in ("list_item", "code", "formula"):
                blk.kind, blk.level = BlockKind.HEADING, nh.level       # font sizes compare across pages
                blk.text = " ".join(blk.text.split())
            elif blk.kind == BlockKind.HEADING:
                blk.level = max(2, blk.level)
            out.append(blk)
            have.update(words(blk.text))

    # 4. put back what the parser left out
    for r in lost_regions + lost_tables:
        insert(out, r)
        have.update(words(table_text(r.table)))
    for n in native:
        if n.kind not in TEXT or not n.bbox:
            continue
        if any(inside(n.bbox, z) > 0.6 for z in taken):
            continue                                              # now part of a figure
        w = words(n.text)
        if w and _covered(w, have) >= 0.8:
            have.subtract({k: min(c, have[k]) for k, c in Counter(w).items()})
            continue
        if not w and any(x.bbox and inside(n.bbox, x.bbox) > 0.6 for x in out):
            continue
        log["recovered"].append(n.text[:80])
        insert(out, n)
    return out, log
