"""PDF loader: native text layer where there is one, page images always.

Per page it decides, like a person flicking through, whether the page is
scanned (no usable text layer) or native. Native pages yield text blocks with
heading levels from font size, tables from PyMuPDF's table finder, and
"regions" for embedded pictures and clusters of vector drawings (likely
diagrams) that the agents then look at. Scanned pages become one region each.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Optional

import pymupdf

from ..ir import BBox, Block, BlockKind, Document, Page, Table
from .common import crop

log = logging.getLogger(__name__)
BULLET = re.compile(r"^\s*([•▪◦‣●○■□\-–*]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")


def _inside(b: BBox, regions: list[BBox], pad: float = 2) -> bool:
    return any(r.contains(b.cx, b.cy, pad) for r in regions)


def _cluster_drawings(page, scale: float, exclude: list[BBox]) -> list[BBox]:
    """Group vector drawings that touch each other; big groups with several
    closed shapes are probably a diagram."""
    items = []
    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        bb = BBox(r.x0 * scale, r.y0 * scale, r.x1 * scale, r.y1 * scale)
        if _inside(bb, exclude):
            continue
        items.append(bb)
    pw, ph = page.rect.width * scale, page.rect.height * scale
    # drop full-page frames / backgrounds, and long thin rules (the line under a slide
    # title, separators): they would glue the title or unrelated parts onto a diagram
    items = [b for b in items if not (b.w > pw * 0.9 and b.h > ph * 0.9)
             and not (b.h < 3 * scale and b.w > pw * 0.4) and not (b.w < 3 * scale and b.h > ph * 0.4)]
    if not items:
        return []
    gap = 12 * scale
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j]
            if a.x0 - gap <= b.x1 and b.x0 - gap <= a.x1 and a.y0 - gap <= b.y1 and b.y0 - gap <= a.y1:
                parent[find(i)] = find(j)
    groups: dict[int, list[BBox]] = {}
    for i, b in enumerate(items):
        groups.setdefault(find(i), []).append(b)
    out = []
    for g in groups.values():
        closed = [b for b in g if b.w > 15 * scale and b.h > 10 * scale]
        if len(g) < 4 or len(closed) < 2:
            continue
        u = BBox(min(b.x0 for b in g), min(b.y0 for b in g), max(b.x1 for b in g), max(b.y1 for b in g))
        if u.w * u.h < pw * ph * 0.02:
            continue
        out.append(u)
    return out


def load_pdf(path: str, workdir: str, dpi: int = 200, scanned_char_threshold: int = 40) -> Document:
    wd = Path(workdir)
    (wd / "pages").mkdir(parents=True, exist_ok=True)
    (wd / "assets").mkdir(parents=True, exist_ok=True)
    doc = Document(path=path, kind="pdf")
    scale = dpi / 72.0
    try:
        pdf_ = pymupdf.open(path)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot open PDF (damaged or not a PDF): {e}") from e
    if pdf_.needs_pass and not pdf_.authenticate(""):
        raise ValueError("PDF is password-protected")
    with pdf_ as pdf:
        doc.title = (pdf.metadata or {}).get("title", "") or ""
        # body font size across the document, for heading levels
        sizes: Counter = Counter()
        dicts = [page.get_text("dict", sort=True) for page in pdf]   # read each page's text once
        for dct in dicts:
            for b in dct["blocks"]:
                for l in b.get("lines", []):
                    for s in l["spans"]:
                        sizes[round(s["size"], 1)] += len(s["text"].strip())
        body = sizes.most_common(1)[0][0] if sizes else 10.0
        # slide decks (landscape pages, little text) get slide-style headings
        land = sum(1 for p in pdf if p.rect.width > p.rect.height * 1.15)
        deck = land >= 0.7 * len(pdf) and sum(sizes.values()) / max(1, len(pdf)) < 1500
        doc.meta["deck"] = deck

        for pno, page in enumerate(pdf, 1):
            pix = page.get_pixmap(dpi=dpi)
            img_path = str(wd / "pages" / f"page_{pno:03d}.png")
            pix.pil_save(img_path, compress_level=1)   # fast: page images are working files
            pg = Page(number=pno, image_path=img_path, width=pix.width, height=pix.height)
            text = page.get_text("text")
            img_infos = page.get_image_info()
            page_area = page.rect.width * page.rect.height or 1
            img_cov = sum(abs(pymupdf.Rect(i["bbox"])) for i in img_infos) / page_area
            pg.is_scanned = len(text.strip()) < scanned_char_threshold and (img_cov > 0.3 or not text.strip())
            if pg.is_scanned:
                pg.blocks.append(Block(BlockKind.REGION, bbox=BBox(0, 0, pix.width, pix.height), page=pno,
                                       image_path=img_path, source="scan", meta={"hint": "scanned_page"}))
                doc.pages.append(pg)
                continue

            taken: list[BBox] = []
            # tables
            try:
                tabs = page.find_tables().tables
            except Exception as e:  # noqa: BLE001
                log.debug("find_tables failed on p%d: %s", pno, e)
                tabs = []
            chars = _page_chars(page) if tabs else []
            for ti, tab in enumerate(tabs):
                r = tab.bbox
                rows, top = _table_rows(tab, chars)
                head = _header_above(tab, chars, rows)
                if head:
                    rows.insert(0, head[0])
                    r = (r[0], head[1], r[2], r[3])
                bb = BBox(r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale)
                # the finder often splits on stray rulings: drop columns/rows that are empty throughout
                keep = [i for i in range(max(map(len, rows), default=0))
                        if any(i < len(r) and (r[i] or "").strip() for r in rows)]
                rows = [[(r[i] or "") if i < len(r) else "" for i in keep] for r in rows]
                rows = [r for r in rows if any(c.strip() for c in r)]
                if len(rows) < 2 or max(len(r) for r in rows) < 2:
                    continue
                crop_path = crop(img_path, bb, str(wd / "assets" / f"p{pno:03d}_table{ti + 1}.png"))
                pg.blocks.append(Block(BlockKind.TABLE, table=Table(rows=rows), bbox=bb, page=pno,
                                       image_path=crop_path, source="native-pdf"))
                taken.append(bb)
            # embedded pictures
            dct = dicts[pno - 1]
            line_boxes = [BBox(*(v * scale for v in l["bbox"])) for b in dct["blocks"]
                          if b.get("type") == 0 for l in b["lines"]
                          if "".join(sp["text"] for sp in l["spans"]).strip()]
            for ii, info in enumerate(img_infos):
                r = info["bbox"]
                bb = BBox(r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale)
                if bb.w * bb.h < pix.width * pix.height * 0.01 or _inside(bb, taken):
                    continue
                on_top = sum(1 for lb in line_boxes if bb.contains(lb.cx, lb.cy))
                if bb.w * bb.h > pix.width * pix.height * 0.35 and on_top >= 3:
                    # a photo with the slide's text laid over it: background, not content
                    log.debug("p%d: image %d is a background (%d text lines on it)", pno, ii + 1, on_top)
                    continue
                cp = crop(img_path, bb, str(wd / "assets" / f"p{pno:03d}_img{ii + 1}.png"), pad=2)
                pg.blocks.append(Block(BlockKind.REGION, bbox=bb, page=pno, image_path=cp,
                                       source="native-pdf", meta={"hint": "embedded_image"}))
                taken.append(bb)
            # vector diagrams
            for di, bb in enumerate(_cluster_drawings(page, scale, taken)):
                cp = crop(img_path, bb, str(wd / "assets" / f"p{pno:03d}_diagram{di + 1}.png"))
                pg.blocks.append(Block(BlockKind.REGION, bbox=bb, page=pno, image_path=cp,
                                       source="native-pdf", meta={"hint": "vector_diagram"}))
                taken.append(bb)

            # text
            _text_blocks(page, dct, pg, pno, scale, taken, body, deck)
            pg.blocks = _reading_order(pg.blocks)
            pg.blocks = _merge_paragraphs(pg.blocks)
            doc.pages.append(pg)
    _drop_running_headers(doc)
    return doc


def _drop_running_headers(doc: Document) -> None:
    """Text repeated in the top/bottom band of most pages is a running header,
    footer or page number: a reader skips it, so do we."""
    if len(doc.pages) < 3:
        return
    seen: Counter = Counter()
    for p in doc.pages:
        band = p.height * 0.07
        for b in p.blocks:
            if b.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING) and b.bbox and \
                    (b.bbox.y1 < band or b.bbox.y0 > p.height - band):
                seen[re.sub(r"\d+", "#", b.text.strip())] += 1
    repeated = {t for t, n in seen.items() if n >= max(3, len(doc.pages) // 2)}
    for p in doc.pages:
        band = p.height * 0.07
        p.blocks = [b for b in p.blocks if not (
            b.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING) and b.bbox and
            (b.bbox.y1 < band or b.bbox.y0 > p.height - band) and
            re.sub(r"\d+", "#", b.text.strip()) in repeated)]


# ---------------------------------------------------------------------------
# characters, lines, tables

def _page_chars(page) -> list[tuple]:
    """(x0, y0, x1, y1, char, size) for every glyph on the page."""
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                for c in sp["chars"]:
                    x0, y0, x1, y1 = c["bbox"]
                    out.append((x0, y0, x1, y1, c["c"], sp["size"]))
    return out


def _chars_to_text(cs: list[tuple]) -> str:
    """Glyphs in a box -> text, lines by vertical centre (so a comma drawn in
    another font still joins its number), words by horizontal gaps."""
    cs = [c for c in cs if c[4].strip() or c[4] == " "]
    if not cs:
        return ""
    cs.sort(key=lambda c: ((c[1] + c[3]) / 2, c[0]))
    lines: list[list[tuple]] = []
    for c in cs:
        cy = (c[1] + c[3]) / 2
        for ln in lines:
            ly = sum((x[1] + x[3]) / 2 for x in ln) / len(ln)
            if abs(cy - ly) < 0.45 * max(c[5], ln[0][5]):
                ln.append(c)
                break
        else:
            lines.append([c])
    lines.sort(key=lambda ln: min(x[1] for x in ln))
    out = []
    for ln in lines:
        ln.sort(key=lambda c: c[0])
        t, prev = "", None
        for c in ln:
            if prev is not None and c[4] != " " and c[0] - prev[2] > 0.22 * c[5] and not t.endswith(" "):
                t += " "
            t += c[4]
            prev = c
        t = " ".join(t.split())
        if t:
            out.append(t)
    return "\n".join(out)


def _in(c: tuple, r) -> bool:
    cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
    return r[0] - 0.5 <= cx <= r[2] + 0.5 and r[1] - 0.5 <= cy <= r[3] + 0.5


def _table_rows(tab, chars) -> tuple[list[list], float]:
    rows = []
    for row in tab.rows:
        rows.append([None if cell is None else _chars_to_text([c for c in chars if _in(c, cell)])
                     for cell in row.cells])
    return rows, tab.bbox[1]


def _header_above(tab, chars, rows) -> Optional[tuple[list[str], float]]:
    """Coloured header boxes often sit just above the ruled part, outside what
    the table finder returns: take text right above that lines up with the
    columns."""
    cols = [c for c in (tab.rows[0].cells if tab.rows else []) if c is not None]
    if len(cols) < 2:
        return None
    x0, y0, x1, _ = tab.bbox
    row_h = sorted((r.bbox[3] - r.bbox[1]) for r in tab.rows)[len(tab.rows) // 2]
    first = _chars_to_text([c for c in chars if _in(c, tab.rows[0].bbox)])
    if not first:
        return None
    top = y0 - 4 * row_h
    above = [c for c in chars if top <= (c[1] + c[3]) / 2 < y0 - 1 and x0 - 2 <= (c[0] + c[2]) / 2 <= x1 + 2]
    if not above:
        return None
    # only the band directly above: stop at a vertical gap bigger than a row
    ys = sorted({round((c[1] + c[3]) / 2) for c in above}, reverse=True)
    lim = ys[0]
    for y in ys[1:]:
        if lim - y > 1.6 * row_h:
            break
        lim = y
    if y0 - ys[0] > 2.5 * row_h:
        return None
    above = [c for c in above if (c[1] + c[3]) / 2 >= lim - 1]
    head = [_chars_to_text([c for c in above if cell[0] - 1 <= (c[0] + c[2]) / 2 <= cell[2] + 1]).replace("\n", " ")
            for cell in tab.rows[0].cells if cell is not None]
    if sum(1 for h in head if h) < max(2, len(head) // 2):
        return None
    return head, min(c[1] for c in above)


# ---------------------------------------------------------------------------
# text blocks

_PUA = re.compile("[\uf020-\uf0ff]")   # symbol-font glyphs (Wingdings bullets, arrows)
_NUMERIC = re.compile(r"^[\s€$£¥%+\-–.,:/()*0-9xX~]+(bn|m|k|bn\.)?[\s%*]*$")


def _is_page_number(text: str, bbox, pno: int, page) -> bool:
    t = text.strip()
    return t.isdigit() and int(t) == pno and (bbox[1] < page.rect.height * 0.15 or
                                                bbox[3] > page.rect.height * 0.85)


def _text_blocks(page, dct: dict, pg: Page, pno: int, scale: float, taken: list[BBox], body: float,
                 deck: bool) -> None:
    """Native text -> heading / paragraph / list blocks. A line's size is its
    dominant (most characters) size, so one big highlighted word does not turn
    a sentence into a heading."""
    raw = []
    for b in dct["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            spans = [s for s in l["spans"] if s["text"].strip()
                     and not _is_page_number(s["text"], s["bbox"], pno, page)]
            if not spans:
                continue
            lb = BBox(*(v * scale for v in l["bbox"]))
            if not any(not _is_page_number(s["text"], s["bbox"], pno, page) for s in spans):
                continue
            # rebuild the box from the kept spans (a dropped page number may have widened it)
            lb = BBox(min(s["bbox"][0] for s in spans) * scale, min(s["bbox"][1] for s in spans) * scale,
                      max(s["bbox"][2] for s in spans) * scale, max(s["bbox"][3] for s in spans) * scale)
            txt = ""
            for k, sp in enumerate(spans):
                # styled runs ("a **bold** word") often lack the space at the seam
                if k and txt and not txt.endswith(" ") and not sp["text"].startswith(" ") \
                        and sp["bbox"][0] - spans[k - 1]["bbox"][2] > 0.12 * sp["size"]:
                    txt += " "
                txt += sp["text"]
            txt = " ".join(_PUA.sub("•", txt).split())
            pg.native_text_spans.append({"text": txt, "bbox": lb.as_list()})
            if _inside(lb, taken):
                continue
            weight = Counter()
            for s in spans:
                weight[round(s["size"], 1)] += len(s["text"].strip())
            size = weight.most_common(1)[0][0]
            bold = sum(len(s["text"].strip()) for s in spans if s["flags"] & 16) >= 0.6 * sum(weight.values())
            raw.append({"text": txt, "size": size, "bold": bold, "bbox": lb})
    if not raw:
        return
    # the slide title: largest text in the top band
    title_i = None
    if deck:
        # a cover page's title can sit anywhere; other slides keep theirs at the top
        band = pg.height if pno == 1 else pg.height * 0.2
        top = [i for i, r in enumerate(raw) if r["bbox"].y1 < band and not _NUMERIC.match(r["text"])
               and r["size"] >= body]
        if top:
            # the topmost of the biggest lines, plus lines of the same size directly below it
            big = max(raw[i]["size"] for i in top)
            cand = sorted((i for i in top if raw[i]["size"] >= big * 0.9), key=lambda i: raw[i]["bbox"].y0)
            title_i = {cand[0]}
            last = raw[cand[0]]["bbox"]
            for i in cand[1:]:
                bb = raw[i]["bbox"]
                if bb.y0 - last.y1 < 0.8 * bb.h and abs(raw[i]["size"] - raw[cand[0]]["size"]) < 0.5:
                    title_i.add(i)
                    last = bb
    for i, r in enumerate(raw):
        t, size = r["text"], r["size"]
        kind, level = BlockKind.PARAGRAPH, 0
        wordy = len(re.findall(r"[A-Za-z]{2,}", t)) >= 1 and not _NUMERIC.match(t)
        if deck:
            if title_i and i in title_i:
                kind, level = BlockKind.HEADING, (1 if pno == 1 else 2)
        else:
            if size >= body * 1.15 and len(t) < 150 and wordy:
                kind = BlockKind.HEADING
                level = 1 if size >= body * 1.8 else 2 if size >= body * 1.4 else 3
            elif r["bold"] and len(t) < 90 and wordy and not t.endswith((".", ",", ";")):
                kind, level = BlockKind.HEADING, 4
        blk = Block(kind, text=t, level=level, bbox=r["bbox"], page=pno, source="native-pdf",
                    meta={"size": size, "bold": r["bold"]})
        pg.blocks.append(blk)


def _reading_order(blocks: list[Block]) -> list[Block]:
    """Recursive XY-cut: split the page at the widest empty horizontal or
    vertical gap, read each part in turn. Keeps columns together."""
    items = [b for b in blocks if b.bbox]
    rest = [b for b in blocks if not b.bbox]

    def gaps(bs, axis):
        spans = sorted(((b.bbox.y0, b.bbox.y1) if axis == "y" else (b.bbox.x0, b.bbox.x1)) for b in bs)
        out, end = [], spans[0][1]
        for a, z in spans[1:]:
            if a > end:
                out.append((end, a))
            end = max(end, z)
        return out

    hs = sorted(b.bbox.h for b in items if b.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING, BlockKind.LIST_ITEM))
    lh = hs[len(hs) // 2] if hs else 30

    def cut(bs):
        if len(bs) <= 1:
            return bs
        gy, gx = gaps(bs, "y"), gaps(bs, "x")
        # a row break must be wider than the space between lines of one
        # paragraph, or it would slice straight across side-by-side columns
        big_y = [g for g in gy if g[1] - g[0] >= lh]
        gutters = [g for g in gx if g[1] - g[0] >= 0.6 * lh]
        small_y = [g for g in gy if g[1] - g[0] >= 3]
        if big_y:
            axis, gs = "y", big_y
        elif gutters:
            axis, gs = "x", gutters
        elif small_y:
            axis, gs = "y", small_y
        else:
            return sorted(bs, key=lambda b: (b.bbox.y0, b.bbox.x0))
        parts, cur = [], []
        bounds = [g[1] for g in gs]
        key = (lambda b: b.bbox.y0) if axis == "y" else (lambda b: b.bbox.x0)
        for b in sorted(bs, key=key):
            while bounds and key(b) >= bounds[0]:
                if cur:
                    parts.append(cur)
                cur = []
                bounds.pop(0)
            cur.append(b)
        if cur:
            parts.append(cur)
        if len(parts) == 1:
            return sorted(bs, key=lambda b: (b.bbox.y0, b.bbox.x0))
        return [x for p in parts for x in cut(p)]
    return cut(items) + rest


def _continues(p: Block, b: Block) -> bool:
    """b is the rest of p's sentence: p has no closing punctuation, b starts
    in lower case, same column, ordinary line spacing."""
    if p.kind != BlockKind.PARAGRAPH or b.kind != BlockKind.PARAGRAPH or p.source != b.source != "":
        return False
    if p.source != "native-pdf" or not p.bbox or not b.bbox or not b.text[:1].islower():
        return False
    if re.search(r"[.!?:;]$", p.text.strip()):
        return False
    gap = b.bbox.y0 - p.meta.get("last_y1", p.bbox.y1)
    overlap = min(p.bbox.x1, b.bbox.x1) - max(p.bbox.x0, b.bbox.x0)
    return -2 <= gap < 1.0 * max(b.bbox.h, 1) and overlap > 0.3 * min(p.bbox.w, b.bbox.w)


_INLINE_BULLET = re.compile(r"\s*[•●▪■◦]\s*")


def _merge_paragraphs(blocks: list[Block]) -> list[Block]:
    """Lines that belong together (same column, same size, normal line gap)
    become one paragraph; inline bullets become list items."""
    out: list[Block] = []
    for b in blocks:
        p = out[-1] if out else None
        if p is not None and _continues(p, b):
            # a sentence running onto the next line, even if a highlighted word changed the size
            p.text = p.text + " " + b.text
            p.meta["last_y1"] = b.bbox.y1
            p.meta["bold"] = p.meta.get("bold") and b.meta.get("bold")
            p.meta["lines"] = p.meta.get("lines", 1) + 1
            p.bbox = BBox(min(p.bbox.x0, b.bbox.x0), p.bbox.y0, max(p.bbox.x1, b.bbox.x1), b.bbox.y1)
            continue
        if (p is not None and b.kind == p.kind and b.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING)
                and p.source == b.source == "native-pdf" and p.level == b.level
                and abs(p.meta.get("size", 0) - b.meta.get("size", 0)) <= 0.15 * max(p.meta.get("size", 1), 1)
                and not (p.meta.get("bold") and not b.meta.get("bold") and p.meta.get("lines", 1) == 1
                         and not _INLINE_BULLET.match(p.text))
                and b.bbox.y0 - p.meta.get("last_y1", p.bbox.y1) < 0.9 * b.bbox.h
                and b.bbox.y0 >= p.bbox.y0
                and min(p.bbox.x1, b.bbox.x1) - max(p.bbox.x0, b.bbox.x0) > 0.3 * min(p.bbox.w, b.bbox.w)
                and not (_INLINE_BULLET.match(b.text) and b.kind == BlockKind.PARAGRAPH and p.meta.get("ends_item"))):
            sep = "" if p.text.endswith("-") and b.text[:1].islower() else " "
            p.text = (p.text[:-1] if sep == "" else p.text) + sep + b.text
            p.meta["last_y1"] = b.bbox.y1
            p.meta["bold"] = p.meta.get("bold") and b.meta.get("bold")
            p.meta["lines"] = p.meta.get("lines", 1) + 1
            p.bbox = BBox(min(p.bbox.x0, b.bbox.x0), p.bbox.y0, max(p.bbox.x1, b.bbox.x1), b.bbox.y1)
            continue
        out.append(b)
    res: list[Block] = []
    for b in out:
        if b.kind == BlockKind.PARAGRAPH and ("•" in b.text or "●" in b.text or "▪" in b.text):
            parts = [x.strip() for x in _INLINE_BULLET.split(b.text)]
            lead, items = parts[0], [x for x in parts[1:] if x]
            if lead:
                res.append(replace(b, text=lead))
            for it in items:
                res.append(replace(b, kind=BlockKind.LIST_ITEM, text=it))
            continue
        if b.kind == BlockKind.PARAGRAPH and BULLET.match(b.text):
            res.append(replace(b, kind=BlockKind.LIST_ITEM, text=BULLET.sub("", b.text)))
            continue
        if b.kind == BlockKind.PARAGRAPH and b.meta.get("bold") and len(b.text) < 90:
            res.append(replace(b, text=f"**{b.text}**"))
            continue
        res.append(b)
    return res
