"""Tables: Markdown/HTML rendering and "is this table really a flowchart?".

Table-based flowcharts come in three common forms, all handled here without a
model:
  1. arrow grids     cells that hold only an arrow (→ ↓ ⇒ ...) link their
                     neighbours; "A → B" inside one cell is split too
  2. swimlane grids  an arrow grid whose first column names the lane/role
  3. step tables     columns like Step | Action | Next / If yes / If no
Anything flow-like that these rules cannot resolve is handed to the table
agent, which asks the model.
"""
from __future__ import annotations

import html
import re
from typing import Optional

from .ir import Edge, Graph, Group, Node, Shape, Table

RIGHT = "→⟶➔➜➝➞➡▶►⇒⟹"
LEFT = "←⟵⬅◀◄⇐⟸"
DOWN = "↓⬇▼⇓"
UP = "↑⬆▲⇑"
ARROW_CHARS = RIGHT + LEFT + DOWN + UP
ASCII_ARROWS = {"->": (0, 1), "-->": (0, 1), "=>": (0, 1), "<-": (0, -1), "<--": (0, -1)}
_ARROW_SPLIT = re.compile(r"\s*(?:[" + RIGHT + r"]|-{1,2}>|=>)\s*")
DECISION_WORDS = re.compile(r"^(is|are|does|do|did|can|has|have|should|was|were|if)\b|\?\s*$", re.I)
TERMINAL_WORDS = re.compile(r"^(start|begin|end|stop|finish|done)[.!]?$", re.I)


# ------------------------------------------------------------------ rendering
def _cell_md(t: Optional[str]) -> str:
    return (t or "").replace("|", "\\|").replace("\r", "").replace("\n", "<br>").strip()


def to_markdown(t: Table) -> str:
    """GFM pipe table; falls back to HTML when cells are merged, because pipe
    tables cannot express row/col spans and flattening them loses meaning."""
    if not t.rows:
        return ""
    if t.has_merges:
        return to_html(t)
    ncols = max(len(r) for r in t.rows)
    rows = [[_cell_md(c) for c in r] + [""] * (ncols - len(r)) for r in t.rows]
    hdr = rows[0] if t.header_rows >= 1 else [""] * ncols
    body = rows[1:] if t.header_rows >= 1 else rows
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * ncols]
    out += ["| " + " | ".join(r) + " |" for r in body]
    md = "\n".join(out)
    return (f"**{t.caption}**\n\n" if t.caption else "") + md


def to_html(t: Table) -> str:
    out = ["<table>"]
    if t.caption:
        out.append(f"  <caption>{html.escape(t.caption)}</caption>")
    for r, row in enumerate(t.rows):
        out.append("  <tr>")
        tag = "th" if r < t.header_rows else "td"
        for c, cell in enumerate(row):
            if cell is None:
                continue  # covered by a merge
            rs, cs = t.spans.get((r, c), (1, 1))
            attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            txt = html.escape(cell).replace("\n", "<br>")
            out.append(f"    <{tag}{attrs}>{txt}</{tag}>")
        out.append("  </tr>")
    out.append("</table>")
    return "\n".join(out)


def expand(t: Table) -> list[list[str]]:
    """Grid where merged cells repeat the anchor text (for analysis only)."""
    ncols = max((len(r) for r in t.rows), default=0)
    grid = [[(c or "") for c in r] + [""] * (ncols - len(r)) for r in t.rows]
    for (r, c), (rs, cs) in t.spans.items():
        for rr in range(r, min(r + rs, len(grid))):
            for cc in range(c, min(c + cs, ncols)):
                if (rr, cc) != (r, c):
                    grid[rr][cc] = "\x00" + str(r) + "," + str(c)  # pointer to anchor
    return grid


# ------------------------------------------------------------ flow detection
def _arrow_dir(cell: str) -> Optional[tuple[int, int, str]]:
    """If the cell is (mostly) an arrow, return (dr, dc, leftover label)."""
    s = cell.strip()
    if not s:
        return None
    for a, d in ASCII_ARROWS.items():
        if s == a:
            return (*d, "")
    arrows = [ch for ch in s if ch in ARROW_CHARS]
    if not arrows:
        return None
    rest = "".join(ch for ch in s if ch not in ARROW_CHARS).strip(" :-")
    if len(rest) > 20:          # a sentence that happens to contain an arrow
        return None
    ch = arrows[0]
    if ch in RIGHT:
        return 0, 1, rest
    if ch in LEFT:
        return 0, -1, rest
    if ch in DOWN:
        return 1, 0, rest
    return -1, 0, rest


def _step_columns(header: list[str]) -> Optional[dict]:
    h = [x.strip().lower() for x in header]
    def find(*keys):
        return next((i for i, x in enumerate(h) if any(k in x for k in keys)), None)
    step = find("step", "#", "no.", "id")
    nxt = find("next", "go to", "goto", "then")
    yes = find("if yes", "yes", "true", "pass")
    no = find("if no", "no ", "false", "fail")
    if no is not None and no == step:
        no = None
    if step is None or (nxt is None and yes is None):
        return None
    desc = next((i for i in range(len(h)) if i not in {step, nxt, yes, no}), None)
    return {"step": step, "next": nxt, "yes": yes, "no": no, "desc": desc}


def flow_score(t: Table) -> float:
    """0..1 how much this table looks like a drawn flow rather than data."""
    grid = expand(t)
    cells = [c for row in grid for c in row if c and not c.startswith("\x00")]
    if not cells:
        return 0.0
    arrow_cells = sum(1 for c in cells if _arrow_dir(c))
    inline = sum(1 for c in cells if _ARROW_SPLIT.search(c) and not _arrow_dir(c))
    score = min(1.0, (arrow_cells * 2 + inline) / max(len(cells), 1) * 2)
    if t.rows and _step_columns([c or "" for c in t.rows[0]]):
        score = max(score, 0.8)
    return score


def _guess_shape(label: str) -> Shape:
    if TERMINAL_WORDS.match(label.strip()):
        return Shape.TERMINATOR
    if DECISION_WORDS.search(label.strip()):
        return Shape.DECISION
    return Shape.PROCESS


def table_to_graph(t: Table) -> Optional[Graph]:
    """Deterministic conversion. Returns None when the table is not a flow or
    the rules cannot work it out (the agent then asks the model)."""
    if t.rows:
        cols = _step_columns([c or "" for c in t.rows[0]])
        if cols:
            g = _from_step_table(t, cols)
            if g and g.edges:
                return g
    grid = expand(t)
    if not grid or flow_score(t) < 0.15:
        return None
    nrows, ncols = len(grid), len(grid[0])
    # a first row holding arrows is part of the flow, not a header
    hdr = 0 if any(_arrow_dir(x) for x in grid[0]) else t.header_rows
    g = Graph(kind="flowchart", notes=["converted from a table-based flowchart"])
    cell_node: dict[tuple[int, int], str] = {}
    chains: dict[tuple[int, int], tuple[str, str]] = {}   # cell -> (first node, last node)

    # lanes: first column holds short names (blank = same lane as above) and the rest holds the flow
    first_col = [grid[r][0] for r in range(hdr, nrows)]
    named = [x for x in first_col if x and not x.startswith("\x00")]
    lane_mode = (ncols >= 3 and len(named) >= 2 and len(set(named)) == len(named)
                 and all(not _arrow_dir(x) and len(x) < 40 for x in named)
                 and any(_arrow_dir(grid[r][c]) for r in range(hdr, nrows) for c in range(1, ncols)))
    start_col = 1 if lane_mode else 0
    lane_of: dict[int, str] = {}
    if lane_mode:
        cur = None
        for r in range(hdr, nrows):
            v = grid[r][0]
            if v and not v.startswith("\x00"):
                cur = f"lane{r}"
                g.groups.append(Group(id=cur, label=v))
            lane_of[r] = cur
        g.kind = "swimlane"

    counter = 0
    for r in range(hdr, nrows):
        for c in range(start_col, ncols):
            cell = grid[r][c]
            if not cell or cell.startswith("\x00") or _arrow_dir(cell):
                continue
            parts = [p for p in _ARROW_SPLIT.split(cell) if p.strip()]
            ids = []
            for p in parts:
                counter += 1
                nid = f"t{counter}"
                g.nodes.append(Node(nid, p.strip(), _guess_shape(p), group=lane_of.get(r)))
                ids.append(nid)
            for a, b in zip(ids, ids[1:]):
                g.edges.append(Edge(a, b))
            if ids:
                cell_node[(r, c)] = ids[0]
                chains[(r, c)] = (ids[0], ids[-1])

    def anchor(r: int, c: int) -> tuple[int, int]:
        v = grid[r][c]
        if v.startswith("\x00"):
            rr, cc = v[1:].split(",")
            return int(rr), int(cc)
        return r, c

    def walk(r: int, c: int, dr: int, dc: int) -> Optional[tuple[int, int]]:
        r, c = r + dr, c + dc
        while 0 <= r < nrows and 0 <= c < ncols:
            a = anchor(r, c)
            if a in chains:
                return a
            if grid[a[0]][a[1]].strip() and not _arrow_dir(grid[a[0]][a[1]]):
                return None
            r, c = r + dr, c + dc
        return None

    for r in range(nrows):
        for c in range(ncols):
            d = _arrow_dir(grid[r][c]) if not grid[r][c].startswith("\x00") else None
            if not d:
                continue
            dr, dc, lab = d
            src = walk(r, c, -dr, -dc)
            tgt = walk(r, c, dr, dc)
            if src and tgt and src != tgt:
                g.edges.append(Edge(chains[src][1], chains[tgt][0], label=lab))

    if len(g.edges) == 0:
        return None
    # tidy: header row in non-lane mode is usually column titles, not steps
    used = {e.source for e in g.edges} | {e.target for e in g.edges}
    g.nodes = [n for n in g.nodes if n.id in used or lane_mode]
    horiz = sum(1 for row in grid for x in row if (d := _arrow_dir(x)) and d[1] != 0)
    vert = sum(1 for row in grid for x in row if (d := _arrow_dir(x)) and d[0] != 0)
    g.direction = "LR" if horiz >= vert else "TD"
    return g


def _ref(text: str, ids: set[str]) -> list[str]:
    out = []
    for tok in re.findall(r"[A-Za-z]?\d+(?:\.\d+)*[A-Za-z]?", text or ""):
        if tok in ids:
            out.append(tok)
    if not out and (text or "").strip().lower() in {"end", "stop", "finish", "done"}:
        out.append("__END__")
    return out


def _from_step_table(t: Table, cols: dict) -> Optional[Graph]:
    grid = expand(t)
    rows = grid[t.header_rows:]
    g = Graph(kind="flowchart", notes=["converted from a step table"])
    ids = {}
    for row in rows:
        sid = row[cols["step"]].strip().rstrip(".")
        if not sid:
            continue
        ids[sid] = row
    if len(ids) < 2:
        return None
    idset = set(ids)
    need_end = False
    for sid, row in ids.items():
        label = row[cols["desc"]].strip() if cols["desc"] is not None else sid
        shape = Shape.DECISION if (cols["yes"] is not None and row[cols["yes"]].strip()) else _guess_shape(label)
        g.nodes.append(Node(f"s_{sid}", f"{sid}. {label}" if label != sid else sid, shape))
    for sid, row in ids.items():
        for key, lab in (("next", ""), ("yes", "Yes"), ("no", "No")):
            ci = cols[key]
            if ci is None:
                continue
            for target in _ref(row[ci], idset):
                if target == "__END__":
                    need_end = True
                    g.edges.append(Edge(f"s_{sid}", "s_END", lab))
                else:
                    g.edges.append(Edge(f"s_{sid}", f"s_{target}", lab))
    if need_end:
        g.nodes.append(Node("s_END", "End", Shape.TERMINATOR))
    return g
