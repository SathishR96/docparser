"""Graph -> Mermaid, with shape fidelity, plus a linter the critic uses as a tool.

Shape syntax modes
------------------
classic : only the classic bracket syntax (`A{"x"}`), renders everywhere
          (older GitHub/GitLab, VS Code, Obsidian). Shapes it cannot draw fall
          back to the nearest one and keep a `%% shape:` comment.
v11     : Mermaid >= 11.3 `A@{ shape: doc, label: "x" }` for every node.
auto    : classic where it is exact, v11 only for shapes classic cannot draw
          (document, delay, manual input, multi-document, ...). Default.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .ir import Edge, Graph, LineStyle, Shape

# shape -> (classic open, classic close, exact?) ; v11 name
CLASSIC: dict[Shape, tuple[str, str, bool]] = {
    Shape.PROCESS: ("[", "]", True),
    Shape.ROUNDED: ("(", ")", True),
    Shape.TERMINATOR: ("([", "])", True),
    Shape.DECISION: ("{", "}", True),
    Shape.IO: ("[/", "/]", True),
    Shape.IO_ALT: ("[\\", "\\]", True),
    Shape.SUBROUTINE: ("[[", "]]", True),
    Shape.DATABASE: ("[(", ")]", True),
    Shape.CIRCLE: ("((", "))", True),
    Shape.DOUBLE_CIRCLE: ("(((", ")))", True),
    Shape.HEXAGON: ("{{", "}}", True),
    Shape.MANUAL_OPERATION: ("[\\", "/]", True),
    Shape.TRAPEZOID_ALT: ("[/", "\\]", True),
    Shape.FLAG: (">", "]", True),
    Shape.DOCUMENT: ("[", "]", False),
    Shape.MULTI_DOCUMENT: ("[", "]", False),
    Shape.MANUAL_INPUT: ("[/", "/]", False),
    Shape.DELAY: ("(", ")", False),
    Shape.OFF_PAGE: (">", "]", False),
    Shape.STORED_DATA: ("[(", ")]", False),
    Shape.CLOUD: ("(", ")", False),
    Shape.NOTE: ("[", "]", False),
    Shape.TEXT: ("[", "]", False),
    Shape.UNKNOWN: ("[", "]", False),
}

V11: dict[Shape, str] = {
    Shape.PROCESS: "rect", Shape.ROUNDED: "rounded", Shape.TERMINATOR: "stadium",
    Shape.DECISION: "diam", Shape.IO: "lean-r", Shape.IO_ALT: "lean-l",
    Shape.SUBROUTINE: "fr-rect", Shape.DATABASE: "cyl", Shape.CIRCLE: "circle",
    Shape.DOUBLE_CIRCLE: "dbl-circ", Shape.HEXAGON: "hex", Shape.MANUAL_OPERATION: "trap-t",
    Shape.TRAPEZOID_ALT: "trap-b", Shape.FLAG: "flag", Shape.DOCUMENT: "doc",
    Shape.MULTI_DOCUMENT: "docs", Shape.MANUAL_INPUT: "sl-rect", Shape.DELAY: "delay",
    Shape.OFF_PAGE: "odd", Shape.STORED_DATA: "bow-rect", Shape.CLOUD: "rounded",
    Shape.NOTE: "brace", Shape.TEXT: "text", Shape.UNKNOWN: "rect",
}

_ID_RE = re.compile(r"[^A-Za-z0-9_]")


def safe_id(raw: str) -> str:
    s = _ID_RE.sub("_", raw.strip()) or "n"
    if s[0].isdigit():
        s = "n" + s
    # words Mermaid treats as keywords
    if s.lower() in {"end", "graph", "subgraph", "flowchart", "style", "class", "click", "default"}:
        s = s + "_"
    return s


def escape_label(text: str) -> str:
    t = (text or "").replace('"', "#quot;").replace("\r", "")
    t = "<br/>".join(line.strip() for line in t.split("\n") if line.strip())
    return t or " "


def _node_line(nid: str, label: str, shape: Shape, mode: str) -> str:
    lab = escape_label(label)
    o, c, exact = CLASSIC.get(shape, CLASSIC[Shape.UNKNOWN])
    if mode == "v11" or (mode == "auto" and not exact):
        return f'{nid}@{{ shape: {V11.get(shape, "rect")}, label: "{lab}" }}'
    line = f'{nid}{o}"{lab}"{c}'
    if not exact:
        line += f"  %% shape: {shape.value}"
    return line


def _edge_op(e: Edge) -> str:
    if e.style == LineStyle.DOTTED:
        body = "-.-"
        head = ".->"
    elif e.style == LineStyle.THICK:
        body = "==="
        head = "==>"
    else:
        body = "---"
        head = "-->"
    if not e.arrow_end and not e.arrow_start:
        return body
    if e.arrow_start and e.arrow_end:
        return "<" + head
    if e.arrow_start:          # arrow only at the start: flip direction in caller
        return head
    return head


def to_mermaid(g: Graph, shape_mode: str = "auto") -> str:
    ids = {n.id: safe_id(n.id) for n in g.nodes}
    # keep ids unique after sanitising
    seen: dict[str, int] = {}
    for k, v in list(ids.items()):
        if v in seen:
            seen[v] += 1
            ids[k] = f"{v}_{seen[v]}"
        else:
            seen[v] = 0

    out = [f"flowchart {g.direction}"]
    if g.title:
        out.insert(0, f"---\ntitle: {escape_label(g.title)}\n---")

    by_group: dict[str | None, list] = {}
    for n in g.nodes:
        by_group.setdefault(n.group if any(gr.id == n.group for gr in g.groups) else None, []).append(n)

    def emit_group(gid: str | None, indent: str) -> None:
        for n in by_group.get(gid, []):
            out.append(indent + _node_line(ids[n.id], n.label, n.shape, shape_mode))
        for gr in [x for x in g.groups if x.parent == gid]:
            out.append(f'{indent}subgraph {safe_id(gr.id)}["{escape_label(gr.label or gr.id)}"]')
            emit_group(gr.id, indent + "    ")
            out.append(indent + "end")

    emit_group(None, "    ")

    for e in g.edges:
        s, t = ids.get(e.source, safe_id(e.source)), ids.get(e.target, safe_id(e.target))
        if e.arrow_start and not e.arrow_end:
            s, t = t, s
        op = _edge_op(e)
        if e.label:
            out.append(f'    {s} {op}|"{escape_label(e.label)}"| {t}')
        else:
            out.append(f"    {s} {op} {t}")
    return "\n".join(out)


# --------------------------------------------------------------------- linting
def lint(g: Graph) -> list[dict]:
    """Structural checks a human reviewer would do before trusting a diagram.
    Returns [{"severity": error|warning|info, "message": str}]."""
    issues: list[dict] = []

    def add(sev: str, msg: str) -> None:
        issues.append({"severity": sev, "message": msg})

    ids = [n.id for n in g.nodes]
    if not g.nodes:
        add("error", "diagram has no nodes")
        return issues
    dup = {i for i in ids if ids.count(i) > 1}
    for d in sorted(dup):
        add("error", f"duplicate node id '{d}'")
    idset = set(ids)
    for e in g.edges:
        for end in (e.source, e.target):
            if end not in idset:
                add("error", f"edge {e.source}->{e.target} refers to unknown node '{end}'")
        if e.source == e.target:
            add("warning", f"self-loop on '{e.source}': check the arrow really returns to the same box")
    connected = {e.source for e in g.edges} | {e.target for e in g.edges}
    for n in g.nodes:
        if not n.label.strip() and n.shape not in (Shape.CIRCLE, Shape.DOUBLE_CIRCLE):
            add("warning", f"node '{n.id}' has an empty label")
        if g.edges and n.id not in connected and n.shape not in (Shape.NOTE, Shape.TEXT):
            add("warning", f"node '{n.id}' ('{n.label[:40]}') is not connected to anything")
        if n.shape == Shape.DECISION:
            outs = [e for e in g.edges if e.source == n.id]
            if len(outs) < 2:
                add("warning", f"decision '{n.id}' ('{n.label[:40]}') has {len(outs)} outgoing branch(es); "
                               "decisions normally have at least 2")
            elif not any(e.label for e in outs):
                add("info", f"decision '{n.id}' branches have no labels (Yes/No?)")
    if g.kind == "flowchart" and g.edges:
        indeg = {i: 0 for i in idset}
        for e in g.edges:
            if e.target in indeg:
                indeg[e.target] += 1
        if not any(v == 0 for k, v in indeg.items() if k in connected):
            add("info", "no entry node (every node has an incoming edge): check for a missed start")
    for n in g.nodes:
        if n.group and not any(gr.id == n.group for gr in g.groups):
            add("warning", f"node '{n.id}' is in unknown group '{n.group}'")
    return issues


def validate_with_mmdc(code: str, timeout: int = 60) -> tuple[bool, str]:
    """Parse/render with mermaid-cli if it is installed. Returns (ok, message)."""
    exe = shutil.which("mmdc")
    if not exe:
        return True, "mmdc not installed; syntax check skipped"
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td, "d.mmd"), Path(td, "d.svg")
        src.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([exe, "-i", str(src), "-o", str(dst), "-q"], capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "mmdc timed out"
        return r.returncode == 0, (r.stderr or r.stdout).strip()[-800:]


def render_png(code: str, out_path: str, timeout: int = 60) -> str | None:
    """Render Mermaid to PNG with mmdc (so the critic can compare pictures).
    Returns the path, or None when mmdc is unavailable or fails."""
    exe = shutil.which("mmdc")
    if not exe:
        return None
    with tempfile.TemporaryDirectory() as td:
        src = Path(td, "d.mmd")
        src.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([exe, "-i", str(src), "-o", out_path, "-b", "white", "-q"],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    return out_path if r.returncode == 0 and Path(out_path).exists() else None


def describe(g: Graph) -> str:
    """Plain-language listing of a graph, used in critic prompts."""
    lines = [f"direction: {g.direction}"]
    for n in g.nodes:
        grp = f" in group '{n.group}'" if n.group else ""
        lines.append(f"- node {n.id}: shape={n.shape.value} label=\"{n.label}\"{grp}")
    for e in g.edges:
        lab = f' label="{e.label}"' if e.label else ""
        arrow = "<->" if e.arrow_start and e.arrow_end else ("--" if not e.arrow_end else "->")
        lines.append(f"- edge {e.source} {arrow} {e.target}{lab} style={e.style.value}")
    for gr in g.groups:
        lines.append(f"- group {gr.id}: \"{gr.label}\"")
    return "\n".join(lines)
