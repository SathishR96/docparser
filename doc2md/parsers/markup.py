"""Table markup -> Table: LaTeX tabular (Nemotron Parse), HTML and Markdown."""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import Optional

from ..ir import Table

_WRAP = {"textbf": "**", "textstrong": "**", "textit": "*", "textem": "*", "emph": "*"}
_CHARS = {"textbackslash": "\\", "textasciitilde": "~", "textasciicircum": "^", "textless": "<",
          "textgreater": ">"}


def _arg(s: str, i: int) -> tuple[str, int]:
    """The {braced} argument at s[i]; returns (content, position after it)."""
    if i >= len(s) or s[i] != "{":
        raise ValueError("expected {")
    depth, j = 1, i + 1
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def _split(s: str, sep: str) -> list[str]:
    parts, depth, start, i = [], 0, 0, 0
    while i < len(s):
        if depth == 0 and s.startswith(sep, i):
            parts.append(s[start:i])
            i += len(sep)
            start = i
        elif s[i] == "\\":
            i += 2
        else:
            depth += (s[i] == "{") - (s[i] == "}")
            i += 1
    parts.append(s[start:])
    return parts


def latex_text(s: str) -> str:
    """Inline LaTeX of a cell -> Markdown. Formulas ($...$) are left alone."""
    out, i = "", 0
    while i < len(s):
        if s[i] == "$":
            j = s.find("$", i + 1)
            if j > 0:
                out, i = out + s[i:j + 1], j + 1
                continue
        if s[i] == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if not m:                                   # \% \& \_ \$ \#, or a line break
                nxt = s[i + 1:i + 2]
                out, i = out + ("<br>" if nxt == "\\" else nxt), i + 2
                continue
            cmd, j = m.group(1), i + m.end()
            if j < len(s) and s[j] == "{":
                try:
                    body, k = _arg(s, j)
                except ValueError:
                    out, i = out + s[i:j], j
                    continue
                inner = latex_text(body)
                if cmd in _CHARS:
                    inner = _CHARS[cmd] + inner
                elif cmd in _WRAP and inner.strip():
                    inner = _WRAP[cmd] + inner.strip() + _WRAP[cmd]
                elif cmd in ("textsuperscript", "textsubscript"):
                    tag = "sup" if "super" in cmd else "sub"
                    inner = f"<{tag}>{inner}</{tag}>"
                out, i = out + inner, k
                continue
            out, i = out + _CHARS.get(cmd, "" if cmd in ("hline", "centering") else s[i:j]), j
            continue
        if s[i] not in "{}":
            out += s[i]
        i += 1
    return " ".join(out.replace("\n", " ").split())


def _latex_cell(s: str) -> tuple[int, int, str, bool]:
    s, rs, cs, head = s.strip(), 1, 1, False
    while True:
        m = re.match(r"\\(multicolumn|multirow|thead|makecell)\*?(\[[^\]]*\])?(?=\{)", s)
        if not m:
            break
        cmd, i = m.group(1), m.end()
        if cmd in ("multicolumn", "multirow"):
            n, i = _arg(s, i)
            _, i = _arg(s, i)
            n = abs(int(re.sub(r"\D", "", n) or 1))
            if cmd == "multicolumn":
                cs = n
            else:
                rs = n
        else:
            head = head or cmd == "thead"
        body, i = _arg(s, i)
        s = (body + s[i:]).strip()
    return max(1, rs), max(1, cs), latex_text(s), head


def _grid(cells: list[list[tuple[int, int, str, bool]]], placeholders: bool) -> Optional[Table]:
    """Rows of (rowspan, colspan, text, is_header) -> Table. With placeholders
    (LaTeX) a cell covered from above is still written out, empty; in HTML it
    is simply absent."""
    cover: dict[tuple[int, int], bool] = {}
    vals: dict[tuple[int, int], str] = {}
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    heads: list[bool] = []
    n = len(cells)
    for r, row in enumerate(cells):
        c = 0
        for rs, cs, text, _ in row:
            if placeholders and (r, c) in cover and not text:
                c += cs
                continue
            while (r, c) in cover:
                c += 1
            rs = min(rs, n - r)
            vals[(r, c)] = text
            if rs > 1 or cs > 1:
                spans[(r, c)] = (rs, cs)
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    cover[(rr, cc)] = True
            c += cs
        heads.append(bool(row) and all(h for *_, h in row))
    if not vals:
        return None
    w = max(c for _, c in cover) + 1
    rows = [[vals.get((r, c), None if (r, c) in cover else "") for c in range(w)] for r in range(n)]
    hr = 0
    while hr < n and heads[hr]:
        hr += 1
    return Table(rows=rows, header_rows=max(1, min(hr, n - 1)) if n > 1 else 1, spans=spans)


def parse_latex(s: str) -> Optional[Table]:
    m = re.search(r"\\begin\{tabular\}", s)
    if not m:
        return None
    _, i = _arg(s, m.end())
    end = s.rfind(r"\end{tabular}")
    body = s[i:end if end > i else len(s)]
    body = re.sub(r"\\(hline|toprule|midrule|bottomrule)\b|\\(cline|cmidrule)(\([^)]*\))?\{[^}]*\}", "", body)
    rows = [x for x in _split(body, r"\\")]
    if rows and not rows[-1].strip():
        rows.pop()
    cells = [[_latex_cell(c) for c in _split(r, "&")] for r in rows if r.strip()]
    return _grid(cells, placeholders=True)


class _HTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list] = []
        self.cell: Optional[list] = None
        self.done = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.done:
            return
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            num = lambda k: max(1, int(re.sub(r"\D", "", a.get(k) or "") or 1))  # noqa: E731
            self.cell = [num("rowspan"), num("colspan"), "", tag == "th"]
            self.rows[-1].append(self.cell)
        elif tag == "br" and self.cell is not None:
            self.cell[2] += "<br>"

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.cell = None
        elif tag == "table":
            self.done = True

    def handle_data(self, data):
        if self.cell is not None and not self.done:
            self.cell[2] += data


def parse_html(s: str) -> Optional[Table]:
    i = s.lower().find("<table")
    if i < 0:
        return None
    p = _HTML()
    p.feed(s[i:])
    cells = [[(rs, cs, " ".join(t.split()), h) for rs, cs, t, h in row] for row in p.rows if row]
    return _grid(cells, placeholders=False)


def parse_markdown(s: str) -> list[Table]:
    out, cur = [], []
    for line in s.splitlines() + [""]:
        t = line.strip()
        if t.startswith("|") and t.count("|") >= 2:
            cur.append([html.unescape(c.strip()).replace(r"\|", "|")
                        for c in re.split(r"(?<!\\)\|", t.strip("|"))])
            continue
        if len(cur) >= 2 and all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cur[1]):
            w = max(map(len, cur))
            out.append(Table(rows=[r + [""] * (w - len(r)) for r in [cur[0]] + cur[2:]], header_rows=1))
        cur = []
    return out


def parse_table(s: str) -> Optional[Table]:
    """Whatever notation the parser used; None when there is no table in it."""
    for fn in (parse_latex, parse_html):
        try:
            t = fn(s)
        except (ValueError, IndexError):
            t = None
        if t and t.rows:
            return t
    md = parse_markdown(s)
    return md[0] if md else None
