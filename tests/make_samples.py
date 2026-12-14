"""Generate small sample documents covering each input type."""
from __future__ import annotations

import sys
from pathlib import Path

import docx
import pymupdf
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.util import Inches, Pt


def _arrow(connector) -> None:
    ln = connector.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")


def make_pptx(path: Path) -> None:
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[5])  # title only
    s.shapes.title.text = "Order Handling Flow"
    S = s.shapes

    def box(kind, x, y, text, w=1.8, h=0.7):
        sh = S.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.text_frame.text = text
        return sh
    start = box(MSO_SHAPE.FLOWCHART_TERMINATOR, 4, 1.4, "Start")
    recv = box(MSO_SHAPE.FLOWCHART_DATA, 4, 2.4, "Receive order")
    ok = box(MSO_SHAPE.FLOWCHART_DECISION, 4, 3.4, "In stock?", h=0.9)
    db = box(MSO_SHAPE.FLOWCHART_MAGNETIC_DISK, 7, 3.5, "Inventory DB")
    ship = box(MSO_SHAPE.FLOWCHART_PROCESS, 4, 4.8, "Ship order")
    inv = box(MSO_SHAPE.FLOWCHART_DOCUMENT, 1, 3.5, "Backorder notice")
    end = box(MSO_SHAPE.FLOWCHART_TERMINATOR, 4, 6.0, "End")

    def link(a, b, ai, bi):
        c = S.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
        c.begin_connect(a, ai)
        c.end_connect(b, bi)
        _arrow(c)
        return c
    link(start, recv, 2, 0)
    link(recv, ok, 2, 0)
    link(ok, ship, 2, 0)          # Yes (down)
    link(ok, inv, 1, 3)           # No (left)
    c = link(ok, db, 3, 1)        # lookup (right), dashed
    c.line.dash_style = 4
    link(ship, end, 2, 0)
    lab = S.add_textbox(Inches(5.0), Inches(4.25), Inches(0.6), Inches(0.3))
    lab.text_frame.text = "Yes"
    lab2 = S.add_textbox(Inches(3.0), Inches(3.55), Inches(0.5), Inches(0.3))
    lab2.text_frame.text = "No"

    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Release Process"
    for i, t in enumerate(["Plan", "Build", "Test", "Release"]):
        sh = s2.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(0.5 + i * 2.2), Inches(3), Inches(2.2), Inches(1))
        sh.text_frame.text = t
    tb = s2.shapes.add_table(3, 3, Inches(1), Inches(4.8), Inches(6), Inches(1.2)).table
    for r, row in enumerate([["Phase", "Owner", "Days"], ["Build", "Dev", "5"], ["Test", "QA", "3"]]):
        for c, v in enumerate(row):
            tb.cell(r, c).text = v
    prs.save(path)


def make_docx(path: Path) -> None:
    d = docx.Document()
    d.add_heading("Maintenance Procedure", 0)
    d.add_heading("Overview", 1)
    d.add_paragraph("This procedure describes the monthly pump inspection.")
    d.add_paragraph("Isolate the pump", style="List Bullet")
    d.add_paragraph("Check the seals", style="List Bullet")
    d.add_heading("Schedule", 1)
    t = d.add_table(rows=3, cols=3)
    t.style = "Table Grid"
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(0, 2).text = "Area", "Item", "Interval"
    a = t.cell(1, 0).merge(t.cell(2, 0))
    a.text = "Pumps"
    t.cell(1, 1).text, t.cell(1, 2).text = "Seals", "Monthly"
    t.cell(2, 1).text, t.cell(2, 2).text = "Bearings", "Quarterly"
    d.add_heading("Decision steps", 1)
    st = d.add_table(rows=5, cols=4)
    st.style = "Table Grid"
    rows = [["Step", "Action", "If yes", "If no"],
            ["1", "Is the pump running?", "2", "3"],
            ["2", "Stop the pump", "", ""],
            ["3", "Is it locked out?", "4", "End"],
            ["4", "Inspect seals", "", ""]]
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            st.cell(r, c).text = v
    d.add_heading("Approval path", 1)
    at = d.add_table(rows=3, cols=4)
    at.style = "Table Grid"
    grid = [["Technician", "Draft report", "→", "Submit"],
            ["", "", "", "↓"],
            ["Manager", "Archive", "←", "Approve?"]]
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            at.cell(r, c).text = v
    d.add_paragraph("")
    d.save(path)


def make_native_pdf(path: Path) -> None:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 80), "Quarterly Report", fontsize=22)
    p.insert_text((72, 120), "Sales grew in all regions this quarter, led by the north.", fontsize=11)
    # table with ruling lines
    x0, y0, cw, rh = 72, 150, 120, 22
    data = [["Region", "Q1", "Q2"], ["North", "10", "14"], ["South", "8", "9"]]
    for r, row in enumerate(data):
        for c, v in enumerate(row):
            p.insert_text((x0 + c * cw + 4, y0 + r * rh + 15), v, fontsize=10)
    for r in range(len(data) + 1):
        p.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
    for c in range(4):
        p.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
    # vector flowchart
    boxes = [(200, 300, "Collect"), (200, 380, "Validate"), (200, 460, "Store")]
    for x, y, t in boxes:
        p.draw_rect(pymupdf.Rect(x, y, x + 140, y + 40))
        p.insert_text((x + 30, y + 25), t, fontsize=11)
    for (x, y, _), (_, y2, _) in zip(boxes, boxes[1:]):
        p.draw_line((x + 70, y + 40), (x + 70, y2))
        p.draw_polyline([(x + 65, y2 - 6), (x + 70, y2), (x + 75, y2 - 6)])
    doc.save(path)


def make_scanned_pdf(path: Path, native_pdf: Path) -> None:
    src = pymupdf.open(native_pdf)
    pix = src[0].get_pixmap(dpi=150)
    out = pymupdf.open()
    pg = out.new_page(width=src[0].rect.width, height=src[0].rect.height)
    pg.insert_image(pg.rect, stream=pix.tobytes("png"))
    out.save(path)


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    d.mkdir(parents=True, exist_ok=True)
    make_pptx(d / "flow.pptx")
    make_docx(d / "procedure.docx")
    make_native_pdf(d / "native.pdf")
    make_scanned_pdf(d / "scanned.pdf", d / "native.pdf")
    print("samples in", d)
