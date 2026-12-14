"""End-to-end tests with a scripted mock model (no network, no GPU).

  python tests/make_samples.py samples
  python -m pytest tests -q        (or: python tests/test_pipeline.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from doc2md import convert, load_config  # noqa: E402
from doc2md.models import MockVLM  # noqa: E402

SAMPLES = ROOT / "samples"
OUT = ROOT / "out_test"


def scripted():
    """A fake model that answers like a (slightly fallible) VLM would."""
    state = {"critic": 0}

    def respond(prompt: str, n_images: int) -> str:
        task = prompt.split("\n", 1)[0]
        if task == "TASK: LAYOUT":
            return json.dumps({"regions": [
                {"type": "title", "bbox": [50, 40, 500, 90], "reading_order": 1, "level": 1},
                {"type": "paragraph", "bbox": [50, 100, 700, 130], "reading_order": 2},
                {"type": "table", "bbox": [50, 140, 450, 230], "reading_order": 3},
                {"type": "flowchart", "bbox": [180, 280, 400, 560], "reading_order": 4},
                {"type": "header_footer", "bbox": [50, 760, 300, 790], "reading_order": 5},
            ]})
        if task == "TASK: ORIENTATION":
            return '{"rotation": 0}'
        if task == "TASK: CLASSIFY":
            return '{"kind": "flowchart", "reason": "boxes and arrows"}'
        if task == "TASK: OCR":
            if "region_title" in str(prompt):
                return '{"markdown": "# Quarterly Report"}'
            return '{"markdown": "Quarterly Report"}' if state.get("ocr", 0) == 0 and not state.update(ocr=1) \
                else '{"markdown": "Sales grew in all regions this quarter, led by the north."}'
        if task == "TASK: TABLE":
            return json.dumps({"header_rows": 1, "rows": [["Region", "Q1", "Q2"], ["North", "10", "14"],
                                                          ["South", "8", "9"]], "merges": [], "is_flow": False})
        if task == "TASK: CRITIC_TABLE":
            return '{"verdict": "pass", "issues": []}'
        if task == "TASK: DIAGRAM_NODES":
            return json.dumps({"direction": "TD", "nodes": [
                {"id": "n1", "label": "Colect", "shape": "process", "bbox": [10, 10, 200, 60]},
                {"id": "n2", "label": "Validate", "shape": "process", "bbox": [10, 110, 200, 160]},
                {"id": "n3", "label": "Store", "shape": "process", "bbox": [10, 210, 200, 260]}]})
        if task == "TASK: DIAGRAM_EDGES":
            # first draft misses an arrow; the critic should catch it
            return '```json\n{"edges": [{"source": "n1", "target": "n2"},]}\n```'
        if task == "TASK: CRITIC_DIAGRAM":
            state["critic"] += 1
            if state["critic"] % 2 == 1:
                return json.dumps({"verdict": "fail", "score": 6, "issues": [
                    {"type": "missing_edge", "detail": "arrow from Validate to Store is missing"}],
                    "zoom": [[10, 100, 200, 270]]})
            return '{"verdict": "pass", "score": 9, "issues": []}'
        if task == "TASK: REFINE_DIAGRAM":
            return json.dumps({"direction": "TD", "nodes": [
                {"id": "n1", "label": "Collect", "shape": "process"},
                {"id": "n2", "label": "Validate", "shape": "process"},
                {"id": "n3", "label": "Store", "shape": "database"}],
                "edges": [{"source": "n1", "target": "n2"}, {"source": "n2", "target": "n3"}]})
        if task == "TASK: DESCRIBE_IMAGE":
            return '{"alt": "a photo", "text": ""}'
        return "{}"
    return respond


def _cfg():
    return load_config(None, {"model": {"backend": "mock", "cache_dir": None}, "workers": 1, "region_workers": 1,
                              "render_office_pages": False, "render_for_critic": False})


def test_pptx_native_shapes():
    r = convert(str(SAMPLES / "flow.pptx"), str(OUT), _cfg(), vlm=MockVLM())
    md = Path(r["output"]).read_text(encoding="utf-8")
    assert r["model_calls"] == 0
    assert 'flowchart TD' in md
    assert '(["Start"])' in md and '{"In stock?"}' in md and '[/"Receive order"/]' in md
    assert '[("Inventory DB")]' in md and "shape: doc" in md
    assert '-->|"Yes"|' in md and '-->|"No"|' in md and ".->" in md
    assert '>"Plan"]' in md and "n3 --> n4" in md


def test_docx_tables_and_flow_tables():
    r = convert(str(SAMPLES / "procedure.docx"), str(OUT), _cfg(), vlm=MockVLM())
    md = Path(r["output"]).read_text(encoding="utf-8")
    assert md.startswith("# Maintenance Procedure") and "\n## Overview" in md
    assert 'rowspan="2"' in md
    assert '-->|"No"| s_END' in md and '["2. Stop the pump"]' in md
    assert 'subgraph lane0["Technician"]' in md and 'subgraph lane2["Manager"]' in md
    assert "Submit" in md and "Approve?" in md


def test_native_pdf_vector_diagram_review_loop():
    vlm = MockVLM(responder=scripted())
    r = convert(str(SAMPLES / "native.pdf"), str(OUT), _cfg(), vlm=vlm)
    md = Path(r["output"]).read_text(encoding="utf-8")
    assert "# Quarterly Report" in md
    assert "| North | 10 | 14 |" in md
    assert '[("Store")]' in md and "n2 --> n3" in md     # fixed after review
    assert '"Collect"' in md                              # native-text spelling or refine
    assert "TASK: REFINE_DIAGRAM" in vlm.log


def test_scanned_pdf():
    vlm = MockVLM(responder=scripted())
    r = convert(str(SAMPLES / "scanned.pdf"), str(OUT), _cfg(), vlm=vlm)
    md = Path(r["output"]).read_text(encoding="utf-8")
    assert r["scanned_pages"] == [1]
    assert vlm.log[:2] == ["TASK: ORIENTATION", "TASK: LAYOUT"]
    assert "| South | 8 | 9 |" in md and "```mermaid" in md


def _kpi_slide(path: Path) -> None:
    import pymupdf
    d = pymupdf.open()
    cover = d.new_page(width=720, height=540)
    cover.insert_text((60, 250), "Investor Roadshow", fontsize=36)
    pg = d.new_page(width=720, height=540)
    pg.insert_text((40, 60), "COMMERCIAL AIRCRAFT", fontsize=22)
    pg.draw_line((40, 72), (680, 72))
    tiles = [("Employees", "54,000"), ("2016 Revenues", "49.24 bn"), ("Deliveries in 2016", "688")]
    for i, (lab, val) in enumerate(tiles):
        pg.insert_text((50, 140 + i * 90), lab, fontsize=12)
        pg.insert_text((50, 170 + i * 90), val, fontsize=26, fontname="hebo")
    for i, (lab, val) in enumerate([("Free Float", "73.6%"), ("SEPI", "4.2%")]):
        pg.insert_text((420, 140 + i * 40), lab, fontsize=12)
        pg.insert_text((600, 140 + i * 40), val, fontsize=14, fontname="hebo")
    d.save(str(path))


def test_page_composer_groups_tiles_and_rejects_invented_text():
    import re as _re
    pdf = OUT / "kpi_slide.pdf"
    OUT.mkdir(exist_ok=True)
    _kpi_slide(pdf)
    answers = []

    def resp(prompt, n):
        task = prompt.split("\n", 1)[0]
        if task != "TASK: COMPOSE_PAGE" or "COMMERCIAL AIRCRAFT" not in prompt:
            return "{}"
        ids = {m.group(2): m.group(1) for m in _re.finditer(r'(b\d+) \[[^\]]*\] at [^:]*: "([^"]*)"', prompt)}
        i = lambda t: ids[t]  # noqa: E731
        kpi_ids = [i(t) for t in ("Employees", "54,000", "2016 Revenues", "49.24 bn", "Deliveries in 2016", "688")]
        legend = [i(t) for t in ("Free Float", "73.6%", "SEPI", "4.2%")]
        rows = [["Employees", "54,000"], ["2016 Revenues", "49.24 bn"], ["Deliveries in 2016", "688"]]
        bad = len(answers) == 0
        answers.append(prompt)
        plan = [{"op": "keep", "ids": [i("COMMERCIAL AIRCRAFT")]},
                {"op": "table", "ids": kpi_ids, "header": ["Metric", "Value"] if bad else [],
                 "rows": rows + ([["Total staff", "55,000"]] if bad else [])},
                {"op": "table", "ids": legend, "header": [], "rows": [["Free Float", "73.6%"], ["SEPI", "4.2%"]]}]
        return json.dumps({"plan": plan})
    vlm = MockVLM(responder=resp)
    cfg = _cfg()
    cfg["compose_pages"] = "on"
    r = convert(str(pdf), str(OUT), cfg, vlm=vlm)
    md = Path(r["output"]).read_text(encoding="utf-8")
    assert len(answers) == 2, "the invented row must be rejected and the plan asked for again"
    assert "55,000" not in md and "Total staff" not in md and "Metric" not in md
    assert "| Employees | 54,000 |" in md.replace("  ", " ") or "Employees | 54,000" in md
    assert "Free Float | 73.6%" in md
    assert md.index("COMMERCIAL AIRCRAFT") < md.index("Employees")
    assert md.count("54,000") == 1


def test_chart_agent_pins_values_and_flags_invented_ones():
    from doc2md.agents import ChartAgent
    from doc2md.tools import Context, build_tools
    spans = [{"text": "2015", "x": 300, "y": 950}, {"text": "2016", "x": 700, "y": 950},
             {"text": "1.2", "x": 300, "y": 400}, {"text": "1.7", "x": 700, "y": 300}]
    reply = {"chart_type": "bar", "title": "Dividend", "unit": "€ bn", "categories": ["2015", "2016"],
             "series": [{"name": "Dividend", "values": ["1.2", "1.9"]}], "values_shown": True,
             "summary": "Dividends rose.", "notes": []}
    vlm = MockVLM(responder=lambda p, n: json.dumps(reply))
    ctx = Context(cfg=_cfg(), vlm=vlm, workdir=OUT / "chart_ctx", trace_path=OUT / "chart_trace.jsonl")
    build_tools(ctx)
    img = OUT / "chart.png"
    from PIL import Image
    Image.new("RGB", (400, 300), "white").save(img)
    d = ChartAgent(ctx).run(str(img), spans)
    assert d["ungrounded"] == ["1.9"]
    t = ChartAgent.to_table(d)
    assert t.rows == [["€ bn", "Dividend"], ["2015", "1.2"], ["2016", "1.9"]]
    reply.update(values_shown=False, series=[{"name": "A", "values": ["", ""]}])
    assert ChartAgent.to_table(ChartAgent(ctx).run(str(img), spans)) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
