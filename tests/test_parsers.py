"""vLLM backend, page parsers and the comparison tool, against a local HTTP
server that behaves like vLLM (no GPU, no downloads).

  python tests/test_parsers.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from doc2md import convert, load_config  # noqa: E402
from doc2md.ir import BBox, Block, BlockKind, Page, Table  # noqa: E402
from doc2md.models import LazyVLM, ModelSetupError, strip_thinking  # noqa: E402
from doc2md.parsers import build_parser  # noqa: E402
from doc2md.parsers.base import Item, PageParser  # noqa: E402
from doc2md.parsers.markup import parse_table  # noqa: E402
from doc2md.parsers.merge import digital_blocks, scanned_blocks  # noqa: E402
from doc2md.parsers.nemotron_parse import TASK, parse_output  # noqa: E402

SAMPLES = ROOT / "samples"
OUT = ROOT / "out_test"
OUT.mkdir(exist_ok=True)


class FakeVLLM:
    """answer(body, images) -> text, or (text, finish_reason), or an int HTTP error."""

    def __init__(self, name: str, root: str, answer):
        self.bodies: list[dict] = []
        self.auth: list = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.send(200, {"data": [{"id": name, "root": root}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                outer.auth.append(self.headers.get("Authorization"))
                imgs = [Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",", 1)[1])))
                        for p in body["messages"][-1]["content"] if p["type"] == "image_url"]
                r = answer(body, imgs)
                if isinstance(r, int):
                    return self.send(r, {"error": {"message": "the prompt is too long for this model"}})
                text, why = r if isinstance(r, tuple) else (r, "stop")
                self.send(200, {"choices": [{"message": {"content": text}, "finish_reason": why}],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 10}})
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


def prompt_of(body) -> str:
    return next(p["text"] for p in body["messages"][-1]["content"] if p["type"] == "text")


def see_rectangle(img: Image.Image) -> tuple:
    """Where the blue rectangle really is, as fractions."""
    px = img.convert("RGB").point(lambda v: 255 if v < 100 else 0).split()[0]
    x0, y0, x1, y1 = px.getbbox()
    return x0 / img.width, y0 / img.height, x1 / img.width, y1 / img.height


def cfg_for(url: str, model: str, **kw) -> dict:
    return load_config(None, {"model": {"backend": "vllm", "base_url": url, "model": model, "served_name": "m",
                                        "cache_dir": None, "retry_backoff": 0.01}, "workers": 1,
                              "region_workers": 1, "render_office_pages": False, "render_for_critic": False, **kw})


# ---------------------------------------------------------------- vLLM backend
def test_vllm_request_and_answer():
    img = OUT / "v.png"
    Image.new("RGB", (500, 300), "white").save(img)
    with FakeVLLM("m", "org/model-x", lambda b, i: '<think>hmm {"no": 1}</think>Sure: ```json\n{"ok": true}\n```') as s:
        cfg = cfg_for(s.url, "org/model-x")["model"]
        v = LazyVLM({**cfg, "api_key": "test-key"})
        assert v.ask_json("TASK: X", [str(img)], system="sys") == {"ok": True}
        b = s.bodies[0]
        assert b["model"] == "m" and b["messages"][0] == {"role": "system", "content": "sys"}
        assert [p["type"] for p in b["messages"][1]["content"]] == ["image_url", "text"]     # image first
        assert b["chat_template_kwargs"] == {"enable_thinking": False} and b["max_tokens"] == 4096
        assert s.auth == ["Bearer test-key"] and v.tokens == {"input": 100, "output": 10}
        t = LazyVLM({**cfg, "thinking": True})
        t.chat("x")
        assert s.bodies[-1]["chat_template_kwargs"] == {"enable_thinking": True}
        assert s.bodies[-1]["max_tokens"] == 4096 + 8000


def test_strip_thinking():
    assert strip_thinking("<|channel>thought\n<channel|>{\"a\": 1}") == '{"a": 1}'
    assert strip_thinking("<|channel>thought\nlong {x}<channel|>yes") == "yes"
    assert strip_thinking("reasoning without an opening tag</think>\n\nyes") == "yes"
    assert strip_thinking("plain") == "plain"


def test_wrong_or_missing_server_stops_with_a_clear_message():
    with FakeVLLM("other", "org/other", lambda b, i: "{}") as s:
        try:
            LazyVLM(cfg_for(s.url, "org/wanted")["model"]).chat("x")
            raise AssertionError("must not use whatever model is running")
        except ModelSetupError as e:
            assert "other" in str(e) and "org/wanted" in str(e)
        url = s.url
    try:
        convert(str(SAMPLES / "scanned.pdf"), str(OUT / "down"), cfg_for(url, "org/wanted"))
        raise AssertionError("no server must stop the run")
    except ModelSetupError as e:
        assert "serve_vllm.sh" in str(e)


def test_refused_request_is_not_retried_and_cut_off_answer_is_explained():
    with FakeVLLM("m", "r", lambda b, i: 400) as s:
        try:
            LazyVLM(cfg_for(s.url, "r")["model"]).chat("x")
            raise AssertionError
        except RuntimeError as e:
            assert "too long" in str(e) and len(s.bodies) == 1
    with FakeVLLM("m", "r", lambda b, i: ("", "length")) as s:
        try:
            LazyVLM(cfg_for(s.url, "r")["model"]).chat("x")
            raise AssertionError
        except RuntimeError as e:
            assert "max_tokens" in str(e) and len(s.bodies) == 1


def test_cache_is_kept_per_weights():
    cache = OUT / "wcache"
    import shutil
    shutil.rmtree(cache, ignore_errors=True)
    for root, want in (("w/a", "from a"), ("w/b", "from b")):
        with FakeVLLM("m", root, lambda b, i, want=want: want) as s:
            for _ in range(2):
                assert LazyVLM({**cfg_for(s.url, "x")["model"], "cache_dir": str(cache)}).chat("same question") == want
            assert len(s.bodies) == 1


# ------------------------------------------------------------ box conventions
def _context(url, model):
    from doc2md.tools import Context, build_tools
    cfg = cfg_for(url, model)
    ctx = Context(cfg=cfg, vlm=LazyVLM(cfg["model"]), workdir=OUT / "ctx", trace_path=None)
    build_tools(ctx)
    return ctx


def test_box_convention_is_measured_not_assumed():
    def writer(style):
        def answer(body, imgs):
            x0, y0, x1, y1 = see_rectangle(imgs[0])
            w, h = imgs[0].size
            box = {"x": [x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "y": [y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000],
                   "px": [x0 * w, y0 * h, x1 * w, y1 * h]}[style]
            return json.dumps({"bbox": [round(v) for v in box]})
        return answer
    # (how the model writes, its name, what must be found, questions needed)
    for style, model, want, n in (("y", "google/gemma-x", "yx1000", 1), ("x", "nvidia/nemotron-x", "norm1000", 1),
                                  ("px", "Qwen/Qwen2.5-VL-x", "absolute", 1), ("y", "nvidia/nemotron-x", "yx1000", 2),
                                  ("px", "nvidia/nemotron-x", "absolute", 3), ("x", "google/gemma-x", "norm1000", 2)):
        with FakeVLLM("m", model, writer(style)) as s:
            got = _context(s.url, model).coord_mode
            assert got == want and len(s.bodies) == n, (style, model, got, len(s.bodies))


def test_gemma_boxes_land_in_the_right_place_end_to_end():
    """Scan -> regions -> diagram with a model that writes y first."""
    def answer(body, imgs):
        p = prompt_of(body)
        task = p.split("\n", 1)[0]
        if task == "TASK: PROBE_BOX":
            x0, y0, x1, y1 = see_rectangle(imgs[0])
            return json.dumps({"bbox": [round(v * 1000) for v in (y0, x0, y1, x1)]})
        if task == "TASK: ORIENTATION":
            return '{"rotation": 0}'
        if task == "TASK: LAYOUT":
            assert "[y0, x0, y1, x1]" in p and "[x0, y0" not in p
            return '{"regions": [{"type": "flowchart", "bbox": [500, 0, 1000, 800], "reading_order": 1}]}'
        if task == "TASK: DIAGRAM_NODES":
            assert "[y0, x0, y1, x1]" in p
            return json.dumps({"direction": "TD", "nodes": [
                {"id": "a", "label": "Start", "shape": "terminator", "bbox": [100, 200, 200, 600]},
                {"id": "b", "label": "Stop", "shape": "terminator", "bbox": [700, 200, 800, 600]}]})
        if task == "TASK: DIAGRAM_EDGES":
            return '{"edges": [{"source": "n1", "target": "n2", "label": ""}]}'
        if task == "TASK: CRITIC_DIAGRAM":
            assert "[y0, x0, y1, x1]" in p
            return '{"verdict": "pass", "score": 9, "issues": []}'
        return "{}"
    with FakeVLLM("m", "google/gemma-x", answer) as s:
        r = convert(str(SAMPLES / "scanned.pdf"), str(OUT / "gemma"), cfg_for(s.url, "google/gemma-x", edge_votes=1),
                    return_doc=True)
    pg = r["document"].pages[0]
    d = next(b for b in pg.blocks if b.graph)
    assert r["coord_mode"] == "yx1000"
    assert abs(d.bbox.y0 - pg.height / 2) < 3 and abs(d.bbox.x1 - 0.8 * pg.width) < 3
    a = d.graph.nodes[0].bbox
    assert a.w > a.h, "the wide Start box must stay wide"


# -------------------------------------------------------------- table markup
def test_latex_html_markdown_tables():
    t = parse_table(r"""\begin{tabular}{lcc}
\thead{Division} & \multicolumn{2}{c}{\thead{2016}} \\
\multirow{2}{*}{Commercial \& Space} & 49,237 & 73\% \\
 & \textbf{688} & $x_1$ \\ \hline
\end{tabular}""")
    assert t.rows == [["Division", "2016", None], ["Commercial & Space", "49,237", "73%"], [None, "**688**", "$x_1$"]]
    assert t.spans == {(0, 1): (1, 2), (1, 0): (2, 1)} and t.header_rows == 1
    h = parse_table("<table><tr><th rowspan=2>A</th><th>B</th></tr><tr><td>1 &amp; 2</td></tr></table>")
    assert h.rows == [["A", "B"], [None, "1 & 2"]] and h.spans == {(0, 0): (2, 1)}
    m = parse_table("title: Orders\n| Year | Units |\n|---|---|\n| 2016 | 731 |")
    assert m.rows == [["Year", "Units"], ["2016", "731"]]
    assert parse_table("no table here") is None


RAW = ("<x_0.1><y_0.05># Quarterly Report<x_0.9><y_0.1><class_Title>"
       "<x_0.1><y_0.12>Sales grew in both<br>regions.<x_0.9><y_0.16><class_Text>"
       r"<x_0.1><y_0.2>\begin{tabular}{lcc}" "\n" r"Region & Q1 & Q2 \\" "\n" r"North & 10 & 14 \\" "\n" r"South & 8 & 9 \\"
       "\n" r"\end{tabular}<x_0.9><y_0.35><class_Table>"
       "<x_0.2><y_0.5><x_0.8><y_0.9><class_Picture>"
       "<x_0.1><y_0.95>page 1<x_0.2><y_0.98><class_Page-footer></s>")


def test_nemotron_output_grammar():
    it = parse_output(RAW, 1000, 2000)
    assert [i.kind for i in it] == ["title", "text", "table", "picture", "header_footer"]
    assert it[0].text == "Quarterly Report" and it[0].level == 1
    assert it[2].table.rows[1] == ["North", "10", "14"]
    assert it[3].bbox.as_list() == [200, 1000, 800, 1800]
    assert len(parse_output(RAW * 3, 1000, 2000)) == 5            # a looping answer counts once


def test_nemotron_parse_scan_and_figure_check():
    """The parser reads the page; a flowchart it took for loose text is
    pointed out by the Perceiver and still becomes Mermaid."""
    raw = RAW.replace("<x_0.2><y_0.5><x_0.8><y_0.9><class_Picture>",
                      "<x_0.3><y_0.55>Start<x_0.5><y_0.6><class_Text><x_0.3><y_0.8>Stop<x_0.5><y_0.85><class_Text>")

    def parse(body, imgs):
        assert prompt_of(body) == TASK and body["skip_special_tokens"] is False
        assert body["messages"][0]["content"][0]["type"] == "text" and len(body["messages"]) == 1
        return raw

    def llm(body, imgs):
        task = prompt_of(body).split("\n", 1)[0]
        return {"TASK: ORIENTATION": '{"rotation": 0}',
                "TASK: PROBE_BOX": '{"bbox": [583, 125, 833, 325]}',
                "TASK: LAYOUT": '{"regions": [{"type": "flowchart", "bbox": [200, 500, 800, 900], "reading_order": 1},'
                                '{"type": "paragraph", "bbox": [100, 120, 900, 160], "reading_order": 2}]}',
                "TASK: CRITIC_TABLE": '{"verdict": "pass", "issues": []}',
                "TASK: DIAGRAM_NODES": '{"direction": "TD", "nodes": [{"id": "a", "label": "Start", "shape": "terminator",'
                                       '"bbox": [100, 100, 300, 200]}, {"id": "b", "label": "Stop", "shape": "terminator",'
                                       '"bbox": [100, 700, 300, 800]}]}',
                "TASK: DIAGRAM_EDGES": '{"edges": [{"source": "n1", "target": "n2", "label": ""}]}',
                "TASK: CRITIC_DIAGRAM": '{"verdict": "pass", "score": 9, "issues": []}'}.get(task, "{}")
    with FakeVLLM("nemotron-parse", "nvidia/Nemotron-3.5-Parse", parse) as ps, FakeVLLM("m", "x", llm) as ls:
        cfg = cfg_for(ls.url, "x", parser={"name": "nemotron_parse", "base_url": ps.url}, compose_pages="off")
        r = convert(str(SAMPLES / "scanned.pdf"), str(OUT / "np"), cfg)
    md = Path(r["output"]).read_text(encoding="utf-8")
    assert r["parser"] == "nemotron_parse" and not r["parser_failed_pages"] and r["parser_calls"] == 2   # page + table
    assert "# Quarterly Report" in md and "| North | 10 | 14 |" in md and "page 1\n" not in md
    assert "```mermaid" in md and '(["Start"])' in md
    assert md.count("Start") == 1, "the loose words must not be repeated next to the diagram"


def test_failing_parser_falls_back_to_the_current_flow():
    class Broken(PageParser):
        name = "broken"

        def page_image(self, image_path, page):
            raise ValueError("boom")
    cfg = load_config(None, {"model": {"backend": "none"}})
    a = convert(str(SAMPLES / "native.pdf"), str(OUT / "b1"), cfg, parser=Broken())
    b = convert(str(SAMPLES / "native.pdf"), str(OUT / "b2"), cfg)
    assert a["parser_failed_pages"] == [1]
    clean = lambda r: Path(r["output"]).read_text(encoding="utf-8")  # noqa: E731
    assert clean(a) == clean(b)


def test_docling_tables_and_one_conversion_per_file():
    """Uses Docling's own classes, so a renamed field is noticed."""
    from types import SimpleNamespace

    from doc2md.parsers.docling_parser import DoclingParser
    p, runs = DoclingParser({}), []

    def convert_fails(path):
        runs.append(path)
        raise ValueError("bad file")
    p._converter = lambda ocr: SimpleNamespace(convert=convert_fails)
    for n in (1, 2, 3):
        try:
            p.digital_page(SimpleNamespace(path="a.pdf"), Page(number=n, width=10, height=10))
            raise AssertionError
        except RuntimeError as e:
            assert "bad file" in str(e)
    assert len(runs) == 1, "a failing file must not be converted again for every page"
    try:
        from docling_core.types.doc import TableCell, TableData
    except ImportError:
        print("   (docling not installed: table part skipped)")
        return
    cell = lambda t, r0, r1, c0, c1, h=False: TableCell(  # noqa: E731
        text=t, start_row_offset_idx=r0, end_row_offset_idx=r1, start_col_offset_idx=c0, end_col_offset_idx=c1,
        row_span=r1 - r0, col_span=c1 - c0, column_header=h)
    t = DoclingParser._table(SimpleNamespace(data=TableData(num_rows=2, num_cols=3, table_cells=[
        cell("Name", 0, 1, 0, 1, True), cell("Sales", 0, 1, 1, 3, True),
        cell("North", 1, 2, 0, 1), cell("10", 1, 2, 1, 2), cell("14", 1, 2, 2, 3)])))
    assert t.rows == [["Name", "Sales", None], ["North", "10", "14"]] and t.spans == {(0, 1): (1, 2)}


# --------------------------------------------------------- digital-page merge
def _digital_page():
    page = Page(number=1, width=1000, height=1000)
    lines = [("Results 2016", (100, 50, 500, 90)), ("Revenue was 67 billion in total.", (100, 120, 700, 150)),
             ("A footnote nobody reads.", (100, 900, 500, 920)),
             ("Year", (100, 200, 200, 220)), ("Orders", (300, 200, 400, 220)), ("2016", (100, 230, 200, 250)),
             ("731", (300, 230, 400, 250))]
    page.native_text_spans = [{"text": t, "bbox": list(b)} for t, b in lines]
    native = [Block(BlockKind.HEADING, text="Results 2016", level=2, bbox=BBox(100, 50, 500, 90), page=1),
              Block(BlockKind.PARAGRAPH, text=lines[1][0], bbox=BBox(*lines[1][1]), page=1),
              Block(BlockKind.TABLE, table=Table([["Year", "Orders"], ["2016", "731"]]), bbox=BBox(100, 200, 400, 250),
                    page=1),
              Block(BlockKind.REGION, bbox=BBox(500, 400, 900, 800), page=1, image_path="x.png",
                    meta={"hint": "vector_diagram"}),
              Block(BlockKind.PARAGRAPH, text=lines[2][0], bbox=BBox(*lines[2][1]), page=1)]
    return page, native


def test_merge_keeps_the_document_exact_and_complete():
    page, native = _digital_page()
    items = [Item("title", BBox(95, 45, 505, 95), text="Results 2016", level=1),
             Item("text", BBox(95, 115, 705, 155), text="Revenue was 61 billion in total."),          # misread 67
             Item("table", BBox(95, 195, 405, 255), table=Table([["Year", "Orders"], ["2016", "781"]])),  # misread 731
             Item("text", BBox(100, 600, 300, 640), text="Entirely made up sentence here")]
    out, log = digital_blocks(items, native, page, "p", lambda b, n: "crop.png")
    text = " ".join(b.text for b in out)
    assert "67 billion" in text and "61 billion" not in text
    t = next(b for b in out if b.kind == BlockKind.TABLE)
    assert t.table.rows[1] == ["2016", "731"] and log["tables_kept_native"] == 1
    assert any(b.meta.get("hint") == "vector_diagram" for b in out), "the drawing the parser missed must stay"
    assert log["recovered"] == ["A footnote nobody reads."] and out[-1].text == "A footnote nobody reads."
    made_up = next(b for b in out if "made up" in b.text)
    assert made_up.review and log["ungrounded"]
    assert out[0].kind == BlockKind.HEADING and out[0].level == 2     # document-wide level kept


def test_merge_takes_a_better_table_and_figure():
    page, native = _digital_page()
    merged = Table([["Year", "Orders"], ["2016", "731"]], header_rows=1)
    items = [Item("title", BBox(95, 45, 505, 95), text="Results 2016"),
             Item("text", BBox(95, 115, 705, 155), text="Revenue was **67 billion** in total."),
             Item("table", BBox(95, 195, 405, 255), table=merged),
             Item("chart", BBox(450, 380, 950, 850)),
             Item("footnote", BBox(95, 895, 505, 925), text="A footnote nobody reads.")]
    out, log = digital_blocks(items, native, page, "p", lambda b, n: f"{n}.png")
    assert [b.kind.value for b in out] == ["heading", "paragraph", "table", "region", "paragraph"]
    assert "**67 billion**" in out[1].text                     # same words: the parser's markup is kept
    assert out[2].table is merged and out[3].bbox.x0 == 450 and not log["recovered"]


def test_merge_joins_split_glyphs_and_drops_page_numbers():
    page = Page(number=1, width=1000, height=1000)
    page.native_text_spans = [{"text": "London September 18th, 2017", "bbox": [100, 100, 500, 130]}]
    native = [Block(BlockKind.PARAGRAPH, text="London September 18th, 2017", bbox=BBox(100, 100, 500, 130), page=1)]
    items = [Item("text", BBox(95, 95, 505, 135), text="London September 18 th , 2017"),
             Item("text", BBox(900, 960, 930, 980), text="7")]
    out, log = digital_blocks(items, native, page, "p", lambda b, n: "c.png")
    assert [b.text for b in out] == ["London September 18th, 2017"] and not log["recovered"] and not log["ungrounded"]


def test_scanned_blocks_keep_flow_tables_and_order():
    page = Page(number=1, width=1000, height=1000, is_scanned=True)
    items = [Item("heading", BBox(0, 0, 500, 40), text="Steps", level=2),
             Item("table", BBox(0, 100, 900, 300), table=Table([["Step", "Next"], ["1", "2"]])),
             Item("text", BBox(0, 900, 900, 940), text="End of page.")]
    figs = [Block(BlockKind.REGION, bbox=BBox(0, 95, 900, 305), meta={"type": "table_flowchart"}),
            Block(BlockKind.REGION, bbox=BBox(0, 400, 900, 800), meta={"type": "flowchart"})]
    out = scanned_blocks(items, figs, page, "p", lambda b, n: "c.png")
    assert [b.kind.value for b in out] == ["heading", "table", "region", "paragraph"]
    assert out[1].meta["force_flow"] and out[2].meta["type"] == "flowchart"


# ------------------------------------------------------------------ settings
def test_choices_resolve():
    c = load_config(None, {"llm": "nemotron", "parser": "docling"})
    assert "Nemotron" in c["model"]["model"] and c["parser"]["name"] == "docling"
    c = load_config(str(ROOT / "config.example.yaml"), {"parser": "nemotron_parse", "escalation_model": "nemotron"})
    assert c["model"]["served_name"] == "gemma" and c["escalation_model"]["served_name"] == "nemotron"
    assert build_parser(c["parser"]).name == "nemotron_parse" and build_parser({"name": "builtin"}) is None
    for bad in ({"llm": "nope"}, {"parser": "nope"}):
        try:
            load_config(None, bad)
            raise AssertionError(bad)
        except ValueError as e:
            assert "unknown" in str(e)


def test_compare_skips_what_is_down_and_resumes():
    import shutil

    import yaml

    from doc2md.compare import main
    out = OUT / "cmp"
    shutil.rmtree(out, ignore_errors=True)
    answer = lambda b, i: '{"bbox": [583, 125, 833, 325]}' if "PROBE" in prompt_of(b) else "{}"  # noqa: E731
    with FakeVLLM("a", "org/a", answer) as s:
        conf = {"llms": {"gemma": {"backend": "vllm", "base_url": s.url, "served_name": "a", "model": "org/a"},
                         "nemotron": {"backend": "vllm", "base_url": "http://127.0.0.1:9/v1", "model": "org/b"}},
                "workers": 1, "render_office_pages": False, "render_for_critic": False, "json_retries": 0}
        cp = OUT / "cmp.yaml"
        cp.write_text(yaml.safe_dump(conf), encoding="utf-8")
        args = [str(SAMPLES / "native.pdf"), "-o", str(out), "-c", str(cp), "--parser", "builtin"]
        assert main(args) == 0
        res = json.loads((out / "results.json").read_text(encoding="utf-8"))
        assert res["gemma+builtin"]["status"] == "ok" and res["gemma+builtin"]["weights"] == "org/a"
        assert res["gemma+builtin"]["total"]["text"] > 0.5 and res["gemma+builtin"]["total"]["invented"] == 0
        assert res["nemotron+builtin"]["status"] == "skipped" and "no vLLM server" in res["nemotron+builtin"]["reason"]
        n = len(s.bodies)
        assert main(args) == 0 and len(s.bodies) == n, "finished combinations are not run again"
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "| gemma+builtin |" in md and "Not run" in md and "nemotron+builtin" in md


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
