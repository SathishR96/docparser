"""Benchmark on generated hard diagrams with known ground truth.

  python -m doc2md.bench --n 12 --difficulty hard --tracks native,cv -o bench
  python -m doc2md.bench --n 6 --difficulty hard --tracks full -c config.yaml -o bench

Each sample is a PPTX slide drawn from a random spec (shapes of every kind,
crossing edges, Yes/No branches, dashed links, swimlanes). The spec is the
ground truth. Tracks:
  native  the PPTX itself through the native reader
  cv      the slide rendered (LibreOffice) and then degraded like a bad scan;
          scores the geometric shape detector against known boxes
  full    the degraded scan as a PDF through the whole agent pipeline (needs a
          real model)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from .evaluate import score_graph, summarize
from .ir import BBox, Edge, Graph, Group, LineStyle, Node, Shape

WORDS = ("check request validate input load record update ledger approve order send invoice notify "
         "customer review risk score archive file compute total retry payment create ticket assign "
         "agent close case verify identity fetch data merge report export result").split()

# python-pptx MSO_SHAPE name -> canonical shape
PRESETS = [
    ("FLOWCHART_PROCESS", Shape.PROCESS), ("ROUNDED_RECTANGLE", Shape.ROUNDED),
    ("FLOWCHART_TERMINATOR", Shape.TERMINATOR), ("FLOWCHART_DECISION", Shape.DECISION),
    ("FLOWCHART_DATA", Shape.IO), ("FLOWCHART_PREDEFINED_PROCESS", Shape.SUBROUTINE),
    ("FLOWCHART_MAGNETIC_DISK", Shape.DATABASE), ("HEXAGON", Shape.HEXAGON),
    ("FLOWCHART_DOCUMENT", Shape.DOCUMENT), ("FLOWCHART_MANUAL_OPERATION", Shape.MANUAL_OPERATION),
    ("FLOWCHART_MANUAL_INPUT", Shape.MANUAL_INPUT), ("FLOWCHART_DELAY", Shape.DELAY),
    ("FLOWCHART_CONNECTOR", Shape.CIRCLE), ("TRAPEZOID", Shape.TRAPEZOID_ALT),
]
LEVELS = {"easy": (5, 8, 0.0, 0), "medium": (9, 14, 0.15, 0), "hard": (15, 24, 0.3, 3)}


def _imread(path: str):
    import cv2
    # imdecode/fromfile: works with non-ASCII paths on Windows too
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _imwrite(path: str, img) -> None:
    import cv2
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if ok:
        buf.tofile(path)


def make_spec(rng: random.Random, difficulty: str) -> dict:
    lo, hi, extra, lanes = LEVELS[difficulty]
    n = rng.randint(lo, hi)
    cols = 6 if n > 12 else 4
    rows = (n + cols - 1) // cols
    cells = rng.sample([(r, c) for r in range(rows + 1) for c in range(cols)], n)
    cells.sort()
    nodes = []
    for i, (r, c) in enumerate(cells):
        if i == 0:
            preset, shape = "FLOWCHART_TERMINATOR", Shape.TERMINATOR
        else:
            preset, shape = rng.choice(PRESETS)
        words = rng.sample(WORDS, 2 if shape in (Shape.CIRCLE,) else rng.randint(2, 3))
        label = " ".join(words).capitalize() + ("?" if shape == Shape.DECISION else "")
        if shape == Shape.CIRCLE:
            label = chr(65 + i % 26)
        nodes.append({"id": f"n{i + 1}", "preset": preset, "shape": shape.value, "label": label,
                      "cell": [r, c]})
    edges = []
    for i in range(1, n):                       # spanning tree in reading order
        j = rng.randint(max(0, i - 3), i - 1)
        edges.append({"source": nodes[j]["id"], "target": nodes[i]["id"], "label": "", "dashed": False})
    for _ in range(int(n * extra)):              # extra / crossing links
        a, b = rng.sample(range(n), 2)
        if not any(e["source"] == nodes[a]["id"] and e["target"] == nodes[b]["id"] for e in edges):
            edges.append({"source": nodes[a]["id"], "target": nodes[b]["id"], "label": "",
                          "dashed": rng.random() < 0.4})
    for nd in nodes:                             # decisions: label two outgoing branches
        if nd["shape"] == Shape.DECISION.value:
            outs = [e for e in edges if e["source"] == nd["id"]]
            if len(outs) < 2:
                cand = [x for x in nodes if x["id"] != nd["id"]
                        and not any(e["target"] == x["id"] and e["source"] == nd["id"] for e in edges)]
                if cand:
                    t = rng.choice(cand)
                    edges.append({"source": nd["id"], "target": t["id"], "label": "", "dashed": False})
                    outs = [e for e in edges if e["source"] == nd["id"]]
            for e, lab in zip(outs, ("Yes", "No")):
                e["label"] = lab
    return {"difficulty": difficulty, "rows": rows + 1, "cols": cols, "lanes": lanes and min(lanes, rows + 1),
            "nodes": nodes, "edges": edges}


def build_pptx(specs: list[dict], path: str) -> list[dict]:
    """Draw every spec on its own slide; returns per-slide geometry (EMU)."""
    from lxml import etree
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.oxml.ns import qn
    from pptx.util import Emu, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
    geo = []
    for spec in specs:
        s = prs.slides.add_slide(prs.slide_layouts[6])
        W, H = prs.slide_width, prs.slide_height
        mx, my = int(W * 0.04), int(H * 0.06)
        cw = (W - 2 * mx) // spec["cols"]
        ch = (H - 2 * my) // spec["rows"]
        bw, bh = int(cw * 0.62), int(ch * 0.5)
        lanes = []
        if spec["lanes"]:
            per = (spec["rows"] + spec["lanes"] - 1) // spec["lanes"]
            for li in range(spec["lanes"]):
                top = my + li * per * ch
                hgt = min(per * ch, H - my - top)
                if hgt <= 0:
                    continue
                lane = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, mx - int(cw * 0.05), top, W - 2 * mx + int(cw * 0.1), hgt)
                lane.fill.background()
                lane.line.color.rgb = RGBColor(0x80, 0x80, 0x80)
                lane.text_frame.text = f"Lane {li + 1}"
                lane.text_frame.paragraphs[0].runs[0].font.color.rgb = RGBColor(0x40, 0x40, 0x40)
                lane.text_frame.paragraphs[0].runs[0].font.size = Pt(9)
                lane.text_frame.vertical_anchor = 1  # top
                lanes.append({"id": f"lane{li + 1}", "label": f"Lane {li + 1}", "rows": (li * per, (li + 1) * per)})
        shp = {}
        boxes = {}
        for nd in spec["nodes"]:
            r, c = nd["cell"]
            w, h = (bh, bh) if nd["shape"] == Shape.CIRCLE.value else (bw, bh)
            x = mx + c * cw + (cw - w) // 2
            y = my + r * ch + (ch - h) // 2
            sh = s.shapes.add_shape(getattr(MSO_SHAPE, nd["preset"]), x, y, w, h)
            sh.text_frame.text = nd["label"]
            sh.text_frame.word_wrap = True
            run = sh.text_frame.paragraphs[0].runs[0]
            run.font.size = Pt(9 if spec["difficulty"] == "hard" else 11)
            if spec["difficulty"] != "easy" and hash(nd["id"]) % 2:
                sh.fill.solid()
                sh.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                sh.line.color.rgb = RGBColor(0x20, 0x20, 0x20)
                run.font.color.rgb = RGBColor(0x10, 0x10, 0x10)
            shp[nd["id"]] = sh
            boxes[nd["id"]] = [x, y, x + w, y + h]
            if lanes:
                nd["group"] = next((l["id"] for l in lanes if l["rows"][0] <= r < l["rows"][1]), None)

        def side(a, b):
            ax, ay = (boxes[a][0] + boxes[a][2]) / 2, (boxes[a][1] + boxes[a][3]) / 2
            bx, by = (boxes[b][0] + boxes[b][2]) / 2, (boxes[b][1] + boxes[b][3]) / 2
            if abs(by - ay) >= abs(bx - ax):
                return (2, 0) if by > ay else (0, 2)
            return (3, 1) if bx > ax else (1, 3)
        for e in spec["edges"]:
            c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
            si, ti = side(e["source"], e["target"])
            try:
                c.begin_connect(shp[e["source"]], si)
                c.end_connect(shp[e["target"]], ti)
            except Exception:  # noqa: BLE001 - some presets have fewer connection sites
                c.begin_connect(shp[e["source"]], 0)
                c.end_connect(shp[e["target"]], 0)
            ln = c.line._get_or_add_ln()
            etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")
            c.line.color.rgb = RGBColor(0x30, 0x30, 0x30)
            if e["dashed"]:
                c.line.dash_style = 4
            if e["label"]:
                bx, by = c.begin_x, c.begin_y
                ex, ey = c.end_x, c.end_y
                lx, ly = int(bx + (ex - bx) * 0.3), int(by + (ey - by) * 0.3)
                tb = s.shapes.add_textbox(lx - 150000, ly - 110000, 300000, 220000)
                tb.text_frame.text = e["label"]
                tb.text_frame.paragraphs[0].runs[0].font.size = Pt(8)
        geo.append({"boxes": boxes, "lanes": lanes, "slide": [int(W), int(H)]})
    prs.save(path)
    return geo


def spec_graph(spec: dict) -> Graph:
    g = Graph()
    for nd in spec["nodes"]:
        g.nodes.append(Node(nd["id"], nd["label"], Shape(nd["shape"]), group=nd.get("group")))
    for e in spec["edges"]:
        g.edges.append(Edge(e["source"], e["target"], e["label"],
                            LineStyle.DOTTED if e["dashed"] else LineStyle.SOLID))
    return g


def degrade(img: np.ndarray, rng: random.Random, level: str, rotate: bool = True) -> np.ndarray:
    import cv2
    strength = {"easy": 0.3, "medium": 0.6, "hard": 1.0}[level]
    h, w = img.shape[:2]
    ang = rng.uniform(-3, 3) * strength if rotate else 0.0
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    img = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
    f = 1 - 0.45 * strength
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0.6 + strength)
    noise = np.random.default_rng(rng.randint(0, 9999)).normal(0, 10 * strength, img.shape)
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    # uneven lighting
    yy = np.linspace(0, 1, img.shape[0])[:, None]
    img = np.clip(img.astype(float) * (1 - 0.25 * strength * yy[..., None]), 0, 255).astype(np.uint8)
    q = int(85 - 45 * strength)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make_scan(pages, out_path: Path, rng: random.Random, difficulty: str) -> Path:
    """Rendered slides -> a PDF that looks like a bad scan of them."""
    import cv2
    import pymupdf
    scan = pymupdf.open()
    for img_path, w, h in pages:
        ok, buf = cv2.imencode(".png", degrade(_imread(img_path), rng, difficulty))
        pg = scan.new_page(width=w * 72 / 150, height=h * 72 / 150)
        pg.insert_image(pg.rect, stream=buf.tobytes())
    scan.save(out_path)
    return out_path


def scanned_samples(n: int, difficulty: str, out: Path, seed: int = 7) -> tuple[Path, list[dict]]:
    """n random flowcharts with known answers, as one scanned-looking PDF."""
    from .loaders.common import office_to_pdf, render_pdf_pages
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    specs = [make_spec(rng, difficulty) for _ in range(n)]
    pptx = out / f"diagrams_{difficulty}.pptx"
    build_pptx(specs, str(pptx))
    pdf = office_to_pdf(str(pptx), str(out / "render"))
    if not pdf:
        raise RuntimeError("LibreOffice is needed to draw the test diagrams")
    pages = render_pdf_pages(pdf, str(out / "render" / "pages"), dpi=150)
    return make_scan(pages, out / f"diagrams_{difficulty}_scanned.pdf", rng, difficulty), specs


def score_document(doc, specs: list[dict]) -> dict:
    scores = []
    for spec, page in zip(specs, doc.pages):
        graphs = [b.graph for b in page.blocks if b.graph is not None]
        scores.append(score_graph(spec_graph(spec), max(graphs, key=lambda g: len(g.nodes), default=None)))
    return summarize(scores)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doc2md.bench")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--difficulty", choices=list(LEVELS), default="hard")
    ap.add_argument("--tracks", default="native,cv")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("-c", "--config")
    ap.add_argument("--llm")
    ap.add_argument("--parser")
    ap.add_argument("-o", "--out", default="bench")
    a = ap.parse_args(argv)
    import cv2

    from .cvision import detect_shapes, iou
    from .loaders.common import office_to_pdf, render_pdf_pages
    from .loaders.pptx_loader import load_pptx

    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = [make_spec(rng, a.difficulty) for _ in range(a.n)]
    pptx = out / f"bench_{a.difficulty}.pptx"
    geo = build_pptx(specs, str(pptx))
    (out / "ground_truth.json").write_text(json.dumps({"specs": specs, "geometry": geo}, indent=1), encoding="utf-8")
    tracks = set(a.tracks.split(","))
    results: dict = {}

    if "native" in tracks:
        doc = load_pptx(str(pptx), str(out / "native_work"))
        scores = []
        for spec, page in zip(specs, doc.pages):
            pred = next((b.graph for b in page.blocks if b.graph is not None), None)
            scores.append(score_graph(spec_graph(spec), pred))
        results["native"] = summarize(scores)

    pages = []
    if tracks & {"cv", "full"}:
        pdf = office_to_pdf(str(pptx), str(out / "render"))
        if not pdf:
            print("LibreOffice is needed for the cv/full tracks", file=sys.stderr)
        else:
            pages = render_pdf_pages(pdf, str(out / "render" / "pages"), dpi=150)

    if "cv" in tracks and pages:
        for variant in ("clean", "degraded"):
            hit = total = right = 0
            conf: dict[str, int] = {}
            per_pred: dict[str, list[int]] = {}      # predicted shape -> [right, total] (votes >= 0.8)
            for spec, g, (img_path, w, h) in zip(specs, geo, pages):
                path = img_path
                sx, sy = w / g["slide"][0], h / g["slide"][1]
                if variant == "degraded":
                    im = _imread(img_path)
                    deg = degrade(im, rng, a.difficulty, rotate=False)  # skew is scored separately
                    path = img_path.replace(".png", "_deg.png")
                    _imwrite(path, deg)
                    f = deg.shape[1] / w
                    sx, sy = sx * f, sy * f
                    from .preprocess import clean_file
                    clean_file(path, path, {"deskew": False, "upscale": False})  # deskew moves boxes
                found = detect_shapes(path)
                for nd in spec["nodes"]:
                    b = g["boxes"][nd["id"]]
                    gb = BBox(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
                    total += 1
                    m = max(found, key=lambda s: iou(s.bbox, gb), default=None)
                    if m is None or iou(m.bbox, gb) < 0.5:
                        continue
                    hit += 1
                    if m.confidence >= 0.8:
                        pp = per_pred.setdefault(m.shape.value, [0, 0])
                        pp[1] += 1
                        pp[0] += int(m.shape.value == nd["shape"])
                    if m.shape.value == nd["shape"]:
                        right += 1
                    else:
                        k = f"{nd['shape']}->{m.shape.value}"
                        conf[k] = conf.get(k, 0) + 1
            results[f"cv_{variant}"] = {"box_recall": round(hit / total, 3),
                                        "shape_accuracy_on_found": round(right / max(hit, 1), 3),
                                        "confusions": dict(sorted(conf.items(), key=lambda kv: -kv[1])[:12]),
                                        "precision_when_confident": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_pred.items())}}

    if "full" in tracks and pages:
        from .pipeline import convert, load_config
        scan_path = make_scan(pages, out / f"bench_{a.difficulty}_scanned.pdf", rng, a.difficulty)
        cfg = load_config(a.config, {k: v for k, v in (("llm", a.llm), ("parser", a.parser)) if v})
        rep = convert(str(scan_path), str(out / "full"), cfg, return_doc=True)
        results["full"] = score_document(rep["document"], specs)
        results["full"]["model_calls"] = rep["model_calls"]
        results["full"]["seconds"] = rep["seconds"]

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
