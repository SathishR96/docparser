"""Unit tests for the hard-input machinery (no model needed).

  python tests/test_robustness.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from doc2md import cvision, preprocess  # noqa: E402
from doc2md.ir import BBox, Block, BlockKind, Node, Shape, Table  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="doc2md_t_"))
W, H = 190, 100


def _poly(pts, w=W, h=H):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    return m


def synthetic_shapes():
    yield Shape.PROCESS, _poly([(0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1)])
    m = np.zeros((H, W), np.uint8)
    r = 12
    cv2.rectangle(m, (r, 0), (W - 1 - r, H - 1), 1, -1)
    cv2.rectangle(m, (0, r), (W - 1, H - 1 - r), 1, -1)
    for cx, cy in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
        cv2.circle(m, (cx, cy), r, 1, -1)
    yield Shape.ROUNDED, m
    m = np.zeros((H, W), np.uint8)
    r = H // 2
    cv2.rectangle(m, (r, 0), (W - 1 - r, H - 1), 1, -1)
    cv2.circle(m, (r, r), r, 1, -1)
    cv2.circle(m, (W - 1 - r, r), r, 1, -1)
    yield Shape.TERMINATOR, m
    m = np.zeros((H, H), np.uint8)
    cv2.circle(m, (H // 2, H // 2), H // 2 - 1, 1, -1)
    yield Shape.CIRCLE, m
    yield Shape.DECISION, _poly([(W // 2, 0), (W - 1, H // 2), (W // 2, H - 1), (0, H // 2)])
    yield Shape.HEXAGON, _poly([(25, 0), (W - 26, 0), (W - 1, H // 2), (W - 26, H - 1), (25, H - 1), (0, H // 2)])
    yield Shape.IO, _poly([(30, 0), (W - 1, 0), (W - 31, H - 1), (0, H - 1)])
    yield Shape.IO_ALT, _poly([(0, 0), (W - 31, 0), (W - 1, H - 1), (30, H - 1)])
    yield Shape.MANUAL_OPERATION, _poly([(0, 0), (W - 1, 0), (W - 31, H - 1), (30, H - 1)])
    yield Shape.TRAPEZOID_ALT, _poly([(30, 0), (W - 31, 0), (W - 1, H - 1), (0, H - 1)])
    yield Shape.MANUAL_INPUT, _poly([(0, 25), (W - 1, 0), (W - 1, H - 1), (0, H - 1)])
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (0, 12), (W - 1, H - 13), 1, -1)
    cv2.ellipse(m, (W // 2, 12), (W // 2 - 1, 12), 0, 0, 360, 1, -1)
    cv2.ellipse(m, (W // 2, H - 13), (W // 2 - 1, 12), 0, 0, 360, 1, -1)
    yield Shape.DATABASE, m
    xs = np.arange(W)
    bot = (H * 0.82 + H * 0.1 * np.sin(xs / W * 2 * np.pi)).astype(int)
    m = np.zeros((H, W), np.uint8)
    for x in xs:
        m[0:bot[x], x] = 1
    yield Shape.DOCUMENT, m
    m = np.zeros((H, W), np.uint8)
    r = H // 2
    cv2.rectangle(m, (0, 0), (W - 1 - r, H - 1), 1, -1)
    cv2.ellipse(m, (W - 1 - r, r), (r, r), 0, -90, 90, 1, -1)
    yield Shape.DELAY, m


def test_classify_masks():
    bad = []
    for want, m in synthetic_shapes():
        got = cvision.classify_mask(m.astype(bool))[0]
        if got != want:
            bad.append((want.value, got.value))
    assert not bad, bad


def _page_with_shapes(outline: bool, noisy: bool) -> tuple[str, list]:
    img = np.full((900, 1400, 3), 255, np.uint8)
    placed = []
    for i, (shape, m) in enumerate(synthetic_shapes()):
        r, c = divmod(i, 5)
        x, y = 60 + c * 260, 60 + r * 260
        if outline:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img[y:y + m.shape[0], x:x + m.shape[1]], cnts, -1, (30, 30, 30), 2)
        else:
            img[y:y + m.shape[0], x:x + m.shape[1]][m > 0] = (196, 114, 68)
        cv2.putText(img, "Label", (x + 30, y + m.shape[0] // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255) if not outline else (0, 0, 0), 1)
        placed.append((shape, BBox(x, y, x + m.shape[1], y + m.shape[0])))
    if noisy:
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
        img = np.clip(img + np.random.default_rng(1).normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    p = str(TMP / f"shapes_{outline}_{noisy}.png")
    cv2.imwrite(p, img)
    return p, placed


def test_detect_shapes_outlined_and_filled():
    for outline in (True, False):
        for noisy in (False, True):
            p, placed = _page_with_shapes(outline, noisy)
            found = cvision.detect_shapes(p)
            ok = 0
            for shape, bb in placed:
                m = max(found, key=lambda s: cvision.iou(s.bbox, bb), default=None)
                if m and cvision.iou(m.bbox, bb) > 0.6 and m.shape == shape:
                    ok += 1
            assert ok / len(placed) >= 0.8, (outline, noisy, ok, len(placed))


def test_vote_shape_overrules_only_reliable():
    found = [cvision.CvShape(BBox(0, 0, 100, 50), Shape.DECISION, 0.92)]
    assert cvision.vote_shape(BBox(2, 1, 99, 50), Shape.PROCESS, found)[0] == Shape.DECISION
    found = [cvision.CvShape(BBox(0, 0, 100, 50), Shape.PROCESS, 0.9)]
    assert cvision.vote_shape(BBox(2, 1, 99, 50), Shape.SUBROUTINE, found)[0] == Shape.SUBROUTINE


def test_detect_grid_with_merge():
    img = np.full((400, 600, 3), 255, np.uint8)
    ys, xs = [20, 100, 180, 260, 340], [20, 200, 380, 560]
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), (0, 0, 0), 2)
    for x in xs:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (0, 0, 0), 2)
    cv2.line(img, (xs[0] + 3, 180), (xs[1] - 3, 180), (255, 255, 255), 4)  # merge rows 1-2 in col 0
    p = str(TMP / "grid.png")
    cv2.imwrite(p, img)
    g = cvision.detect_grid(p)
    assert g and (g.rows, g.cols) == (4, 3), g
    assert g.spans == {(1, 0): (2, 1)}, g.spans


def _text_page() -> np.ndarray:
    img = np.full((1400, 1000, 3), 255, np.uint8)
    for i in range(30):
        cv2.putText(img, "The quick brown fox jumps over the lazy dog 0123", (60, 80 + i * 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return img


def test_deskew_and_quarter_turn():
    page = _text_page()
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    for ang in (-6.0, -2.5, 3.0, 7.0):
        rot = preprocess.deskew(gray, ang)
        est = preprocess.estimate_skew(rot)
        assert abs(est + ang) < 0.5, (ang, est)
    assert preprocess.estimate_quarter_turn(gray) == 0
    assert preprocess.estimate_quarter_turn(cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)) == 90


def test_clean_fixes_skew_and_low_res():
    page = preprocess.deskew(_text_page(), 4.0)
    small = cv2.resize(page, None, fx=0.5, fy=0.5)
    out, info = preprocess.clean(small)
    assert abs(info.skew + 4.0) < 0.6 and info.scale > 1, info


def test_stitch_tables_across_pages():
    from doc2md.markdown import _stitch_tables
    a = Block(BlockKind.TABLE, table=Table([["A", "B"], ["1", "2"]]), page=1)
    b = Block(BlockKind.TABLE, table=Table([["A", "B"], ["3", "4"]]), page=2)
    out = _stitch_tables([a, b])
    assert len(out) == 1 and out[0].table.rows == [["A", "B"], ["1", "2"], ["3", "4"]]


def test_tile_merge_prefers_complete_view():
    from doc2md.agents import _merge_node
    nodes = [Node("n1", "Valid", Shape.PROCESS, BBox(100, 100, 200, 150))]
    nodes = _merge_node(nodes, Node("t1", "Validate order", Shape.DECISION, BBox(98, 99, 201, 152)), truncated=False)
    assert len(nodes) == 1 and nodes[0].label == "Validate order" and nodes[0].shape == Shape.DECISION
    nodes = _merge_node(nodes, Node("t2", "Cut", Shape.PROCESS, BBox(400, 100, 420, 150)), truncated=True)
    assert len(nodes) == 1


def test_retry_then_fallback():
    from doc2md.models import MockVLM

    class Flaky(MockVLM):
        n = 0

        def _generate(self, prompt, images, system, max_tokens):
            self.n += 1
            if self.n < 3:
                raise ConnectionError("503")
            return '{"ok": 1}'
    f = Flaky()
    f.retry_backoff = 0.01
    assert f.ask_json("TASK: X") == {"ok": 1} and f.n == 3

    class Dead(MockVLM):
        def _generate(self, prompt, images, system, max_tokens):
            raise TimeoutError("down")
    d = Dead()
    d.retry_backoff, d.retry_attempts = 0.01, 2
    d.fallback = MockVLM(responder=lambda p, n: '{"ok": 2}')
    assert d.ask_json("TASK: X") == {"ok": 2}


def test_tiles_cover_image():
    ts = cvision.tiles(3000, 2000, 1000)
    assert len(ts) > 4
    for x in range(0, 3000, 97):
        for y in range(0, 2000, 89):
            assert any(t.contains(x, y) for t in ts)


def test_pdf_cell_text_joins_offset_commas():
    from doc2md.loaders.pdf import _chars_to_text
    # "1,060" where the comma glyph comes from another font, a little lower
    cs = [(0, 0, 5, 10, "1", 9), (5.2, 1.5, 7, 11.5, ",", 9), (7, 0, 12, 10, "0", 9),
          (12, 0, 17, 10, "6", 9), (17, 0, 22, 10, "0", 9)]
    assert _chars_to_text(cs) == "1,060"
    cs = [(0, 0, 5, 10, "I", 9), (5, 0, 10, 10, "n", 9), (16, 0, 21, 10, "€", 9)]
    assert _chars_to_text(cs) == "In €"


def test_pdf_reading_order_keeps_columns():
    from doc2md.loaders.pdf import _reading_order
    title = Block(BlockKind.HEADING, text="T", bbox=BBox(0, 0, 900, 40))
    cols = []
    for c in range(3):
        for r in range(4):   # lines 20 high, 4 apart: row gaps smaller than a line
            cols.append(Block(BlockKind.PARAGRAPH, text=f"c{c}r{r}",
                              bbox=BBox(c * 300, 100 + r * 24, c * 300 + 260, 120 + r * 24)))
    out = [b.text for b in _reading_order(cols[::-1] + [title])]
    assert out == ["T"] + [f"c{c}r{r}" for c in range(3) for r in range(4)], out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
