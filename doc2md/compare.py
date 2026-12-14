"""Run every model x parser combination on the same files and score them.

  python -m doc2md compare deck.pdf scan.pdf -o out_compare
  python -m doc2md compare deck.pdf --llm gemma --parser docling,builtin
  python -m doc2md compare scans/ --ref references/ --diagrams 6

Combinations whose server is not running are reported and skipped; run the same
command again after starting it and only the missing ones are done. So one GPU
is enough: serve Gemma, compare, serve Nemotron, compare again.

What is scored (only things that can be checked):
  text      share of the PDF text layer's words that reached the Markdown
  numbers   the same, for numbers only
  invented  numbers in the Markdown text and tables that are nowhere in the text layer
  ref       word-level F1 against your own reference Markdown (--ref folder/<name>.md)
  boxes / shapes / arrows   F1 on generated scanned flowcharts (--diagrams N)
Scanned pages have no text layer: use --ref or --diagrams for those.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from .ir import BlockKind, Document
from .models import LazyVLM, ModelSetupError
from .parsers import build_parser
from .parsers.merge import table_text, words
from .pipeline import convert, load_config, select

log = logging.getLogger(__name__)
EXTS = {".pdf", ".docx", ".pptx"}
_NUM = re.compile(r"^\d[\d.,]*%?$")


def _numbers(ws) -> Counter:
    return Counter(w for w in ws if _NUM.match(w))


def _recall(truth: Counter, got: Counter) -> Optional[float]:
    n = sum(truth.values())
    return round(sum(min(c, got[w]) for w, c in truth.items()) / n, 4) if n else None


def _md_words(md: str) -> list[str]:
    md = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
    md = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r" \1 ", md)
    return words(md)


def text_layer(path: str, pages: set[int]) -> Counter:
    """Words of the digital pages, without running headers and footers (every
    combination is right to leave those out)."""
    import pymupdf
    per_page: dict[int, list[tuple[str, bool]]] = {}
    with pymupdf.open(path) as pdf:
        for n, pg in enumerate(pdf, 1):
            if n not in pages:
                continue
            h = pg.rect.height
            per_page[n] = [(b[4], b[3] < 0.1 * h or b[1] > 0.9 * h) for b in pg.get_text("blocks") if b[6] == 0]
    norm = lambda t: re.sub(r"\d+", "#", " ".join(t.split()))  # noqa: E731
    seen = Counter(norm(t) for bl in per_page.values() for t, edge in bl if edge)
    out: Counter = Counter()
    for bl in per_page.values():
        for t, edge in bl:
            if edge and (seen[norm(t)] >= max(3, len(per_page) // 2) or re.fullmatch(r"\s*\d+\s*", t)):
                continue
            out.update(words(t))
    return out


def score(doc: Document, md: str, path: str, ref: Optional[str]) -> dict:
    s: dict = {"text": None, "numbers": None, "invented": None, "ref": None}
    got = Counter(_md_words(md))
    digital = {p.number for p in doc.pages if not p.is_scanned}
    if doc.kind == "pdf" and digital:
        truth = text_layer(path, digital)
        s["text"], s["numbers"] = _recall(truth, got), _recall(_numbers(truth), _numbers(got))
        # what is claimed as document text; picture descriptions are judged by eye
        claimed: Counter = Counter()
        for p in doc.pages:
            for b in p.blocks if p.number in digital else []:
                if b.kind == BlockKind.TABLE:
                    claimed.update(words(table_text(b.table)))
                elif b.kind in (BlockKind.HEADING, BlockKind.PARAGRAPH, BlockKind.LIST_ITEM):
                    claimed.update(words(b.text))
        s["invented"] = sum(c for w, c in _numbers(claimed).items() if w not in truth)
    if ref:
        want = Counter(_md_words(ref))
        hit = sum(min(c, got[w]) for w, c in want.items())
        if hit:
            p, r = hit / sum(got.values()), hit / sum(want.values())
            s["ref"] = round(2 * p * r / (p + r), 4)
        else:
            s["ref"] = 0.0
    return s


def _files(inputs: list[str]) -> list[Path]:
    out: list[Path] = []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS and not f.name.startswith("~$"))
        elif p.suffix.lower() in EXTS and p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"{p}: not found, or not a pdf/docx/pptx")
    return out


def _fingerprint(files: list[Path], cfg: dict, extra) -> str:
    """Old results are reused only for the same files and settings."""
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.resolve()).encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    keep = {k: v for k, v in cfg.items() if k not in ("workers", "region_workers")}
    h.update(json.dumps([keep, extra], sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def run_one(files: list[Path], cfg: dict, out: Path, refs: Optional[Path], diagrams) -> dict:
    vlm = None
    if cfg["model"].get("backend") != "none":
        vlm = LazyVLM(cfg["model"])
        weights = getattr(vlm.ready(), "weights", cfg["model"].get("model"))      # server up?
    else:
        weights = "none"
    parser = build_parser(cfg["parser"])
    if parser:
        parser.ready()
    res: dict = {"status": "ok", "weights": weights, "parser_version": parser.version() if parser else "", "files": {}}
    jobs = [(f, None) for f in files] + ([diagrams] if diagrams else [])
    for f, specs in jobs:
        try:
            r = convert(str(f), str(out), cfg, return_doc=True,
                        vlm=LazyVLM(cfg["model"]) if vlm is not None else None,
                        parser=build_parser(cfg["parser"]))
        except ModelSetupError:
            raise
        except Exception as e:  # noqa: BLE001 - one file must not end the comparison
            log.exception("%s failed", f)
            res["files"][f.name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        doc = r.pop("document")
        if specs is None:
            rp = refs / f"{f.stem}.md" if refs else None
            sc = score(doc, Path(r["output"]).read_text(encoding="utf-8"), str(f),
                       rp.read_text(encoding="utf-8") if rp and rp.is_file() else None)
        else:
            from .bench import score_document
            sc = {"graph": score_document(doc, specs)}
        failed = sum("failed" in n for x in r["needs_review"] for n in x["notes"])
        res["files"][f.name] = {**sc, "pages": r["pages"], "seconds": r["seconds"], "diagrams": r["diagrams"],
                                "tables": r["tables"], "review": len(r["needs_review"]), "failed_regions": failed,
                                "parser_failed_pages": r["parser_failed_pages"], "model_calls": r["model_calls"],
                                "parser_calls": r["parser_calls"], "tokens": r["tokens"],
                                "coord_mode": r["coord_mode"], "output": r["output"]}
    return res


GRAPH = (("boxes", "node_f1"), ("shapes", "shape_accuracy"), ("arrows", "edge_f1"))


def totals(res: dict) -> dict:
    fs = [f for f in res["files"].values() if "error" not in f]
    mean = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
    t = {k: mean([f[k] for f in fs if f.get(k) is not None]) for k in ("text", "numbers", "ref")}
    graphs = [f["graph"] for f in fs if f.get("graph")]
    for name, key in GRAPH:
        t[name] = mean([g[key] for g in graphs if g.get(key) is not None])
    inv = [f["invented"] for f in fs if f.get("invented") is not None]
    t["invented"] = sum(inv) if inv else None
    pages = sum(f["pages"] for f in fs)
    t["seconds_per_page"] = round(sum(f["seconds"] for f in fs) / pages, 1) if pages else None
    for k in ("review", "failed_regions", "model_calls"):
        t[k] = sum(f[k] for f in fs)
    t["parser_failed"] = sum(len(f["parser_failed_pages"]) for f in fs)
    t["files_failed"] = len(res["files"]) - len(fs)
    checked = [t[k] for k in ("text", "numbers", "ref", "boxes", "shapes", "arrows") if t[k] is not None]
    t["score"] = mean(checked)
    return t


def report(results: dict, order: list[str]) -> str:
    pct = lambda v: "–" if v is None else f"{v:.1%}"  # noqa: E731
    num = lambda v: "–" if v is None else str(v)  # noqa: E731
    ok = [n for n in order if results.get(n, {}).get("status") == "ok"]
    ok.sort(key=lambda n: (-(results[n]["total"]["score"] or 0), results[n]["total"]["seconds_per_page"] or 0))
    cols = [(h, k, f) for h, k, f in (
        ("Score", "score", pct), ("Text found", "text", pct), ("Numbers found", "numbers", pct),
        ("Invented numbers", "invented", num), ("Match to reference", "ref", pct), ("Boxes", "boxes", pct),
        ("Shapes", "shapes", pct), ("Arrows", "arrows", pct), ("To review", "review", num),
        ("Failed regions", "failed_regions", num), ("Parser fallbacks (pages)", "parser_failed", num),
        ("Files failed", "files_failed", num), ("Seconds/page", "seconds_per_page", num),
        ("Model calls", "model_calls", num))
        if k in ("score", "review", "seconds_per_page") or any(results[n]["total"].get(k) for n in ok)
        or ((f is pct or k == "invented") and any(results[n]["total"].get(k) is not None for n in ok))]
    lines = ["# Comparison of model and parser combinations", ""]
    if ok:
        lines += ["| Combination | " + " | ".join(h for h, *_ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        lines += [f"| {n} | " + " | ".join(f(results[n]["total"].get(k)) for _, k, f in cols) + " |" for n in ok]
        lines += ["", "Score is the plain average of the checked percentages in its row. Small differences "
                  "(under about 1 point) on a few files mean nothing: read the Markdown side by side as well.", ""]
        if not any(results[n]["total"].get(k) is not None for n in ok for k in ("ref", "boxes")):
            lines += ["**This score does not rank the models.** On digital PDFs the text comes from the file itself, so "
                      "it mostly measures the parser. To score how well a model reads diagrams and scans, add "
                      "`--diagrams 6` (generated flowcharts with known answers) or `--ref` (your own checked "
                      "Markdown).", ""]
        if len({results[n]["total"]["files_failed"] for n in ok}) > 1:
            lines += ["**Some combinations failed on some files, so their averages cover fewer files.**", ""]
        lines += ["## What ran", ""]
        for n in ok:
            r = results[n]
            lines.append(f"- **{n}**: model `{r['weights']}`"
                         + (f", parser `{r['parser_version']}`" if r["parser_version"] else ""))
        lines += ["", "## Files", ""]
        for n in ok:
            for f, d in results[n]["files"].items():
                lines.append(f"- {n} / {f}: " + (f"FAILED: {d['error']}" if "error" in d else
                             f"[Markdown]({Path(n).as_posix()}/{Path(d['output']).name.replace(' ', '%20')}), "
                             f"{d['diagrams']} diagrams, {d['tables']} tables, {d['seconds']}s"))
    rest = [n for n in order if results.get(n, {}).get("status") != "ok"]
    if rest:
        lines += ["", "## Not run", ""] + [f"- **{n}**: {results.get(n, {}).get('reason', 'not run yet')}" for n in rest]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="doc2md compare", description="Score every model x parser combination")
    ap.add_argument("inputs", nargs="*", help="files or folders")
    ap.add_argument("-o", "--out", default="out_compare")
    ap.add_argument("-c", "--config")
    ap.add_argument("--llm", help="comma-separated entries (default: all in the config); none = no model")
    ap.add_argument("--parser", help="comma-separated entries (default: all in the config)")
    ap.add_argument("--ref", help="folder with your reference Markdown, <file name>.md")
    ap.add_argument("--diagrams", type=int, default=0, help="also score N generated scanned flowcharts")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    ap.add_argument("--rerun", action="store_true", help="ignore earlier results")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        base = load_config(a.config)
        files = _files(a.inputs)
        if not files and not a.diagrams:
            raise ValueError("give at least one file, or --diagrams N")
        dup = [s for s, c in Counter(f.stem for f in files).items() if c > 1]
        if dup:
            raise ValueError(f"files with the same name would overwrite each other: {', '.join(dup)}")
        if a.ref and not Path(a.ref).is_dir():
            raise FileNotFoundError(f"reference folder {a.ref} not found")
        llms = a.llm.split(",") if a.llm else list(base["llms"])
        parsers = a.parser.split(",") if a.parser else list(base["parsers"])
        combos = {}
        for m in llms:
            for p in parsers:
                cfg = copy.deepcopy(base)
                cfg.update(llm="" if m == "none" else m, parser=p)
                # shared settings only: the entry decides the model
                for k in ("backend", "model", "base_url", "served_name", "api_key"):
                    cfg["model"].pop(k, None)
                cfg = select(cfg, {"backend": "none"} if m == "none" else None)
                cfg["model"]["cache_dir"] = None            # cached answers would make the times meaningless
                combos[f"{m}+{p}"] = cfg
    except (FileNotFoundError, ValueError) as e:
        print(f"doc2md compare: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    diagrams = None
    if a.diagrams:
        from .bench import scanned_samples
        diagrams = scanned_samples(a.diagrams, a.difficulty, out / "_diagrams")
    store = out / "results.json"
    results = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}
    for name, cfg in combos.items():
        fp = _fingerprint(files, cfg, [a.ref, a.diagrams, a.difficulty])
        old = results.get(name, {})
        if old.get("status") == "ok" and old.get("fingerprint") == fp and not a.rerun:
            print(f"{name}: already done")
            continue
        print(f"{name}: running ...", flush=True)
        t = time.time()
        try:
            r = run_one(files, cfg, out / name, Path(a.ref) if a.ref else None, diagrams)
            r["total"] = totals(r)
            print(f"{name}: done in {time.time() - t:.0f}s")
        except ModelSetupError as e:
            r = {"status": "skipped", "reason": str(e)}
            print(f"{name}: skipped: {e}", file=sys.stderr)
        results[name] = {**r, "fingerprint": fp}
        store.write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(report(results, list(combos)), encoding="utf-8")
    print("\n" + report(results, list(combos)))
    print(f"Summary: {out / 'summary.md'}")
    return 0 if any(results[n]["status"] == "ok" for n in combos) else 1


if __name__ == "__main__":
    raise SystemExit(main())
