"""doc2md CLI.

  python -m doc2md input.pdf [more files or folders] -o out/ [--llm gemma] [--parser docling]
  python -m doc2md compare input.pdf -o out_compare/          every model x parser combination
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .models import ModelSetupError
from .pipeline import convert, load_config

EXTS = {".pdf", ".docx", ".pptx"}


def _tok(r: dict) -> str:
    t = r.get("tokens") or {}
    return f", {t['input']:,} in / {t['output']:,} out tokens" if t.get("input") else ""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare"]:
        from .compare import main as compare_main
        return compare_main(argv[1:])
    ap = argparse.ArgumentParser(prog="doc2md", description="PDF / DOCX / PPTX -> Markdown with Mermaid diagrams")
    ap.add_argument("inputs", nargs="+", help="files or folders")
    ap.add_argument("-o", "--out", default="out", help="output folder (default: out)")
    ap.add_argument("-c", "--config", help="YAML config (see config.example.yaml)")
    ap.add_argument("--llm", help="model entry in the config: gemma (default) or nemotron")
    ap.add_argument("--parser", help="page parser: builtin (default), docling or nemotron_parse")
    ap.add_argument("--thinking", action="store_true", default=None, help="let the model reason before answering")
    ap.add_argument("--backend", choices=["vllm", "hf_inference", "transformers", "mock", "none"])
    ap.add_argument("--model", help="Hugging Face model id; with --base-url, the model that server must serve")
    ap.add_argument("--base-url", help="vLLM server, e.g. http://localhost:8001/v1")
    ap.add_argument("--shape-mode", choices=["auto", "classic", "v11"])
    ap.add_argument("--rounds", type=int, help="max critic/fix rounds per diagram")
    ap.add_argument("--workers", type=int)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    model = {"backend": a.backend, "model": a.model, "base_url": a.base_url, "thinking": a.thinking,
             "served_name": a.model}      # --model names what must be running, whatever the entry says
    over = {k: v for k, v in {"model": {k: v for k, v in model.items() if v is not None}, "llm": a.llm,
                              "parser": a.parser, "shape_mode": a.shape_mode, "max_review_rounds": a.rounds,
                              "workers": a.workers}.items() if v}
    try:
        cfg = load_config(a.config, over)
    except (FileNotFoundError, ValueError) as e:
        print(f"doc2md: {e}", file=sys.stderr)
        return 2

    files: list[Path] = []
    for i in a.inputs:
        p = Path(i)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS and not f.name.startswith("~$"))
        elif p.suffix.lower() in EXTS:
            files.append(p)
        else:
            print(f"skip {p}: not pdf/docx/pptx", file=sys.stderr)
    rc = 0
    for f in files:
        try:
            r = convert(str(f), a.out, cfg)
            flag = f"  ({len(r['needs_review'])} item(s) to review)" if r["needs_review"] else ""
            print(f"{f} -> {r['output']}  [{r['diagrams']} diagrams, {r['tables']} tables, "
                  f"{r['model_calls']} model calls{_tok(r)}, {r['parser']} parser, {r['seconds']}s]{flag}")
            if r["parser_failed_pages"]:
                print(f"  parser failed on page(s) {r['parser_failed_pages']}: built-in reading used there",
                      file=sys.stderr)
            if a.verbose:
                print(json.dumps(r, indent=2))
        except ModelSetupError as e:
            print(f"{f}: STOPPED: {e}", file=sys.stderr)
            return 2   # every further file would fail the same way
        except Exception as e:  # noqa: BLE001
            logging.exception("failed: %s", f)
            print(f"{f}: FAILED: {e}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
