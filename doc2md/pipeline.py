"""Entry point: file in, Markdown + assets + report out."""
from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path
from typing import Optional

import yaml

from . import loaders, markdown
from .agents import Supervisor
from .ir import BlockKind
from .loaders.common import office_to_pdf, render_pdf_pages
from .models import LazyVLM, VisionLM
from .tools import Context, build_tools

log = logging.getLogger(__name__)

# Named choices: `--llm gemma`, `--parser docling`. The weights behind a name are
# whatever serve_vllm.sh started under that served name.
LLMS: dict = {
    "gemma": {"backend": "vllm", "served_name": "gemma", "base_url": "http://localhost:8001/v1",
              "model": "google/gemma-4-31B-it-qat-w4a16-ct"},
    "nemotron": {"backend": "vllm", "served_name": "nemotron", "base_url": "http://localhost:8002/v1",
                 "model": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4"},
}
PAGE_PARSERS: dict = {
    "builtin": {},
    "docling": {"ocr_lang": None, "device": "auto"},
    "nemotron_parse": {"served_name": "nemotron-parse", "base_url": "http://localhost:8003/v1",
                       "model": "nvidia/Nemotron-3.5-Parse", "passes": 2},
}

DEFAULTS: dict = {
    "llm": "gemma",                                # a name in llms
    "llms": LLMS,
    "parser": "builtin",                           # a name in parsers
    "parsers": PAGE_PARSERS,
    "model": {                                     # shared by every llm; keys set here win over llms
        "max_pixels": 1280 * 28 * 28,
        "temperature": 0.1,
        "max_tokens": 4096,
        "thinking": False,                         # let the model reason first: slower, sometimes better
        "thinking_tokens": 8000,
        "cache_dir": ".doc2md_cache",
        "retry_attempts": 4,                       # transient errors: exponential backoff
        "retry_backoff": 2.0,
        "fallback": None,                          # a name in llms, used when this one keeps failing
    },
    "probe_coords": True,                          # measure the model's box convention once per run
    "escalation_model": None,                      # a name in llms, or {"base_url": ..., "model": ...}
    "escalate_below": 0.7,                         # diagram confidence that triggers escalation
    # hard-input machinery
    "clean": {},                                   # preprocess options (deskew, denoise, ...)
    "check_upside_down": True,                     # one small model call per scanned page
    "clean_images": True,
    "min_image_area": 4096,                        # smaller pictures are decoration
    "dedupe_images": True,
    "region_workers": 3,
    "tile_diagrams": True,
    "tile_below_scale": 0.6,                       # tile when the model would see < 60% resolution
    "tile_overlap": 0.18,
    "cv_shapes": True,
    "cv_min_conf": 0.8,
    "mark_boxes": True,                            # id tags on boxes for arrow tracing
    "edge_votes": 2,                               # 1 = one arrow pass, 2 = two passes + compare
    "cv_tables": True,
    "table_rows_per_call": 30,
    "stitch_tables": True,
    "compose_pages": "auto",                       # page-level regrouping: auto | on | off
    "compose_min_blocks": 5,
    "coord_mode": "auto",                          # auto | norm1000 | yx1000 (Gemma) | absolute (Qwen2.5-VL)
    "dpi": 200,
    "scanned_char_threshold": 40,
    "render_office_pages": True,                   # LibreOffice render of DOCX/PPTX for the agents
    "workers": 2,
    "max_review_rounds": 2,
    "review_tables": True,
    "render_for_critic": True,                     # needs mermaid-cli (mmdc) on PATH
    "flow_table_threshold": 0.3,
    "table_flow_output": "both",                   # both | flowchart | table
    "shape_mode": "auto",                          # auto | classic | v11
    "source_comments": True,
    "review_comments": True,
    "embed_diagram_images": False,
    "include_notes": True,
}


def _find_config(path: str) -> Path:
    """The config as given, else next to the project (so `-c config.vllm.yaml`
    works from any folder); a clear message if it is nowhere."""
    p = Path(path).expanduser()
    if p.is_file():
        return p
    tried = [p.resolve()]
    if not p.is_absolute():
        alt = Path(__file__).resolve().parent.parent / p
        if alt.is_file():
            return alt
        tried.append(alt)
    raise FileNotFoundError(f"config file {path!r} not found; looked at: " + ", ".join(map(str, tried)))


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> dict:
    """Defaults < config file < overrides. `llm` and `parser` pick a named entry;
    settings written directly under `model:` win over the entry."""
    user = (yaml.safe_load(_find_config(path).read_text(encoding="utf-8")) or {}) if path else {}
    cfg = copy.deepcopy(DEFAULTS)
    direct: dict = {}
    parser_direct: dict = {}
    for layer in (user, overrides or {}):
        layer = copy.deepcopy(layer)
        _merge(direct, layer.pop("model", None) or {})
        if isinstance(layer.get("parser"), dict):
            own = layer.pop("parser")
            layer["parser"] = own.get("name")
            _merge(parser_direct, {k: v for k, v in own.items() if k != "name"})
        # a config that names a backend or model itself is not asking for the default entry
        if (direct.get("backend") or direct.get("model")) and "llm" not in layer and cfg["llm"] == DEFAULTS["llm"] \
                and "llm" not in user:
            cfg["llm"] = ""
        _merge(cfg, layer)
    return select(cfg, direct, parser_direct)


def select(cfg: dict, model_direct: Optional[dict] = None, parser_direct: Optional[dict] = None) -> dict:
    """Resolve the chosen names into cfg["model"] and cfg["parser"]."""
    name, pname = cfg.get("llm") or "", cfg.get("parser") or "builtin"
    if name and name not in cfg["llms"]:
        raise ValueError(f"unknown llm {name!r}; the config has: {', '.join(cfg['llms'])}")
    if pname not in cfg["parsers"]:
        raise ValueError(f"unknown parser {pname!r}; the config has: {', '.join(cfg['parsers'])}")
    model = copy.deepcopy(cfg["model"])
    _merge(model, cfg["llms"].get(name) or {})
    _merge(model, model_direct or {})
    model["backend"] = model.get("backend") or "vllm"
    # escalation_model / fallback: another entry by name, or settings of their own
    for box, key in ((cfg, "escalation_model"), (model, "fallback")):
        v = box.get(key)
        if isinstance(v, str):
            if v not in cfg["llms"]:
                raise ValueError(f"{key}: unknown llm {v!r}; the config has: {', '.join(cfg['llms'])}")
            box[key] = copy.deepcopy(cfg["llms"][v])
        elif isinstance(v, dict) and v.get("model") and "served_name" not in v:
            box[key] = {**v, "served_name": None}      # not the main model's name
    cfg["model"] = model
    cfg["parser"] = {"name": pname, **copy.deepcopy(cfg["parsers"][pname] or {}), **(parser_direct or {})}
    return cfg


def _merge(a: dict, b: dict) -> None:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        elif v is not None or not isinstance(a.get(k), (dict, int, float)):
            a[k] = v          # null switches a setting off (cache_dir); for sections and numbers it means default


def convert(path: str, out_dir: str, cfg: Optional[dict] = None, vlm: Optional[VisionLM] = None,
            return_doc: bool = False, parser=None) -> dict:
    cfg = cfg or load_config()
    t0 = time.time()
    src = Path(path)
    out = Path(out_dir)
    work = out / f"{src.stem}_files"
    (work / "assets").mkdir(parents=True, exist_ok=True)
    trace = work / "trace.jsonl"
    trace.write_text("", encoding="utf-8")

    doc = loaders.load(str(src), str(work), cfg)

    # Office files: page pictures let the agents see what the XML cannot say
    if doc.kind in ("docx", "pptx") and cfg.get("render_office_pages"):
        pdf = office_to_pdf(str(src), str(work / "render"))
        if pdf:
            pages = render_pdf_pages(pdf, str(work / "pages"), cfg.get("dpi", 200))
            if doc.kind == "pptx":
                for p, (img, w, h) in zip(doc.pages, pages):
                    p.image_path = img
        else:
            log.info("LibreOffice not found: Office pages are not rendered (native extraction still works)")

    if vlm is None:
        vlm = LazyVLM(cfg["model"])
    ctx = Context(cfg=cfg, vlm=vlm, workdir=work, trace_path=trace)
    build_tools(ctx)
    sup = Supervisor(ctx, parser)
    sup.run(doc)

    md_path = out / f"{src.stem}.md"
    markdown.render(doc, str(md_path), cfg)

    report = {
        "input": str(src), "output": str(md_path), "kind": doc.kind, "pages": len(doc.pages),
        "scanned_pages": [p.number for p in doc.pages if p.is_scanned],
        "diagrams": sum(1 for p in doc.pages for b in p.blocks if b.kind == BlockKind.DIAGRAM),
        "tables": sum(1 for p in doc.pages for b in p.blocks if b.kind == BlockKind.TABLE),
        "llm": cfg["model"].get("model"), "parser": sup.parser.name if sup.parser else "builtin",
        "parser_calls": sup.parser.calls if sup.parser else 0,
        "parser_failed_pages": [p.number for p in doc.pages if p.parser_failed],
        "coord_mode": ctx._coord or cfg.get("coord_mode"),
        "model_calls": vlm.calls,
        "tokens": dict(getattr(vlm, "tokens", {}) or {}),
        "opencv": __import__("doc2md.preprocess", fromlist=["cv2"]).cv2 is not None,
        "needs_review": [{"page": b.page, "kind": b.kind.value, "notes": b.review}
                         for p in doc.pages for b in p.blocks if b.review],
        "seconds": round(time.time() - t0, 1),
    }
    (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if return_doc:
        report["document"] = doc
    return report
