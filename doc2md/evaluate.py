"""Accuracy scoring for extracted diagrams and tables.

Graph scoring matches predicted nodes to ground-truth nodes by label text
(fuzzy, one-to-one, best pairs first), then scores:
  node precision / recall / F1, shape accuracy on matched nodes,
  edge precision / recall / F1 (direction matters), edge-label accuracy.
"""
from __future__ import annotations

import difflib
import re
from typing import Optional

from .ir import Graph, Table


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s?]", "", (s or "").lower())).strip()


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def match_nodes(gt: Graph, pred: Graph, min_sim: float = 0.75) -> dict[str, str]:
    """gt id -> pred id."""
    pairs = []
    for g in gt.nodes:
        for p in pred.nodes:
            s = difflib.SequenceMatcher(None, _norm(g.label), _norm(p.label)).ratio()
            if s >= min_sim:
                pairs.append((s, g.id, p.id))
    pairs.sort(reverse=True)
    used_g, used_p, m = set(), set(), {}
    for s, g, p in pairs:
        if g in used_g or p in used_p:
            continue
        m[g] = p
        used_g.add(g)
        used_p.add(p)
    return m


def score_graph(gt: Graph, pred: Optional[Graph]) -> dict:
    if pred is None:
        pred = Graph()
    m = match_nodes(gt, pred)
    np_, ng = len(pred.nodes), len(gt.nodes)
    tp = len(m)
    node_p, node_r = (tp / np_ if np_ else 0.0), (tp / ng if ng else 1.0)
    shape_ok = sum(1 for g in gt.nodes if g.id in m and pred.node(m[g.id]).shape == g.shape)
    inv = {v: k for k, v in m.items()}
    gt_edges = {(e.source, e.target): e for e in gt.edges}
    pred_edges = {}
    for e in pred.edges:
        if e.source in inv and e.target in inv:
            pred_edges[(inv[e.source], inv[e.target])] = e
    etp = len(set(gt_edges) & set(pred_edges))
    edge_p = etp / len(pred.edges) if pred.edges else (1.0 if not gt.edges else 0.0)
    edge_r = etp / len(gt.edges) if gt.edges else 1.0
    labelled = [k for k, e in gt_edges.items() if e.label and k in pred_edges]
    lab_ok = sum(1 for k in labelled if _norm(gt_edges[k].label) == _norm(pred_edges[k].label))
    confusions: dict[str, int] = {}
    for g in gt.nodes:
        if g.id in m:
            ps = pred.node(m[g.id]).shape
            if ps != g.shape:
                k = f"{g.shape.value}->{ps.value}"
                confusions[k] = confusions.get(k, 0) + 1
    return {
        "nodes_gt": ng, "nodes_pred": np_,
        "node_precision": round(node_p, 3), "node_recall": round(node_r, 3),
        "node_f1": round(_f1(node_p, node_r), 3),
        "shape_accuracy": round(shape_ok / tp, 3) if tp else 0.0,
        "edges_gt": len(gt.edges), "edges_pred": len(pred.edges),
        "edge_precision": round(edge_p, 3), "edge_recall": round(edge_r, 3),
        "edge_f1": round(_f1(edge_p, edge_r), 3),
        "edge_label_accuracy": round(lab_ok / len(labelled), 3) if labelled else None,
        "shape_confusions": confusions,
    }


def score_table(gt: Table, pred: Optional[Table]) -> dict:
    if pred is None:
        return {"cell_accuracy": 0.0, "shape_match": False}
    gr, pr = gt.rows, pred.rows
    same_shape = len(gr) == len(pr) and all(len(a) == len(b) for a, b in zip(gr, pr))
    total = ok = 0
    for r, row in enumerate(gr):
        for c, cell in enumerate(row):
            if cell is None:
                continue
            total += 1
            pc = pr[r][c] if r < len(pr) and c < len(pr[r]) else None
            if _norm(cell or "") == _norm(pc or ""):
                ok += 1
    return {"cell_accuracy": round(ok / total, 3) if total else 1.0, "shape_match": same_shape,
            "merges_match": gt.spans == pred.spans}


def summarize(scores: list[dict]) -> dict:
    keys = [k for k in scores[0] if isinstance(scores[0][k], (int, float)) and not isinstance(scores[0][k], bool)] \
        if scores else []
    out = {}
    for k in keys:
        vals = [s[k] for s in scores if isinstance(s.get(k), (int, float))]
        if vals:
            out[k] = round(sum(vals) / len(vals), 3)
    conf: dict[str, int] = {}
    for s in scores:
        for k, v in (s.get("shape_confusions") or {}).items():
            conf[k] = conf.get(k, 0) + v
    if conf:
        out["shape_confusions"] = dict(sorted(conf.items(), key=lambda kv: -kv[1]))
    out["n"] = len(scores)
    return out
