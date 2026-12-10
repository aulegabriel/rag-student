"""Retrieval evaluation (Section 3.7, first dimension): Context Precision@k, MRR, hit rate, threshold
analysis for abstention, and retrieval latency. Also compares chunk sizes (iterative refinement).

    python -m eval.retrieval_eval
"""
import json
import os
import statistics
import time

import numpy as np

from rag import config
from rag.store import build_index, get_collection
from rag.retriever import retrieve

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
BENCH = os.path.join(HERE, "benchmark.json")
CHUNK_CONFIGS = [(128, 20), (250, 40), (500, 80)]      # (C, O) in tokens; 500/80 is the Chapter 3 design
THRESHOLDS = [round(x, 2) for x in np.arange(0.20, 0.61, 0.05)]
K_VALUES = [1, 2, 3, 4, 5, 8]


def is_relevant(c, q):
    m = c["metadata"]
    return m["source_file"] == q["document"] and m["page_number"] in q["relevant_pages"]


def evaluate_collection(col, bench, k_max=8):
    rows = []
    for q in bench:
        t0 = time.perf_counter()
        cands = retrieve(q["question"], k=k_max, collection=col)
        dt = time.perf_counter() - t0
        flags = [is_relevant(c, q) for c in cands] if q["type"] != "out_of_scope" else [False] * len(cands)
        first = next((i + 1 for i, f in enumerate(flags) if f), None)
        rows.append({"id": q["id"], "type": q["type"], "scores": [c["score"] for c in cands], "relevant": flags,
                     "first_relevant_rank": first, "latency": dt,
                     "top": [(c["metadata"]["source_file"], c["metadata"]["page_number"], c["score"]) for c in cands[:4]]})
    return rows


def summarise(rows, k=4, tau=None):
    ans = [r for r in rows if r["type"] != "out_of_scope"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    out = {"k": k,
           "context_precision": float(np.mean([sum(r["relevant"][:k]) / k for r in ans])),
           "mrr": float(np.mean([1 / r["first_relevant_rank"] if r["first_relevant_rank"] and r["first_relevant_rank"] <= k else 0 for r in ans])),
           "hit_rate": float(np.mean([any(r["relevant"][:k]) for r in ans])),
           "mean_top1_score_answerable": float(np.mean([r["scores"][0] for r in ans])),
           "mean_top1_score_out_of_scope": float(np.mean([r["scores"][0] for r in oos])) if oos else None}
    if tau is not None:
        kept = [[s >= tau for s in r["scores"][:k]] for r in ans]
        # precision of what is actually passed to the LLM after the threshold filter
        prec_after = [sum(f for f, keep in zip(r["relevant"][:k], kk) if keep) / max(1, sum(kk))
                      for r, kk in zip(ans, kept) if sum(kk)]
        out.update({
            "tau": tau,
            "context_precision_after_threshold": float(np.mean(prec_after)) if prec_after else 0.0,
            "answerable_retained": float(np.mean([any(kk) for kk in kept])),
            "out_of_scope_rejected": float(np.mean([r["scores"][0] < tau for r in oos])) if oos else None,
        })
    return out


def by_type(rows, k=4):
    out = {}
    for t in ["factual", "conceptual", "synthesis"]:
        sub = [r for r in rows if r["type"] == t]
        if sub:
            s = summarise(sub, k)
            out[t] = {"n": len(sub), "context_precision": s["context_precision"], "mrr": s["mrr"], "hit_rate": s["hit_rate"]}
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    bench = json.load(open(BENCH))
    report = {"n_questions": len(bench),
              "n_by_type": {t: sum(q["type"] == t for q in bench) for t in ["factual", "conceptual", "synthesis", "out_of_scope"]},
              "chunk_configs": {}}
    for size, overlap in CHUNK_CONFIGS:
        path = os.path.join(config.ROOT, "data", f"chroma_eval_{size}")
        n = build_index(path=path, chunk_size=size, chunk_overlap=overlap, log=lambda *_: None)
        col = get_collection(path)
        rows = evaluate_collection(col, bench)
        lat = [r["latency"] * 1000 for r in rows]
        entry = {"chunk_size": size, "overlap": overlap, "n_chunks": n,
                 "by_k": {k: summarise(rows, k) for k in K_VALUES},
                 "by_type_k4": by_type(rows, 4),
                 "thresholds_k4": [summarise(rows, 4, t) for t in THRESHOLDS],
                 "retrieval_latency_ms": {"mean": statistics.mean(lat), "median": statistics.median(lat),
                                          "p95": float(np.percentile(lat, 95))},
                 "per_question": rows}
        report["chunk_configs"][str(size)] = entry
        s = entry["by_k"][4]
        print(f"C={size:<4} O={overlap:<3} chunks={n:<5} P@4={s['context_precision']:.3f} MRR={s['mrr']:.3f} "
              f"Hit@4={s['hit_rate']:.3f} top1 in/out={s['mean_top1_score_answerable']:.3f}/{s['mean_top1_score_out_of_scope']:.3f} "
              f"lat={entry['retrieval_latency_ms']['mean']:.1f}ms")
    with open(os.path.join(RESULTS, "retrieval_results.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print("Saved eval/results/retrieval_results.json")


if __name__ == "__main__":
    main()
