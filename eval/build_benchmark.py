"""Turn benchmark_spec.py into eval/benchmark.json by locating each anchor passage in the PDFs.

    python -m eval.build_benchmark
"""
import json
import os
import re

from rag import config
from rag.ingest import extract_pages, is_listing_page, clean_text
from eval.benchmark_spec import QUESTIONS

OUT = os.path.join(os.path.dirname(__file__), "benchmark.json")


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).lower()


def main():
    pages = {}
    for f in os.listdir(config.DOCS_DIR):
        if f.lower().endswith(".pdf"):
            pages[f] = [(n, norm(clean_text(t))) for n, t in extract_pages(os.path.join(config.DOCS_DIR, f))
                        if not is_listing_page(t)]
    items, problems = [], []
    for qid, qtype, question, doc, anchors, reference in QUESTIONS:
        rel = []
        for a in anchors:
            hits = [n for n, t in pages[doc] if norm(a) in t]
            if not hits:
                problems.append(f"{qid}: anchor not found: {a!r}")
            rel.extend(hits)
        items.append({"id": qid, "type": qtype, "question": question, "document": doc,
                      "relevant_pages": sorted(set(rel)), "reference_answer": reference})
    with open(OUT, "w") as fh:
        json.dump(items, fh, indent=2)
    print(f"Wrote {len(items)} questions to {OUT}")
    for p in problems:
        print("WARNING", p)


if __name__ == "__main__":
    main()
