"""Technical evaluation results (Section 3.7)."""
import json
import os

import pandas as pd
import streamlit as st

from rag import config
from rag.store import stats
from ui_common import setup_page, sidebar_knowledge_base

setup_page("Evaluation")
sidebar_knowledge_base(stats())
RES = os.path.join(config.ROOT, "eval", "results")
st.title("📊 Technical Evaluation")
st.caption("Benchmark of 55 questions from the indexed course PDFs: factual recall, conceptual explanation, "
           "multi-paragraph synthesis, and out-of-scope questions.")

rpath = os.path.join(RES, "retrieval_results.json")
if os.path.exists(rpath):
    r = json.load(open(rpath))
    st.header("1. Retrieval relevance")
    rows = []
    for c, e in r["chunk_configs"].items():
        s = e["by_k"]["4"]
        rows.append({"Chunk size (tokens)": int(c), "Overlap": e["overlap"], "Chunks": e["n_chunks"],
                     "Context Precision@4": round(s["context_precision"], 3), "MRR": round(s["mrr"], 3),
                     "Hit rate@4": round(s["hit_rate"], 3),
                     "Retrieval latency (ms)": round(e["retrieval_latency_ms"]["mean"], 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    cur = r["chunk_configs"].get(str(config.CHUNK_SIZE))
    if cur:
        st.subheader(f"Similarity threshold τ (chunk size {config.CHUNK_SIZE})")
        th = pd.DataFrame([{"τ": t["tau"], "Answerable questions kept": t["answerable_retained"],
                            "Out-of-scope questions rejected": t["out_of_scope_rejected"]} for t in cur["thresholds_k4"]])
        st.line_chart(th.set_index("τ"))
        st.subheader("By question type (k = 4)")
        st.dataframe(pd.DataFrame([{"Type": t, **{k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}}
                                   for t, d in cur["by_type_k4"].items()]), hide_index=True, use_container_width=True)
else:
    st.info("Run `python -m eval.retrieval_eval` to produce retrieval results.")

gpath = os.path.join(RES, "generation_results.json")
st.header("2. Answer accuracy, grounding and response time")
if os.path.exists(gpath):
    g = json.load(open(gpath))
    s = g["summary"]
    c = st.columns(4)
    c[0].metric("Answer accuracy", f"{s['answer_accuracy'] * 100:.1f}%")
    c[1].metric("Source grounding", f"{s['grounding'] * 100:.1f}%")
    c[2].metric("Correct abstention", f"{s['abstention_accuracy'] * 100:.1f}%")
    c[3].metric("Mean response time", f"{s['latency_total_mean']:.2f} s")
    st.dataframe(pd.DataFrame(g["per_question"])[["id", "type", "accuracy", "grounding", "abstained", "t_retrieval",
                                                  "t_generation", "t_total"]], hide_index=True, use_container_width=True)
    st.download_button("Download full results (JSON)", json.dumps(g, indent=2), "generation_results.json")
else:
    st.info("No generation results yet. Run the benchmark below (needs GEMINI_API_KEY), or run "
            "`python -m eval.run_eval` on your computer.")

st.header("3. Run the full benchmark")
st.caption("Runs all 55 questions through the live system and grades each answer. It takes about 10–15 minutes "
           "because it pauses between requests to respect Gemini's free-tier limits. Keep this tab open.")
if not config.GEMINI_API_KEY:
    st.warning("GEMINI_API_KEY is not set, so the benchmark cannot run here.")
else:
    pw = st.text_input("Administrator password", type="password", key="bench_pw")
    if st.button("Run benchmark", type="primary"):
        if pw != config.ADMIN_PASSWORD:
            st.error("Incorrect password.")
        else:
            from eval.run_eval import run
            bar = st.progress(0.0, text="Starting…")
            log = st.empty()

            def progress(i, n, row):
                bar.progress(i / n, text=f"Question {i} of {n}: {row['id']}")
                log.write(f"{row['id']}: accuracy {row['accuracy']}, grounding {row['grounding']}, "
                          f"abstained {row['abstained']}, {row['t_total']:.2f} s")

            with st.spinner("Running benchmark…"):
                run(progress=progress, extra_out=[os.path.join(config.ROOT, "static", "generation_results.json")])
            st.success("Benchmark finished.")
            st.rerun()
