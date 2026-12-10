"""Streamlit interface – student question-answering workspace (Section 3.6.2)."""
import os

import streamlit as st

from rag import config
from rag.store import stats
from ui_common import setup_page, sidebar_knowledge_base

setup_page("Ask a Question")

EXAMPLES = [
    "What is the difference between an argument and a parameter?",
    "Why can't you change a character in a string?",
    "What is a p-value?",
    "When should I use Spearman's correlation instead of Pearson's?",
    "What is the capital of Nigeria?",
]


def run_query(question):
    from rag.pipeline import answer
    with st.spinner("Searching the course materials and writing an answer…"):
        try:
            resp = answer(question)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not generate an answer: {e}")
            return
    st.session_state.history.insert(0, resp)


def render_response(resp, expanded=True):
    st.markdown(f"#### {resp.question}")
    if resp.abstained:
        st.warning(resp.answer)
    else:
        st.markdown(resp.answer)
    if resp.sources:
        st.markdown("**Sources:** " + " · ".join(
            f"`{s['document'].rsplit('.', 1)[0]}, p. {s['page']}`" for s in resp.sources))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Retrieval", f"{resp.t_retrieval * 1000:.0f} ms")
    c2.metric("Generation", f"{resp.t_generation:.2f} s")
    c3.metric("Total", f"{resp.t_total:.2f} s")
    c4.metric("Passages used", f"{len(resp.passages)} / {len(resp.candidates)}")
    with st.expander("Verifiable source evidence", expanded=False):
        if not resp.candidates:
            st.write("No passages retrieved.")
        for i, c in enumerate(resp.candidates, start=1):
            m = c["metadata"]
            used = c["score"] >= config.SIM_THRESHOLD
            badge = "✅ used" if used else f"⛔ below threshold ({config.SIM_THRESHOLD})"
            st.markdown(f"**[{i}] {m['source_file'].rsplit('.', 1)[0]} — page {m['page_number']}** · "
                        f"cosine similarity **{c['score']:.3f}** · {badge}")
            st.markdown(f"> {c['text'][:1200].replace(chr(10), ' ')}")
    if resp.model:
        st.caption(f"Model: {resp.model} · temperature {config.TEMPERATURE} · top-k {config.TOP_K}")
    st.divider()


if "history" not in st.session_state:
    st.session_state.history = []

s = stats()
sidebar_knowledge_base(s)

st.title("📚 Course Study Assistant")
st.caption("Ask a question about your course materials. Answers come only from the indexed documents, "
           "with the document and page for every source so you can check them.")

if not config.GEMINI_API_KEY and os.environ.get("RAG_OFFLINE_TEST") != "1":
    st.info("No GEMINI_API_KEY is set, so answers cannot be generated yet. Retrieval still works: "
            "the source passages will be shown. Add the key in your environment (see the setup guide).")

if s["total_chunks"] == 0:
    st.warning("The knowledge base is empty. Add PDFs on the Knowledge Base page or run scripts/build_index.py.")

with st.form("ask", clear_on_submit=True):
    q = st.text_area("Your question", placeholder="e.g. What is the difference between a list and a tuple?",
                     height=90)
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)
if submitted and q.strip():
    run_query(q.strip())

if not st.session_state.history:
    st.markdown("**Try one of these:**")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            run_query(ex)
            st.rerun()

for i, resp in enumerate(st.session_state.history):
    render_response(resp, expanded=(i == 0))
