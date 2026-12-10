"""Shared layout pieces for the Streamlit pages."""
import os

import streamlit as st

from rag import config


def setup_page(title):
    st.set_page_config(page_title=f"{title} · RAG Study Assistant", page_icon="📚", layout="wide")
    st.markdown("""<style>
      .block-container {padding-top: 2rem; max-width: 1150px;}
      [data-testid="stMetricValue"] {font-size: 1.25rem;}
      blockquote {font-size: 0.9rem; color: #374151;}
    </style>""", unsafe_allow_html=True)


def sidebar_knowledge_base(s):
    with st.sidebar:
        st.markdown("### 📂 Knowledge base")
        if not s["documents"]:
            st.write("No documents indexed.")
        for doc, v in s["documents"].items():
            st.markdown(f"**{doc.rsplit('.', 1)[0]}**  \n{v['pages']} pages · {v['chunks']} chunks")
        st.metric("Indexed text chunks", f"{s['total_chunks']:,}")
        st.markdown("### ⚙️ Retrieval settings")
        st.markdown(
            f"- Embedding model: all-MiniLM-L6-v2\n"
            f"- Chunk size / overlap: {config.CHUNK_SIZE} / {config.CHUNK_OVERLAP} tokens\n"
            f"- Top-k: {config.TOP_K}\n"
            f"- Similarity threshold τ: {config.SIM_THRESHOLD}\n"
            f"- LLM: Gemini ({config.GEMINI_MODELS[0]})\n"
            f"- Temperature: {config.TEMPERATURE}")
        if os.environ.get("RAG_OFFLINE_TEST") == "1":
            st.warning("Offline test mode: no language model is called.")
