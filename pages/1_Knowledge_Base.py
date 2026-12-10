"""System Administrator page: upload, remove and re-index course PDFs (use case in Figure 3.4)."""
import os
import re
import time

import streamlit as st

from rag import config
from rag.store import add_document, remove_document, stats, build_index
from ui_common import setup_page, sidebar_knowledge_base

setup_page("Knowledge Base")
sidebar_knowledge_base(stats())
st.title("🗂️ Knowledge Base Management")
st.caption("For the system administrator: add or remove approved course PDFs. "
           "Each upload is extracted page by page, split into chunks, embedded and stored in ChromaDB.")

if not st.session_state.get("admin_ok"):
    pw = st.text_input("Administrator password", type="password")
    if st.button("Sign in"):
        if pw == config.ADMIN_PASSWORD:
            st.session_state.admin_ok = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()

s = stats()
st.subheader("Indexed documents")
if s["documents"]:
    st.dataframe([{"Document": d, "Pages indexed": v["pages"], "Chunks": v["chunks"]} for d, v in s["documents"].items()],
                 use_container_width=True, hide_index=True)
else:
    st.write("No documents yet.")

st.subheader("Add course PDFs")
files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
if files and st.button("Upload and index", type="primary"):
    os.makedirs(config.DOCS_DIR, exist_ok=True)
    for f in files:
        name = re.sub(r"[^\w .()-]", "_", os.path.basename(f.name))
        path = os.path.join(config.DOCS_DIR, name)
        with open(path, "wb") as fh:
            fh.write(f.getbuffer())
        t = time.time()
        with st.spinner(f"Indexing {name}…"):
            n = add_document(path)
        st.success(f"{name}: {n} chunks indexed in {time.time() - t:.1f} s")
    st.rerun()

st.subheader("Remove a document")
if s["documents"]:
    doc = st.selectbox("Document", list(s["documents"].keys()))
    if st.button("Remove from knowledge base"):
        remove_document(doc)
        p = os.path.join(config.DOCS_DIR, doc)
        if os.path.exists(p):
            os.remove(p)
        st.success(f"Removed {doc}")
        st.rerun()

st.subheader("Rebuild the whole index")
st.caption(f"Re-processes every PDF in the documents folder with chunk size {config.CHUNK_SIZE} "
           f"and overlap {config.CHUNK_OVERLAP} tokens.")
if st.button("Rebuild index"):
    with st.spinner("Rebuilding…"):
        n = build_index(log=lambda *_: None)
    st.success(f"Rebuilt: {n} chunks")
    st.rerun()
