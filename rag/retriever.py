"""Semantic retrieval (Section 3.5.2): encode the query and return the top-k chunks by cosine similarity."""
import re

from . import config
from .embedder import get_embedder
from .store import get_collection


def clean_query(q):
    return re.sub(r"\s+", " ", q or "").strip()


def retrieve(query, k=None, collection=None):
    """Return candidate tuples (text, metadata, similarity) ranked by descending cosine similarity."""
    k = k or config.TOP_K
    col = collection or get_collection()
    u = get_embedder().encode(clean_query(query))[0]
    res = col.query(query_embeddings=[u.tolist()], n_results=k, include=["documents", "metadatas", "distances"])
    out = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({"text": text, "metadata": meta, "score": round(1.0 - float(dist), 4)})  # cosine distance -> similarity
    return out


def filter_by_threshold(candidates, tau=None):
    tau = config.SIM_THRESHOLD if tau is None else tau
    return [c for c in candidates if c["score"] >= tau]
