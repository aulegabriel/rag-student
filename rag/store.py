"""Persistent vector store (ChromaDB, cosine space) and knowledge-base management."""
import os
import threading

import chromadb
from chromadb.config import Settings

from . import config
from .embedder import get_embedder
from .ingest import chunk_document

_lock = threading.Lock()
_clients = {}


def get_collection(path=None, name=None, create=True):
    path = path or config.CHROMA_DIR
    name = name or config.COLLECTION
    with _lock:
        client = _clients.get(path)
        if client is None:
            os.makedirs(path, exist_ok=True)
            client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
            _clients[path] = client
    if create:
        return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"},
                                               embedding_function=None)
    return client.get_collection(name=name, embedding_function=None)


def add_document(pdf_path, collection=None, chunk_size=None, chunk_overlap=None, batch=128):
    col = collection or get_collection()
    remove_document(os.path.basename(pdf_path), col)
    chunks = chunk_document(pdf_path, chunk_size, chunk_overlap)
    emb = get_embedder()
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vecs = emb.encode([c["text"] for c in part])
        col.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                metadatas=[c["metadata"] for c in part], embeddings=vecs.tolist())
    return len(chunks)


def remove_document(source_file, collection=None):
    col = collection or get_collection()
    col.delete(where={"source_file": source_file})


def build_index(docs_dir=None, path=None, name=None, chunk_size=None, chunk_overlap=None, reset=True, log=print):
    docs_dir = docs_dir or config.DOCS_DIR
    path = path or config.CHROMA_DIR
    name = name or config.COLLECTION
    if reset:
        client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
        try:
            client.delete_collection(name)
        except Exception:  # noqa: BLE001
            pass
        _clients.pop(path, None)
    col = get_collection(path, name)
    total = 0
    for f in sorted(os.listdir(docs_dir)):
        if f.lower().endswith(".pdf"):
            n = add_document(os.path.join(docs_dir, f), col, chunk_size, chunk_overlap)
            log(f"Indexed {f}: {n} chunks")
            total += n
    return total


def stats(collection=None):
    col = collection or get_collection()
    data = col.get(include=["metadatas"])
    docs = {}
    for m in data["metadatas"]:
        d = docs.setdefault(m["source_file"], {"chunks": 0, "pages": set()})
        d["chunks"] += 1
        d["pages"].add(m["page_number"])
    return {"total_chunks": len(data["ids"]),
            "documents": {k: {"chunks": v["chunks"], "pages": len(v["pages"])} for k, v in sorted(docs.items())}}
