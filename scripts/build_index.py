"""Build (or rebuild) the vector index from every PDF in data/docs.

    python scripts/build_index.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag import config  # noqa: E402
from rag.store import build_index, stats  # noqa: E402

if __name__ == "__main__":
    t = time.time()
    n = build_index()
    s = stats()
    print(f"\nIndexed {n} chunks from {len(s['documents'])} documents in {time.time() - t:.1f}s "
          f"(chunk size {config.CHUNK_SIZE} tokens, overlap {config.CHUNK_OVERLAP})")
    for d, v in s["documents"].items():
        print(f"  {d}: {v['pages']} pages, {v['chunks']} chunks")
