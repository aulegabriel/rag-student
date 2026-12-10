"""Algorithm 3.1 – Grounded academic question answering via RAG."""
import os
import time
from dataclasses import dataclass, field

from . import config
from .retriever import retrieve, filter_by_threshold, clean_query
from .generator import build_prompt, get_generator, OfflineTestGenerator


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list = field(default_factory=list)      # deduplicated (document, page)
    passages: list = field(default_factory=list)     # retained chunks with scores
    candidates: list = field(default_factory=list)   # all top-k before threshold
    abstained: bool = False
    t_retrieval: float = 0.0
    t_generation: float = 0.0
    t_total: float = 0.0
    model: str = ""


def deduplicate_metadata(passages):
    seen, out = set(), []
    for p in passages:
        key = (p["metadata"]["source_file"], p["metadata"]["page_number"])
        if key not in seen:
            seen.add(key)
            out.append({"document": key[0], "page": key[1]})
    return out


def answer(question, k=None, tau=None, generator=None):
    t_start = time.perf_counter()                                   # step 3
    q = clean_query(question)                                       # step 4
    candidates = retrieve(q, k=k)                                   # steps 5-6
    passages = filter_by_threshold(candidates, tau)                 # step 7
    t_ret = time.perf_counter() - t_start
    resp = RAGResponse(question=q, answer="", candidates=candidates, passages=passages, t_retrieval=t_ret)
    if not passages:                                                # step 8
        resp.answer = config.ABSTAIN_MESSAGE
        resp.abstained = True
    else:                                                           # step 9
        if generator is None and os.environ.get("RAG_OFFLINE_TEST") == "1":
            generator = OfflineTestGenerator(passages)
        gen = generator or get_generator()
        prompt = build_prompt(passages, q)
        t0 = time.perf_counter()
        resp.answer = gen.generate(prompt, temperature=config.TEMPERATURE)
        resp.t_generation = time.perf_counter() - t0
        resp.model = gen.active_model or ""
        resp.sources = deduplicate_metadata(passages)
        if config.INSUFFICIENT_PHRASE.lower()[:60] in resp.answer.lower():
            resp.abstained = True
    resp.t_total = time.perf_counter() - t_start                    # step 11
    return resp                                                     # step 12
