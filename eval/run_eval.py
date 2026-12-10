"""Full technical evaluation (Section 3.7): answer accuracy, source grounding, abstention and response time.
Requires GEMINI_API_KEY. Answers are judged against the reference answers by an LLM judge (Gemini at
temperature 0); every judgement is saved to CSV so it can be checked by a human.

    python -m eval.run_eval                 # all 55 questions, once
    python -m eval.run_eval --repeats 3     # repeat each question 3 times for latency statistics
"""
import argparse
import csv
import json
import os
import re
import statistics
import time

import numpy as np

from rag import config
from rag.generator import get_generator, GeminiGenerator, DailyQuotaExceeded
from rag.pipeline import answer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

JUDGE_PROMPT = """You are grading an answer produced by a study assistant.

QUESTION: {question}

REFERENCE ANSWER (from the course notes): {reference}

RETRIEVED COURSE PASSAGES given to the assistant:
{passages}

ASSISTANT ANSWER:
{answer}

Grade two things and reply with JSON only, no other text:
1. "accuracy": 1 if the answer is factually correct and covers the main points of the reference answer,
   0.5 if it is partly correct or incomplete, 0 if it is wrong or does not answer.
2. "claims_total": the number of distinct factual claims in the assistant answer.
   "claims_supported": how many of those claims are directly supported by the retrieved passages.
Return: {{"accuracy": <0|0.5|1>, "claims_total": <int>, "claims_supported": <int>, "reason": "<one sentence>"}}"""


def judge(gen, q, resp):
    passages = "\n\n".join(f"[{p['metadata']['source_file']} p.{p['metadata']['page_number']}] {p['text']}"
                           for p in resp.passages) or "(none)"
    prompt = JUDGE_PROMPT.format(question=q["question"], reference=q["reference_answer"], passages=passages,
                                 answer=resp.answer)
    data, raw = {}, ""
    for _ in range(2):                       # retry once if the judge reply is empty or not JSON
        raw = gen.generate(prompt, temperature=0.0)
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            data = {}
        if "accuracy" in data:
            break
    if "accuracy" not in data:
        return {"accuracy": None, "claims_total": 0, "claims_supported": 0, "judge_reason": "JUDGE_FAILED: " + raw[:200]}
    return {"accuracy": float(data["accuracy"]), "claims_total": int(data.get("claims_total", 0)),
            "claims_supported": int(data.get("claims_supported", 0)), "judge_reason": data.get("reason", raw[:200])}


def run(repeats=1, sleep=4.0, limit=0, progress=None, extra_out=None):
    """Run the benchmark. progress(i, n, row) is called after each question. Returns the results dict."""
    bench = json.load(open(os.path.join(HERE, "benchmark.json")))
    if limit:
        bench = bench[:limit]
    gen = get_generator()
    judge_gen = GeminiGenerator(models=config.JUDGE_MODELS)
    os.makedirs(RESULTS, exist_ok=True)
    ckpt = os.path.join(RESULTS, "progress.jsonl")
    done = {}
    if os.path.exists(ckpt):
        for line in open(ckpt, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
        print(f"Resuming: {len(done)} questions already done (delete eval/results/progress.jsonl to start over)")
    rows = []
    for i, q in enumerate(bench, 1):
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        try:
            row = _run_one(q, gen, judge_gen, repeats, sleep)
        except DailyQuotaExceeded as e:
            print(f"\nSTOPPED at question {i}/{len(bench)}: {e}")
            print(f"{len(rows)} results are saved. Run the same command again later to continue.")
            return None
        with open(ckpt, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        rows.append(row)
        if progress:
            progress(i, len(bench), row)
        print(f"[{i}/{len(bench)}] {q['id']:<6} acc={row['accuracy']} ground={row['grounding']} "
              f"abst={row['abstained']} t={row['t_total']:.2f}s")
    return _finish(rows, gen, judge_gen, repeats, extra_out)


def _run_one(q, gen, judge_gen, repeats, sleep):
    if True:
        lat = []
        resp = None
        for _ in range(repeats):
            resp = answer(q["question"], generator=gen)
            lat.append((resp.t_retrieval, resp.t_generation, resp.t_total))
            if resp.t_generation > 0:
                time.sleep(sleep)
        row = {"id": q["id"], "type": q["type"], "question": q["question"], "answer": resp.answer,
               "abstained": resp.abstained, "sources": "; ".join(f"{s['document']} p.{s['page']}" for s in resp.sources),
               "t_retrieval": statistics.mean(x[0] for x in lat), "t_generation": statistics.mean(x[1] for x in lat),
               "t_total": statistics.mean(x[2] for x in lat), "model": resp.model}
        if q["type"] == "out_of_scope":
            row.update({"accuracy": 1.0 if resp.abstained else 0.0, "grounding": None, "claims_total": 0,
                        "claims_supported": 0, "judge_reason": "abstention check"})
        elif resp.abstained:
            row.update({"accuracy": 0.0, "grounding": None, "claims_total": 0, "claims_supported": 0,
                        "judge_reason": "system abstained on an answerable question"})
        else:
            j = judge(judge_gen, q, resp)
            time.sleep(sleep)
            row.update(j)
            row["grounding"] = j["claims_supported"] / j["claims_total"] if j["claims_total"] else None
        return row


def _finish(rows, gen, judge_gen, repeats, extra_out):
    ans = [r for r in rows if r["type"] != "out_of_scope"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    grounded = [r for r in ans if r["grounding"] is not None]
    gen_rows = [r for r in rows if r["t_generation"] > 0]
    summary = {
        "n": len(rows), "model": next((r["model"] for r in rows if r["model"]), ""),
        "answer_accuracy": float(np.mean([r["accuracy"] for r in ans if r["accuracy"] is not None])) if ans else None,
        "accuracy_by_type": {t: float(np.mean([r["accuracy"] for r in ans if r["type"] == t and r["accuracy"] is not None]))
                             for t in ["factual", "conceptual", "synthesis"]
                             if any(r["type"] == t and r["accuracy"] is not None for r in ans)},
        "judge_failures": sum(1 for r in ans if r["accuracy"] is None),
        "thinking_mode": getattr(gen, "thinking_mode", None),
        "judge_model": getattr(judge_gen, "active_model", None),
        "grounding": (sum(r["claims_supported"] for r in grounded) / max(1, sum(r["claims_total"] for r in grounded))),
        "abstention_accuracy": float(np.mean([r["abstained"] for r in oos])) if oos else None,
        "false_abstentions": sum(1 for r in ans if r["abstained"]),
        "latency_retrieval_mean": statistics.mean(r["t_retrieval"] for r in rows),
        "latency_generation_mean": statistics.mean(r["t_generation"] for r in gen_rows) if gen_rows else 0,
        "latency_total_mean": statistics.mean(r["t_total"] for r in gen_rows) if gen_rows else 0,
        "latency_total_median": statistics.median(r["t_total"] for r in gen_rows) if gen_rows else 0,
        "latency_total_p95": float(np.percentile([r["t_total"] for r in gen_rows], 95)) if gen_rows else 0,
        "latency_abstain_mean": statistics.mean(r["t_total"] for r in rows if r["t_generation"] == 0)
        if any(r["t_generation"] == 0 for r in rows) else 0,
        "repeats": repeats,
        "settings": {"chunk_size": config.CHUNK_SIZE, "overlap": config.CHUNK_OVERLAP, "top_k": config.TOP_K,
                     "threshold": config.SIM_THRESHOLD, "temperature": config.TEMPERATURE},
    }
    out = {"summary": summary, "per_question": rows}
    paths = [os.path.join(RESULTS, "generation_results.json")] + list(extra_out or [])
    for pth in paths:
        os.makedirs(os.path.dirname(pth), exist_ok=True)
        with open(pth, "w") as fh:
            json.dump(out, fh, indent=2)
    with open(os.path.join(RESULTS, "generation_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))
    print("Saved eval/results/generation_results.json and .csv")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=4.0, help="pause between API calls (free-tier rate limits)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run(a.repeats, a.sleep, a.limit)


if __name__ == "__main__":
    main()
