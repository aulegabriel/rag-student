# Retrieval-Augmented Generation System for Student Learning

Final-year project implementation for **Alexander Omaje**: a study assistant that answers students' questions
using only approved course PDFs, cites the document and page for every answer, and declines questions the
materials do not cover.

**Pipeline (Chapter 3):** PDF text extraction with page metadata (PyMuPDF/pypdf) → recursive chunking
(LangChain) → all-MiniLM-L6-v2 embeddings → ChromaDB (cosine) → top-k retrieval with threshold τ →
context-constrained prompt → Gemini (temperature 0.1) → answer with citations and source evidence (Streamlit).

## Knowledge base
Two openly licensed textbooks compiled from their LaTeX sources (see `data/docs/SOURCES.md`):
*Think Python 2e* (244 pages) and *Think Stats 2e* (264 pages) – 1,813 chunks after removing contents and index pages.

## Retrieval results (55-question benchmark, k = 4)

| Chunk size / overlap (tokens) | Context Precision@4 | MRR | Hit rate@4 |
|---|---|---|---|
| **128 / 20 (used)** | **0.418** | **0.768** | **0.913** |
| 250 / 40 | 0.337 | 0.681 | 0.913 |
| 500 / 80 (initial design) | 0.212 | 0.658 | 0.739 |

With τ = 0.40 the system keeps 100% of answerable questions and rejects 100% of out-of-scope questions
at the retrieval stage. Mean retrieval latency: 4.6 ms.

## Project structure
```
Study_Assistant.py        main Streamlit page (ask questions)
pages/1_Knowledge_Base.py admin: upload / remove / re-index PDFs (password: ADMIN_PASSWORD)
pages/2_Evaluation.py     evaluation results
rag/                      config, embedder, ingest, store, retriever, generator, pipeline (Algorithm 3.1)
eval/                     benchmark (55 questions), retrieval_eval.py, run_eval.py (accuracy, grounding, latency)
scripts/                  download_model.py, build_index.py
data/docs/                course PDFs
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python scripts/download_model.py # downloads and verifies all-MiniLM-L6-v2, quantizes to int8
python scripts/build_index.py    # indexes data/docs
copy .env.example .env           # then put your Gemini key in .env (macOS/Linux: cp)
streamlit run Study_Assistant.py
```
Get a free Gemini API key at https://aistudio.google.com/apikey.

## Evaluation
```bash
python -m eval.retrieval_eval        # retrieval: precision, MRR, thresholds, chunk sizes (no API key needed)
python -m eval.run_eval              # accuracy, grounding, abstention, response time (needs GEMINI_API_KEY)
```
Results are written to `eval/results/` and shown on the Evaluation page.

## Deploy on Render
Push to GitHub, then create a Web Service (or Blueprint using `render.yaml`):
- Build: `pip install -r requirements.txt && python scripts/download_model.py && python scripts/build_index.py`
- Start: `streamlit run Study_Assistant.py --server.port $PORT --server.address 0.0.0.0`
- Environment: `PYTHON_VERSION=3.11.9`, `GEMINI_API_KEY=<your key>`, `ADMIN_PASSWORD=<password>`, `ORT_THREADS=1`

The app uses about 280 MB of memory, within Render's free 512 MB.
