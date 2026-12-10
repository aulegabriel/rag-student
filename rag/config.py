"""Central settings (Chapter 3, Sections 3.5 and 3.6). Values can be overridden with environment variables."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_dotenv(path=os.path.join(ROOT, ".env")):
    """Read KEY=VALUE lines from a .env file (keys already set in the environment win)."""
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


# Paths
DOCS_DIR = _env("DOCS_DIR", os.path.join(ROOT, "data", "docs"))
CHROMA_DIR = _env("CHROMA_DIR", os.path.join(ROOT, "data", "chroma"))
MODEL_DIR = _env("MODEL_DIR", os.path.join(ROOT, "models", "all-MiniLM-L6-v2"))
COLLECTION = _env("COLLECTION", "course_materials")

# Section 3.5.1 – recursive chunking (sizes measured in embedding-model tokens)
CHUNK_SIZE = _env("CHUNK_SIZE", 128, int)        # C  (Chapter 3 initial design: 500; refined to 128 in testing)
CHUNK_OVERLAP = _env("CHUNK_OVERLAP", 20, int)   # O  (~16%; initial design: 80)
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# Section 3.5.2 – retrieval
TOP_K = _env("TOP_K", 4, int)                    # k
SIM_THRESHOLD = _env("SIM_THRESHOLD", 0.40, float)  # tau (minimum cosine similarity)

# Section 3.5.3 / 3.6.1 – generation
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
GEMINI_MODELS = [m.strip() for m in _env(
    "GEMINI_MODEL", "gemini-flash-latest,gemini-3.5-flash,gemini-2.5-flash,gemini-flash-lite-latest").split(",") if m.strip()]
JUDGE_MODELS = [m.strip() for m in _env(
    "JUDGE_MODEL", "gemini-flash-lite-latest,gemini-2.5-flash-lite,gemini-flash-latest").split(",") if m.strip()]
TEMPERATURE = _env("TEMPERATURE", 0.1, float)
MAX_OUTPUT_TOKENS = _env("MAX_OUTPUT_TOKENS", 2048, int)

ABSTAIN_MESSAGE = "The available course documents do not contain relevant information to answer this question."
INSUFFICIENT_PHRASE = "The provided course materials do not contain sufficient information to answer this question."

# Admin page (upload / remove documents)
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin")
