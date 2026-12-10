"""Show the Gemini models your API key can use for generating text.

    python scripts/list_models.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google import genai  # noqa: E402

from rag import config  # noqa: E402
from rag.models import list_generate_models, best_match  # noqa: E402

client = genai.Client(api_key=config.GEMINI_API_KEY)
names = list_generate_models(client)
print("Models available to this key:")
for n in sorted(names):
    print("  ", n)
print("\nAnswer models resolve to:", [best_match(m, names) for m in config.GEMINI_MODELS])
print("Grading models resolve to:", [best_match(m, names) for m in config.JUDGE_MODELS])
