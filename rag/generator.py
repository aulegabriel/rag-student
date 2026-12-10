"""Context-constrained generation with Gemini (Section 3.5.3)."""
import time

from langchain_core.prompts import PromptTemplate

from . import config

SYSTEM_INSTRUCTIONS = (
    "You are an academic learning assistant for university students. "
    "Answer the student's question using ONLY the information in the numbered course passages provided. "
    "Do not use outside knowledge. Explain clearly and accurately, as a good tutor would. "
    "After each statement taken from a passage, cite it inline in the form [Document Name, Page X] using the "
    "document name and page shown for that passage. "
    f'If the passages do not contain enough information to answer, reply exactly: "{config.INSUFFICIENT_PHRASE}"'
)

PROMPT = PromptTemplate.from_template(
    "COURSE PASSAGES:\n{context}\n\n"
    "STUDENT QUESTION:\n{question}\n\n"
    "Answer using only the course passages above, with inline citations."
)


def format_context(candidates):
    blocks = []
    for i, c in enumerate(candidates, start=1):
        m = c["metadata"]
        name = m["source_file"].rsplit(".", 1)[0]
        blocks.append(f"[{i}] Document: {name} | Page: {m['page_number']}\n{c['text']}")
    return "\n\n".join(blocks)


def build_prompt(candidates, question):
    return PROMPT.format(context=format_context(candidates), question=question)


class DailyQuotaExceeded(RuntimeError):
    """Raised when the free-tier daily request quota for a model is used up."""


class GeminiGenerator:
    def __init__(self, api_key=None, models=None):
        from google import genai
        key = api_key or config.GEMINI_API_KEY
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        self.client = genai.Client(api_key=key)
        self.models = self._resolve(models or config.GEMINI_MODELS)
        self.active_model = None
        self.thinking_mode = None

    def _resolve(self, requested):
        """Replace names this key cannot use with the closest available model (keeps the order, drops duplicates)."""
        try:
            from .models import list_generate_models, best_match
            available = list_generate_models(self.client)
        except Exception:  # noqa: BLE001 - listing is best effort; fall back to the names as given
            return list(requested)
        out = []
        for name in requested:
            m = best_match(name, available)
            if m and m not in out:
                out.append(m)
        return out or list(requested)

    def _config(self, temperature, max_tokens, thinking):
        from google.genai import types
        kw = dict(system_instruction=SYSTEM_INSTRUCTIONS,
                  temperature=config.TEMPERATURE if temperature is None else temperature,
                  max_output_tokens=max_tokens)
        if thinking == "off":
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif thinking == "low":
            kw["thinking_config"] = types.ThinkingConfig(thinking_level="low")
        return types.GenerateContentConfig(**kw)

    def generate(self, prompt, temperature=None, retries=3):
        """Call Gemini. Thinking is switched off (or set low) where the model allows it, because thinking tokens
        count against the output limit and can leave the visible answer empty."""
        from google.genai import errors
        candidates = [self.active_model] if self.active_model else list(self.models)
        if self.active_model:
            candidates += [m for m in self.models if m != self.active_model]
        exhausted = []
        thinking_modes = [self.thinking_mode] if getattr(self, "thinking_mode", None) else ["off", "low", "default"]
        last_err = None
        for model in candidates:
            for mode in thinking_modes:
                for attempt in range(retries):
                    try:
                        cfg = self._config(temperature, config.MAX_OUTPUT_TOKENS, None if mode == "default" else mode)
                        resp = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                        text = (resp.text or "").strip()
                        if not text:            # output cut off by thinking: retry once with a larger budget
                            cfg = self._config(temperature, 8192, None if mode == "default" else mode)
                            resp = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                            text = (resp.text or "").strip()
                        self.active_model, self.thinking_mode = model, mode
                        return text
                    except errors.ClientError as e:
                        last_err = e
                        code = getattr(e, "code", None)
                        msg = str(e).lower()
                        if code == 404 or "not found" in msg:
                            break                                   # model unavailable: next model
                        if code == 400 and ("thinking" in msg or "budget" in msg or "level" in msg):
                            break                                   # thinking setting unsupported: next mode
                        if code == 429:
                            if "per day" in msg or "perday" in msg:
                                exhausted.append(model)
                                if self.active_model == model:   # stop preferring a model whose quota is gone
                                    self.active_model = None
                                break                            # this model's daily quota is gone: next model
                            time.sleep(15 * (attempt + 1))
                            continue
                        raise
                    except errors.ServerError as e:
                        last_err = e
                        time.sleep(3 * (attempt + 1))
                else:
                    continue
                if model in exhausted or (last_err is not None and (getattr(last_err, "code", None) == 404
                                                                    or "not found" in str(last_err).lower())):
                    break
        if exhausted:
            raise DailyQuotaExceeded(
                f"Daily free-tier quota used up for {', '.join(exhausted)}. It resets at midnight Pacific time "
                f"(09:00 in Nigeria).")
        raise RuntimeError(f"Gemini request failed: {last_err}")


_gen = None


def get_generator():
    global _gen
    if _gen is None:
        _gen = GeminiGenerator()
    return _gen


class OfflineTestGenerator:
    """Used only when RAG_OFFLINE_TEST=1 (no API key / no internet). It does NOT call an LLM: it returns the
    top retrieved sentences with citations so the interface and timing can be tested offline."""
    active_model = "offline-test (no LLM)"

    def __init__(self, passages_ref):
        self.passages_ref = passages_ref

    def generate(self, prompt, temperature=None):  # noqa: ARG002
        parts = []
        for p in self.passages_ref[:2]:
            m = p["metadata"]
            sent = p["text"].replace("\n", " ").split(". ")[0].strip()
            parts.append(f"{sent}. [{m['source_file'].rsplit('.', 1)[0]}, Page {m['page_number']}]")
        return "[Offline test mode – no language model was called]\n\n" + " ".join(parts)
