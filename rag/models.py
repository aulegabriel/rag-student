"""Find which Gemini models this API key can actually use, so configured names never go stale."""
import re

_SKIP = ("tts", "image", "live", "audio", "embedding", "vision", "robotics", "computer-use", "native", "thinking-exp",
         "learnlm", "gemma", "aqa", "veo", "imagen", "lyria")


def list_generate_models(client):
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
        if "generateContent" in actions:
            names.append(m.name.split("/", 1)[-1])
    return names


def _version(name):
    nums = re.findall(r"\d+(?:\.\d+)?", name)
    return tuple(float(n) for n in nums[:1]) if nums else (0.0,)


def best_match(requested, available):
    """Map a requested name (possibly an alias like gemini-flash-lite-latest) to an available model."""
    if requested in available:
        return requested
    want_lite = "lite" in requested
    want_flash = "flash" in requested
    want_pro = "pro" in requested
    pool = []
    for n in available:
        low = n.lower()
        if any(s in low for s in _SKIP):
            continue
        if want_flash and "flash" not in low:
            continue
        if want_pro and "pro" not in low:
            continue
        if want_lite != ("lite" in low):
            continue
        pool.append(n)
    if not pool:
        return None
    stable = [n for n in pool if "preview" not in n and "exp" not in n]
    pool = stable or pool
    # newest version first; prefer the plain name (fewest extra suffixes) within a version
    pool.sort(key=lambda n: (_version(n), -len(n)), reverse=True)
    return pool[0]
