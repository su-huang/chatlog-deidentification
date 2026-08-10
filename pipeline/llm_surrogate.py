"""
LLM-based surrogate generation via a local Ollama server. Produces
context-aware substitute values -- e.g. "Microsoft" in a cloud-infra
sentence becomes another plausible cloud provider -- rather than Faker's
random same-category pick, which ignores context entirely.

One batched call per record: every unique (entity_type, original_text)
pair detected across all of a record's fields is sent in a single prompt,
each with a short surrounding-context snippet, so this stays to one LLM
call per record rather than one per mention (which would be far slower
and, at scale, far more expensive if backed by a hosted model later).

Requires a running local Ollama server (see settings.yml: llm_surrogate.host)
and the model pulled ahead of time, e.g.:
    ollama pull llama3.1:8b

Falls back to Faker (via SurrogateCache.fake_fallback) per-item whenever
the LLM call fails outright, times out, returns malformed JSON, omits an
item, or echoes the original value back -- so a flaky/slow local server
degrades gracefully instead of stalling or corrupting a run.
"""

import json
import urllib.error
import urllib.request

from anonymize import SURROGATE_GENERATORS

# Same entity types Faker covers; SECRET and NRP are intentionally excluded
# from both surrogate modes (see anonymize.py for why) and always fall
# back to a plain <ENTITY_TYPE> tag regardless of operator mode.
LLM_SURROGATE_ENTITY_TYPES = set(SURROGATE_GENERATORS)


def _context_snippet(text, start, end, window):
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    return text[lo:start] + "[[" + text[start:end] + "]]" + text[end:hi]


def _collect_unique_entities(field_results, cfg, surrogate_cache):
    """From a record's (container, key, text, analyzer_results) list,
    build the deduped list of entities that still need a surrogate value:
    Faker-eligible entity types not already present in surrogate_cache
    (e.g. from an earlier field in the same record)."""
    window = cfg["llm_surrogate"].get("context_window_chars", 60)
    seen = {}
    for _container, _key, text, results in field_results:
        if not text:
            continue
        for r in results:
            if r.entity_type not in LLM_SURROGATE_ENTITY_TYPES:
                continue
            original = text[r.start : r.end]
            cache_key = (r.entity_type, original)
            if cache_key in seen or surrogate_cache.has(r.entity_type, original):
                continue
            seen[cache_key] = _context_snippet(text, r.start, r.end, window)

    return [
        {"entity_type": entity_type, "original": original, "context": context}
        for (entity_type, original), context in seen.items()
    ]


def _build_prompt(entities):
    instructions = (
        "You generate realistic REPLACEMENT values for personal "
        "information being redacted from research chat-log data.\n\n"
        "For each numbered item below, produce a substitute value that:\n"
        "- fits the same entity_type and is plausible given the "
        "surrounding context shown in [[double brackets]]\n"
        "- is NOT the real original value, and is not any real, "
        "identifiable person, company, or place\n"
        "- roughly matches the style of the original (similar length / "
        "formality) without copying or lightly modifying it\n\n"
        'Return ONLY a JSON object of the form '
        '{"substitutions": [{"original": "...", "substitute": "..."}, ...]}, '
        "one entry per item below, in the same order. No prose, no "
        "markdown fences, no extra keys.\n\nItems:\n"
    )
    items_text = "\n".join(
        f'{i + 1}. entity_type={e["entity_type"]} context="{e["context"]}"'
        for i, e in enumerate(entities)
    )
    return instructions + items_text


def _call_ollama(prompt, cfg):
    llm_cfg = cfg["llm_surrogate"]
    host = llm_cfg.get("host", "http://localhost:11434").rstrip("/")
    payload = {
        "model": llm_cfg.get("model", "llama3.1:8b"),
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": llm_cfg.get("temperature", 0.1)},
        "stream": False,
        "format": "json",
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    timeout = llm_cfg.get("timeout_seconds", 60)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["message"]["content"]


def fill_llm_cache(field_results, cfg, surrogate_cache):
    """Populates surrogate_cache with LLM-generated values for every
    unique entity found in this record's fields, via one batched Ollama
    call. Any item the LLM doesn't usably cover falls back to Faker."""
    entities = _collect_unique_entities(field_results, cfg, surrogate_cache)
    if not entities:
        return

    substitutions_by_original = {}
    try:
        raw = _call_ollama(_build_prompt(entities), cfg)
        parsed = json.loads(raw)
        for item in parsed.get("substitutions", []):
            original = item.get("original")
            substitute = item.get("substitute")
            if original is not None and substitute:
                substitutions_by_original[original] = substitute
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
        AttributeError,
        ValueError,
    ) as e:
        print(f"  [warn] Ollama surrogate call failed ({e}); falling back to Faker for this record.")

    for e in entities:
        substitute = substitutions_by_original.get(e["original"])
        # Fall back to Faker if the LLM omitted this item, echoed the
        # original value back, or returned something empty/whitespace.
        if not substitute or substitute.strip().lower() == e["original"].strip().lower():
            substitute = surrogate_cache.fake_fallback(e["entity_type"])
        surrogate_cache.set(e["entity_type"], e["original"], substitute)
        