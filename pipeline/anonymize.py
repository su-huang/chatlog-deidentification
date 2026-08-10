"""
Anonymization stage: takes analyzer results (from analyze.py) and produces
redacted text. Supports two operator modes (set via settings.yml:
presidio.operator):

  "replace"   - each detected span becomes an <ENTITY_TYPE> tag (default).
  "surrogate" - each detected span is replaced with a Faker-generated
                value of the same category (e.g. a company name in place
                of "Microsoft"), so the text stays fluent/readable while
                no longer containing the real value.

Also tracks which recognizer caught each entity, for the optional audit
report.
"""

import json
from collections import Counter

from faker import Faker
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

recognizer_hit_counts = Counter()


# ---------------------------------------------------------------------------
# Surrogate (Faker-based) replacement
# ---------------------------------------------------------------------------

# Entity types with a reasonable Faker equivalent. Anything NOT in this map
# (including SECRET -- see note below) falls back to a plain <ENTITY_TYPE>
# tag even in "surrogate" mode, rather than guessing at a fake value.
SURROGATE_GENERATORS = {
    "PERSON": lambda fake: fake.name(),
    "ORGANIZATION": lambda fake: fake.company(),
    "EMAIL_ADDRESS": lambda fake: fake.email(),
    "PHONE_NUMBER": lambda fake: fake.phone_number(),
    "LOCATION": lambda fake: fake.city(),
    "DATE_TIME": lambda fake: fake.date(),
    "US_SSN": lambda fake: fake.ssn(),
    "CREDIT_CARD": lambda fake: fake.credit_card_number(),
    "IP_ADDRESS": lambda fake: fake.ipv4(),
    "URL": lambda fake: fake.url(),
    "IBAN_CODE": lambda fake: fake.iban(),
    "ACCOUNT_NUMBER": lambda fake: fake.bban(),
    # SECRET is intentionally left out: generating a fake value that looks
    # like a real credential/API key is riskier than an obvious tag, since
    # it could be mistaken for a live secret downstream. It always falls
    # back to <SECRET> below regardless of operator mode.
    # NRP (nationality/religious/political) is also left out -- there's no
    # Faker equivalent that preserves meaning without guessing; falls back
    # to <NRP>.
}


class SurrogateCache:
    """Generates Faker surrogate values and keeps them consistent for
    repeated occurrences of the same original text, per the configured
    consistency scope (settings.yml: presidio.surrogate.consistency_scope).
    Callers control scope by calling reset() between records ("record"
    scope) or never ("global" scope) -- see main.py."""

    def __init__(self, locale="en_US", seed=None):
        self.fake = Faker(locale)
        if seed is not None:
            Faker.seed(seed)
        self._cache = {}

    def reset(self):
        self._cache.clear()

    def has(self, entity_type, original_text):
        return (entity_type, original_text) in self._cache

    def set(self, entity_type, original_text, value):
        self._cache[(entity_type, original_text)] = value

    def fake_fallback(self, entity_type):
        """Faker-generated value for entity_type, ignoring any cache.
        Used directly by "surrogate" mode, and as the fallback when an
        LLM call in "surrogate_llm" mode fails or is skipped."""
        generator = SURROGATE_GENERATORS.get(entity_type)
        return generator(self.fake) if generator else f"<{entity_type}>"

    def get(self, entity_type, original_text):
        key = (entity_type, original_text)
        if key not in self._cache:
            self._cache[key] = self.fake_fallback(entity_type)
        return self._cache[key]


def build_surrogate_cache(cfg):
    surrogate_cfg = cfg["presidio"].get("surrogate", {})
    return SurrogateCache(
        locale=surrogate_cfg.get("locale", "en_US"),
        seed=surrogate_cfg.get("seed"),
    )


def build_operators(cfg, surrogate_cache):
    """Builds the per-entity-type operators dict passed to
    AnonymizerEngine.anonymize(). In "replace" mode, every entity type
    uses the same simple operator. In "surrogate" mode, entity types with
    a Faker generator get a custom lambda; anything else still falls back
    to a tag via DEFAULT."""
    presidio_cfg = cfg["presidio"]
    operator_mode = presidio_cfg.get("operator", "replace")

    if operator_mode not in ("surrogate", "surrogate_llm"):
        return {"DEFAULT": OperatorConfig(operator_mode)}

    operators = {
        entity_type: OperatorConfig(
            "custom", {"lambda": lambda text, et=entity_type: surrogate_cache.get(et, text)}
        )
        for entity_type in SURROGATE_GENERATORS
    }
    operators["DEFAULT"] = OperatorConfig("replace")  # unmapped types (SECRET, NRP, ...) still get a tag
    return operators


# ---------------------------------------------------------------------------
# Core anonymization
# ---------------------------------------------------------------------------

def build_anonymizer():
    return AnonymizerEngine()


def anonymize_text(analyzer_results, text, anonymizer, cfg, surrogate_cache=None):
    """Apply anonymization given pre-computed analyzer_results for `text`.
    Returns the text unchanged if there's nothing to redact."""
    if not text or not analyzer_results:
        return text

    if cfg.get("audit", {}).get("enabled", False):
        for r in analyzer_results:
            source = (
                r.recognition_metadata.get("recognizer_name", "unknown")
                if r.recognition_metadata
                else "unknown"
            )
            recognizer_hit_counts[(source, r.entity_type)] += 1

    operators = build_operators(cfg, surrogate_cache)
    anonymized_results = anonymizer.anonymize(
        text=text,
        analyzer_results=analyzer_results,
        operators=operators,
    )
    return anonymized_results.text


def write_audit_report(cfg):
    """Writes the recognizer/entity-type hit-count breakdown, if audit mode
    is enabled in settings.yml."""
    if not cfg.get("audit", {}).get("enabled", False):
        return None

    audit_path = cfg["audit"].get("report_path", "audit_report.json")
    report = [
        {"recognizer": source, "entity_type": etype, "count": count}
        for (source, etype), count in sorted(recognizer_hit_counts.items())
    ]
    with open(audit_path, "w", encoding="utf-8") as f_audit:
        json.dump(report, f_audit, indent=2)
    return audit_path
