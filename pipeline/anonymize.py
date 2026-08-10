"""
Anonymization stage: takes analyzer results (from analyze.py) and produces
redacted text. Also tracks which recognizer caught each entity, for the
optional audit report.
"""

from collections import Counter

from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

recognizer_hit_counts = Counter()


def build_anonymizer():
    return AnonymizerEngine()


def anonymize_text(analyzer_results, text, anonymizer, cfg):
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

    presidio_cfg = cfg["presidio"]
    anonymized_results = anonymizer.anonymize(
        text=text,
        analyzer_results=analyzer_results,
        operators={"DEFAULT": OperatorConfig(presidio_cfg.get("operator", "replace"))},
    )
    return anonymized_results.text


def write_audit_report(cfg):
    """Writes the recognizer/entity-type hit-count breakdown, if audit mode
    is enabled in settings.yml."""
    if not cfg.get("audit", {}).get("enabled", False):
        return None

    import json

    audit_path = cfg["audit"].get("report_path", "audit_report.json")
    report = [
        {"recognizer": source, "entity_type": etype, "count": count}
        for (source, etype), count in sorted(recognizer_hit_counts.items())
    ]
    with open(audit_path, "w", encoding="utf-8") as f_audit:
        json.dump(report, f_audit, indent=2)
    return audit_path
    