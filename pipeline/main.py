"""
Ensemble de-identification pipeline: Presidio (spaCy transformer NLP engine +
built-in pattern recognizers + street-address regex fallback) combined with
openai/privacy-filter, registered as an additional Presidio recognizer in
the same registry.

Directory layout (all files in pipeline/):
  pipeline/main.py       - entry point: config/IO, record walking, orchestration
  pipeline/analyze.py    - builds the AnalyzerEngine, runs detection on a string
  pipeline/anonymize.py  - takes detection results, produces redacted text
  pipeline/settings.yml  - runtime config (models, thresholds, paths)

Usage (run from inside the pipeline/ folder):
    cd pipeline
    python main.py --config settings.yml
"""

import argparse
import json

import yaml

from analyze import build_analyzer, analyze_text
from anonymize import build_anonymizer, anonymize_text, write_audit_report, build_surrogate_cache


def process_text(analyzer, anonymizer, text, cfg, surrogate_cache=None):
    """Run one string through both pipeline stages: analyze, then anonymize."""
    if not text:
        return text
    analyzer_results = analyze_text(analyzer, text, cfg)
    return anonymize_text(analyzer_results, text, anonymizer, cfg, surrogate_cache)


# ---------------------------------------------------------------------------
# Record walking
# ---------------------------------------------------------------------------

def anonymize_record(analyzer, anonymizer, record, cfg, surrogate_cache=None):
    """Walk the known free-text fields of one session record and anonymize
    them in place. If surrogate_cache uses "record" consistency scope,
    the caller (main()) resets it before this call."""

    if record.get("final_cover_letter"):
        record["final_cover_letter"] = process_text(analyzer, anonymizer, record["final_cover_letter"], cfg, surrogate_cache)

    demographics = record.get("demographics")
    if demographics and demographics.get("occupation"):
        demographics["occupation"] = process_text(analyzer, anonymizer, demographics["occupation"], cfg, surrogate_cache)

    for exchange in record.get("chat_exchanges", []):
        if exchange.get("userMessage"):
            exchange["userMessage"] = process_text(analyzer, anonymizer, exchange["userMessage"], cfg, surrogate_cache)
        if exchange.get("assistantMessage"):
            exchange["assistantMessage"] = process_text(analyzer, anonymizer, exchange["assistantMessage"], cfg, surrogate_cache)

        for tool_result in exchange.get("toolResults", []):
            tool_input = tool_result.get("input")
            if tool_input and tool_input.get("suggestion"):
                tool_input["suggestion"] = process_text(analyzer, anonymizer, tool_input["suggestion"], cfg, surrogate_cache)
            if tool_input and tool_input.get("explanation"):
                tool_input["explanation"] = process_text(analyzer, anonymizer, tool_input["explanation"], cfg, surrogate_cache)

            tool_output = tool_result.get("output")
            if tool_output and tool_output.get("suggestion"):
                tool_output["suggestion"] = process_text(analyzer, anonymizer, tool_output["suggestion"], cfg, surrogate_cache)
            if tool_output and tool_output.get("explanation"):
                tool_output["explanation"] = process_text(analyzer, anonymizer, tool_output["explanation"], cfg, surrogate_cache)

    for snapshot in record.get("editor_history", []):
        if snapshot.get("content"):
            snapshot["content"] = process_text(analyzer, anonymizer, snapshot["content"], cfg, surrogate_cache)

    for paste in record.get("paste_events", []):
        if paste.get("content"):
            paste["content"] = process_text(analyzer, anonymizer, paste["content"], cfg, surrogate_cache)
        if paste.get("pastedText"):
            paste["pastedText"] = process_text(analyzer, anonymizer, paste["pastedText"], cfg, surrogate_cache)

    for copy in record.get("copy_events", []):
        if copy.get("copiedText"):
            copy["copiedText"] = process_text(analyzer, anonymizer, copy["copiedText"], cfg, surrogate_cache)

    exit_survey = record.get("exit_survey")
    if exit_survey and exit_survey.get("comments"):
        exit_survey["comments"] = process_text(analyzer, anonymizer, exit_survey["comments"], cfg, surrogate_cache)

    return record


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ensemble (Presidio-trf + privacy-filter) de-identification pipeline")
    parser.add_argument("--config", default="settings.yml", help="Path to settings.yml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("Loading spaCy transformer NLP engine + privacy-filter model...")
    analyzer = build_analyzer(cfg)
    anonymizer = build_anonymizer()

    surrogate_cache = None
    consistency_scope = "record"
    if cfg["presidio"].get("operator") == "surrogate":
        surrogate_cache = build_surrogate_cache(cfg)
        consistency_scope = cfg["presidio"].get("surrogate", {}).get("consistency_scope", "record")

    input_path = cfg["paths"]["input_path"]
    output_path = cfg["paths"]["output_path"]

    with open(input_path, "r", encoding="utf-8") as f_in:
        records = json.load(f_in)

    output_records = []
    for i, record in enumerate(records, start=1):
        print(f"--- Record {i} ({record.get('session_id')}) ---")
        if surrogate_cache is not None and consistency_scope == "record":
            # Fresh surrogate mappings per record, so e.g. "Microsoft" gets
            # a consistent fake company within one session but isn't forced
            # to the same fake value across unrelated records.
            surrogate_cache.reset()
        output_records.append(anonymize_record(analyzer, anonymizer, record, cfg, surrogate_cache))

    with open(output_path, "w", encoding="utf-8") as f_out:
        json.dump(output_records, f_out, indent=2, ensure_ascii=False)

    print(f"\nDone. Anonymized output written to: {output_path}")

    audit_path = write_audit_report(cfg)
    if audit_path:
        print(f"Audit report (hits by recognizer/entity type) written to: {audit_path}")


if __name__ == "__main__":
    main()
    