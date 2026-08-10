"""
Ensemble de-identification pipeline: Presidio (spaCy transformer NLP engine +
built-in pattern recognizers) combined with openai/privacy-filter, registered
as an additional Presidio recognizer in the same registry.

Directory layout (all files in pipeline/):
  pipeline/main.py           - entry point: config/IO, record walking, orchestration
  pipeline/analyze.py        - builds the AnalyzerEngine, runs detection on a string
  pipeline/anonymize.py      - takes detection results, produces redacted/surrogate text
  pipeline/llm_surrogate.py  - batched Ollama-backed surrogate generation (operator: surrogate_llm)
  pipeline/settings.yml      - runtime config (models, thresholds, paths)

Usage (run from inside the pipeline/ folder):
    cd pipeline
    python main.py --config settings.yml
"""

import argparse
import json

import yaml

from analyze import build_analyzer, analyze_text
from anonymize import build_anonymizer, anonymize_text, write_audit_report, build_surrogate_cache
from llm_surrogate import fill_llm_cache


# ---------------------------------------------------------------------------
# Record field walking
#
# Single source of truth for which free-text fields get processed. Both
# the analyze pass and the anonymize pass iterate this same generator, so
# they always stay in sync with each other.
# ---------------------------------------------------------------------------

def iter_record_fields(record):
    if record.get("final_cover_letter"):
        yield record, "final_cover_letter"

    demographics = record.get("demographics")
    if demographics and demographics.get("occupation"):
        yield demographics, "occupation"

    for exchange in record.get("chat_exchanges", []):
        if exchange.get("userMessage"):
            yield exchange, "userMessage"
        if exchange.get("assistantMessage"):
            yield exchange, "assistantMessage"

        for tool_result in exchange.get("toolResults", []):
            tool_input = tool_result.get("input")
            if tool_input:
                if tool_input.get("suggestion"):
                    yield tool_input, "suggestion"
                if tool_input.get("explanation"):
                    yield tool_input, "explanation"

            tool_output = tool_result.get("output")
            if tool_output:
                if tool_output.get("suggestion"):
                    yield tool_output, "suggestion"
                if tool_output.get("explanation"):
                    yield tool_output, "explanation"

    for snapshot in record.get("editor_history", []):
        if snapshot.get("content"):
            yield snapshot, "content"

    for paste in record.get("paste_events", []):
        if paste.get("content"):
            yield paste, "content"
        if paste.get("pastedText"):
            yield paste, "pastedText"

    for copy in record.get("copy_events", []):
        if copy.get("copiedText"):
            yield copy, "copiedText"

    exit_survey = record.get("exit_survey")
    if exit_survey and exit_survey.get("comments"):
        yield exit_survey, "comments"


# ---------------------------------------------------------------------------
# Record processing: analyze -> (optional LLM batch fill) -> anonymize
# ---------------------------------------------------------------------------

def anonymize_record(analyzer, anonymizer, record, cfg, surrogate_cache=None):
    """Walk the known free-text fields of one session record and anonymize
    them in place. If surrogate_cache uses "record" consistency scope, the
    caller (main()) resets it before this call."""

    # Pass 1: analyze every field once, so results can be reused by both
    # the optional LLM batching step and the anonymize pass below,
    # instead of re-running detection twice.
    field_results = []
    for container, key in iter_record_fields(record):
        text = container[key]
        results = analyze_text(analyzer, text, cfg)
        field_results.append((container, key, text, results))

    # Pass 2 (only in surrogate_llm mode): one batched Ollama call
    # covering every unique entity found across the whole record, rather
    # than one call per mention.
    if cfg["presidio"].get("operator") == "surrogate_llm" and surrogate_cache is not None:
        fill_llm_cache(field_results, cfg, surrogate_cache)

    # Pass 3: anonymize using the analyzer results from pass 1 (and, in
    # surrogate/surrogate_llm modes, whatever's now in surrogate_cache).
    for container, key, text, results in field_results:
        container[key] = anonymize_text(results, text, anonymizer, cfg, surrogate_cache)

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

    operator_mode = cfg["presidio"].get("operator", "replace")
    surrogate_cache = None
    consistency_scope = "record"
    if operator_mode in ("surrogate", "surrogate_llm"):
        surrogate_cache = build_surrogate_cache(cfg)
        consistency_scope = cfg["presidio"].get("surrogate", {}).get("consistency_scope", "record")
        if operator_mode == "surrogate_llm":
            print(f"Using Ollama ({cfg['llm_surrogate'].get('model', 'llama3.1:8b')}) for surrogate generation...")

    input_path = cfg["paths"]["input_path"]
    output_path = cfg["paths"]["output_path"]

    with open(input_path, "r", encoding="utf-8") as f_in:
        records = json.load(f_in)

    output_records = []
    for i, record in enumerate(records, start=1):
        print(f"--- Record {i} ({record.get('session_id')}) ---")
        if surrogate_cache is not None and consistency_scope == "record":
            # Fresh surrogate mappings per record, so e.g. "Microsoft" gets
            # a consistent substitute within one session but isn't forced
            # to the same value across unrelated records.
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
    