"""
Presidio-based de-identification pipeline, config-driven via settings.yml.

NLP engine is configurable: swap between spaCy's default/transformer models
or a HuggingFace transformer NER model via settings.yml, without touching
this file.

Usage:
    python presidio_deidentify.py --config settings.yml
"""

import argparse
import json

import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


def build_analyzer(cfg):
    nlp_cfg = cfg.get("nlp_engine", {})
    engine_name = nlp_cfg.get("engine", "spacy")

    if engine_name == "spacy":
        # Drop-in spaCy model swap, e.g. en_core_web_sm -> en_core_web_lg -> en_core_web_trf.
        # Requires: python -m spacy download <model_name>
        nlp_configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": nlp_cfg.get("spacy_model", "en_core_web_trf")}],
        }
    elif engine_name == "transformers":
        # Uses a spaCy model for tokenization only, and a HuggingFace
        # transformer for the actual NER predictions.
        # Requires: pip install presidio-analyzer[transformers]
        #           python -m spacy download en_core_web_sm
        nlp_configuration = {
            "nlp_engine_name": "transformers",
            "models": [
                {
                    "lang_code": "en",
                    "model_name": {
                        "spacy": nlp_cfg.get("spacy_tokenizer_model", "en_core_web_sm"),
                        "transformers": nlp_cfg.get(
                            "transformers_model", "StanfordAIMI/stanford-deidentifier-base"
                        ),
                    },
                }
            ],
        }
    else:
        raise ValueError(f"Unknown nlp_engine.engine in settings.yml: {engine_name!r}")

    provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
    nlp_engine = provider.create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine)


def anonymize_text(analyzer, anonymizer, text, cfg):
    """Run a single string through the analyzer + anonymizer. Returns the
    text unchanged if empty/None."""
    if not text:
        return text

    analyzer_results = analyzer.analyze(
        text=text,
        language=cfg["presidio"].get("language", "en"),
        entities=cfg["presidio"].get("entities") or None,  # None = all default recognizers
        score_threshold=cfg["presidio"].get("score_threshold", 0.0),
    )
    if not analyzer_results:
        return text

    anonymized_results = anonymizer.anonymize(
        text=text,
        analyzer_results=analyzer_results,
        operators={"DEFAULT": OperatorConfig(cfg["presidio"].get("operator", "replace"))},
    )
    return anonymized_results.text


def anonymize_record(analyzer, anonymizer, record, cfg):
    """Walk the known free-text fields of one session record and anonymize them in place."""

    if record.get("final_cover_letter"):
        record["final_cover_letter"] = anonymize_text(analyzer, anonymizer, record["final_cover_letter"], cfg)

    demographics = record.get("demographics")
    if demographics and demographics.get("occupation"):
        demographics["occupation"] = anonymize_text(analyzer, anonymizer, demographics["occupation"], cfg)

    for exchange in record.get("chat_exchanges", []):
        if exchange.get("userMessage"):
            exchange["userMessage"] = anonymize_text(analyzer, anonymizer, exchange["userMessage"], cfg)
        if exchange.get("assistantMessage"):
            exchange["assistantMessage"] = anonymize_text(analyzer, anonymizer, exchange["assistantMessage"], cfg)

        for tool_result in exchange.get("toolResults", []):
            tool_input = tool_result.get("input")
            if tool_input and tool_input.get("suggestion"):
                tool_input["suggestion"] = anonymize_text(analyzer, anonymizer, tool_input["suggestion"], cfg)
            if tool_input and tool_input.get("explanation"):
                tool_input["explanation"] = anonymize_text(analyzer, anonymizer, tool_input["explanation"], cfg)

            tool_output = tool_result.get("output")
            if tool_output and tool_output.get("suggestion"):
                tool_output["suggestion"] = anonymize_text(analyzer, anonymizer, tool_output["suggestion"], cfg)
            if tool_output and tool_output.get("explanation"):
                tool_output["explanation"] = anonymize_text(analyzer, anonymizer, tool_output["explanation"], cfg)

    for snapshot in record.get("editor_history", []):
        if snapshot.get("content"):
            snapshot["content"] = anonymize_text(analyzer, anonymizer, snapshot["content"], cfg)

    for paste in record.get("paste_events", []):
        if paste.get("content"):
            paste["content"] = anonymize_text(analyzer, anonymizer, paste["content"], cfg)
        if paste.get("pastedText"):
            paste["pastedText"] = anonymize_text(analyzer, anonymizer, paste["pastedText"], cfg)

    for copy in record.get("copy_events", []):
        if copy.get("copiedText"):
            copy["copiedText"] = anonymize_text(analyzer, anonymizer, copy["copiedText"], cfg)

    exit_survey = record.get("exit_survey")
    if exit_survey and exit_survey.get("comments"):
        exit_survey["comments"] = anonymize_text(analyzer, anonymizer, exit_survey["comments"], cfg)

    return record


def main():
    parser = argparse.ArgumentParser(description="Presidio-based de-identification pipeline")
    parser.add_argument("--config", default="settings.yml", help="Path to settings.yml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"Loading NLP engine ({cfg.get('nlp_engine', {}).get('engine', 'spacy')})...")
    analyzer = build_analyzer(cfg)
    anonymizer = AnonymizerEngine()

    input_path = cfg["paths"]["input_path"]
    output_path = cfg["paths"]["output_path"]

    with open(input_path, "r", encoding="utf-8") as f_in:
        records = json.load(f_in)

    output_records = []
    for i, record in enumerate(records, start=1):
        print(f"--- Record {i} ({record.get('session_id')}) ---")
        output_records.append(anonymize_record(analyzer, anonymizer, record, cfg))

    with open(output_path, "w", encoding="utf-8") as f_out:
        json.dump(output_records, f_out, indent=2, ensure_ascii=False)

    print(f"\nDone. Anonymized output written to: {output_path}")


if __name__ == "__main__":
    main()