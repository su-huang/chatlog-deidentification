import argparse
import json

import yaml
from transformers import pipeline


# ---------------------------------------------------------------------------
# Model's native entity_group labels -> Presidio-style tag names, so the
# output stays comparable to your existing Presidio-anonymized data / eval
# scripts.
# ---------------------------------------------------------------------------

LABEL_MAP = {
    "private_person": "PERSON",
    "private_email": "EMAIL_ADDRESS",
    "private_phone": "PHONE_NUMBER",
    "private_address": "LOCATION",
    "private_url": "URL",
    "private_date": "DATE_TIME",
    "account_number": "ACCOUNT_NUMBER",
    "secret": "SECRET",
}


def build_classifier(cfg):
    model_cfg = cfg["model"]
    return pipeline(
        task="token-classification",
        model=model_cfg.get("name", "openai/privacy-filter"),
        aggregation_strategy=model_cfg.get("aggregation_strategy", "simple"),
        device=model_cfg.get("device", -1),  # -1 = CPU, 0 = first GPU
    )


# ---------------------------------------------------------------------------
# Core anonymization call
# ---------------------------------------------------------------------------

def anonymize_text(classifier, cfg, text):
    """Run a single string through the local privacy-filter model.
    Returns the text unchanged if empty/None."""
    if not text:
        return text

    min_score = cfg["model"].get("min_score", 0.5)
    entities = classifier(text)
    entities = [e for e in entities if e.get("score", 1.0) >= min_score]
    if not entities:
        return text

    # Replace from the end of the string backwards so earlier offsets
    # stay valid as we mutate the string.
    entities.sort(key=lambda e: e["start"], reverse=True)

    redacted = text
    for ent in entities:
        tag = LABEL_MAP.get(ent["entity_group"], ent["entity_group"].upper())
        redacted = redacted[: ent["start"]] + f"<{tag}>" + redacted[ent["end"] :]

    return redacted


# ---------------------------------------------------------------------------
# Record walking (identical structure to the Presidio version)
# ---------------------------------------------------------------------------

def anonymize_record(classifier, cfg, record):
    """Walk the known free-text fields of one session record and
    anonymize them in place."""

    if record.get("final_cover_letter"):
        record["final_cover_letter"] = anonymize_text(classifier, cfg, record["final_cover_letter"])

    demographics = record.get("demographics")
    if demographics and demographics.get("occupation"):
        demographics["occupation"] = anonymize_text(classifier, cfg, demographics["occupation"])

    for exchange in record.get("chat_exchanges", []):
        if exchange.get("userMessage"):
            exchange["userMessage"] = anonymize_text(classifier, cfg, exchange["userMessage"])
        if exchange.get("assistantMessage"):
            exchange["assistantMessage"] = anonymize_text(classifier, cfg, exchange["assistantMessage"])

        for tool_result in exchange.get("toolResults", []):
            tool_input = tool_result.get("input")
            if tool_input and tool_input.get("suggestion"):
                tool_input["suggestion"] = anonymize_text(classifier, cfg, tool_input["suggestion"])
            if tool_input and tool_input.get("explanation"):
                tool_input["explanation"] = anonymize_text(classifier, cfg, tool_input["explanation"])

            tool_output = tool_result.get("output")
            if tool_output and tool_output.get("suggestion"):
                tool_output["suggestion"] = anonymize_text(classifier, cfg, tool_output["suggestion"])
            if tool_output and tool_output.get("explanation"):
                tool_output["explanation"] = anonymize_text(classifier, cfg, tool_output["explanation"])

    for snapshot in record.get("editor_history", []):
        if snapshot.get("content"):
            snapshot["content"] = anonymize_text(classifier, cfg, snapshot["content"])

    for paste in record.get("paste_events", []):
        if paste.get("content"):
            paste["content"] = anonymize_text(classifier, cfg, paste["content"])
        if paste.get("pastedText"):
            paste["pastedText"] = anonymize_text(classifier, cfg, paste["pastedText"])

    for copy in record.get("copy_events", []):
        if copy.get("copiedText"):
            copy["copiedText"] = anonymize_text(classifier, cfg, copy["copiedText"])

    exit_survey = record.get("exit_survey")
    if exit_survey and exit_survey.get("comments"):
        exit_survey["comments"] = anonymize_text(classifier, cfg, exit_survey["comments"])

    return record


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="privacy-filter based de-identification pipeline")
    parser.add_argument("--config", default="settings.yml", help="Path to settings.yml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("Loading openai/privacy-filter (first run downloads the model)...")
    classifier = build_classifier(cfg)

    input_path = cfg["paths"]["input_path"]
    output_path = cfg["paths"]["output_path"]

    with open(input_path, "r", encoding="utf-8") as f_in:
        records = json.load(f_in)

    output_records = []
    for i, record in enumerate(records, start=1):
        print(f"--- Record {i} ({record.get('session_id')}) ---")
        output_records.append(anonymize_record(classifier, cfg, record))

    with open(output_path, "w", encoding="utf-8") as f_out:
        json.dump(output_records, f_out, indent=2, ensure_ascii=False)

    print(f"\nDone. Anonymized output written to: {output_path}")


if __name__ == "__main__":
    main()