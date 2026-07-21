from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
import json
import re
 
analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()
 
input_path = "/data/shuan148/study_test_data.json"
output_path = "/data/shuan148/study_test_data_anonymized.json"
 
def anonymize_text(text):
    """Run a single string through the analyzer + anonymizer. Returns the text unchanged if empty/None."""
    if not text:
        return text
 
    analyzer_results = analyzer.analyze(text=text, language="en")
 
    if not analyzer_results:
        return text
 
    anonymized_results = anonymizer.anonymize(
        text=text,
        analyzer_results=analyzer_results,
        operators={"DEFAULT": OperatorConfig("replace")}
    )
    return anonymized_results.text
 
 
def anonymize_record(record):
    """Walk the known free-text fields of one session record and anonymize them in place."""
 
    # final_cover_letter (top-level string)
    if record.get("final_cover_letter"):
        record["final_cover_letter"] = anonymize_text(record["final_cover_letter"])
 
    # demographics.occupation (free-text field within an otherwise structured dict)
    demographics = record.get("demographics")
    if demographics and demographics.get("occupation"):
        demographics["occupation"] = anonymize_text(demographics["occupation"])
 
    # chat_exchanges: userMessage / assistantMessage / toolResult
    for exchange in record.get("chat_exchanges", []):
        if exchange.get("userMessage"):
            exchange["userMessage"] = anonymize_text(exchange["userMessage"])
        if exchange.get("assistantMessage"):
            exchange["assistantMessage"] = anonymize_text(exchange["assistantMessage"])
        
        for tool_result in exchange.get("toolResults", []):
            tool_input = tool_result.get("input")
            if tool_input and tool_input.get("suggestion"):
                tool_input["suggestion"] = anonymize_text(tool_input["suggestion"])
            if tool_input and tool_input.get("explanation"):
                tool_input["explanation"] = anonymize_text(tool_input["explanation"])

            tool_output = tool_result.get("output")
            if tool_output and tool_output.get("suggestion"):
                tool_output["suggestion"] = anonymize_text(tool_output["suggestion"])
            if tool_output and tool_output.get("explanation"):
                tool_output["explanation"] = anonymize_text(tool_output["explanation"])

 
    # editor_history: content
    for snapshot in record.get("editor_history", []):
        if snapshot.get("content"):
            snapshot["content"] = anonymize_text(snapshot["content"])
 
    # paste_events: content / pastedText
    for paste in record.get("paste_events", []):
        if paste.get("content"):
            paste["content"] = anonymize_text(paste["content"])
        if paste.get("pastedText"):
            paste["pastedText"] = anonymize_text(paste["pastedText"])
 
    # copy_events: copiedText
    for copy in record.get("copy_events", []):
        if copy.get("copiedText"):
            copy["copiedText"] = anonymize_text(copy["copiedText"])
 
    # exit_survey.comments
    exit_survey = record.get("exit_survey")
    if exit_survey and exit_survey.get("comments"):
        exit_survey["comments"] = anonymize_text(exit_survey["comments"])
 
    return record
 
 
with open(input_path, "r", encoding="utf-8") as f_in:
    records = json.load(f_in)
 
output_records = []
for i, record in enumerate(records, start=1):
    print(f"--- Record {i} ({record.get('session_id')}) ---")
    output_records.append(anonymize_record(record))
 
with open(output_path, "w", encoding="utf-8") as f_out:
    json.dump(output_records, f_out, indent=2, ensure_ascii=False)
 
print(f"\nDone. Anonymized output written to: {output_path}")