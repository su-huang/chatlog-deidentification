from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from pprint import pprint
import json
 
analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()
 
input_path = "/home/shuan148/chatlog-deidentification/detector_eval/data_synthetic/small_chatlog.jsonl"
output_path = "/home/shuan148/chatlog-deidentification/detector_eval/data_synthetic/small_chatlog_anonymized.jsonl"
 
address_pattern = Pattern(
    name="street_address_pattern",
    regex=r"\b\d{1,6}\s+([A-Z][a-z]+\s?){1,3}(St|Street|Ave|Avenue|Blvd|Boulevard|Rd|Road|Dr|Drive|Ln|Lane|Way|Ct|Court)\b",
    score=0.6
)
 
address_recognizer = PatternRecognizer(
    supported_entity="STREET_ADDRESS",
    patterns=[address_pattern]
)
 
us_states = ["AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA",
             "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
             "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT",
             "VA","WA","WV","WI","WY"]
 
state_recognizer = PatternRecognizer(
    supported_entity="US_STATE",
    deny_list=us_states
)
 
analyzer.registry.add_recognizer(state_recognizer)
analyzer.registry.add_recognizer(address_recognizer)
 
with open(input_path, "r", encoding="utf-8") as f_in, \
     open(output_path, "w", encoding="utf-8") as f_out:
 
    for line_num, line in enumerate(f_in, start=1):
        line = line.strip()
        if not line:
            continue
 
        record = json.loads(line)
        text_to_anonymize = record.get("text", "")
 
        if not text_to_anonymize:
            # No text to anonymize -> write the record through unchanged
            f_out.write(json.dumps(record) + "\n")
            continue
 
        analyzer_results = analyzer.analyze(
            text=text_to_anonymize,
            language="en"
        )
 
        print(f"--- Line {line_num} ---")
        print(analyzer_results)
 
        for match in analyzer_results:
            print(text_to_anonymize[match.start:match.end])
 
        anonymized_results = anonymizer.anonymize(
            text=text_to_anonymize,
            analyzer_results=analyzer_results,
            operators={"DEFAULT": OperatorConfig("replace")}
        )
 
        print(f"text: {anonymized_results.text}")
 
        # Preserve all original fields, just swap in the anonymized text
        output_record = dict(record)
        output_record["text"] = anonymized_results.text
 
        f_out.write(json.dumps(output_record) + "\n")
 
print(f"\nDone. Anonymized output written to: {output_path}")