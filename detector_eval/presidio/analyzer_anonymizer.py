from presidio_analyzer import AnalyzerEngine, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from pprint import pprint
import json

analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()
input_path = "/home/shuan148/chatlog-deidentification/detector_eval/data_synthetic/phone_number.jsonl"

with open(input_path, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue

        record = json.loads(line)
        text_to_anonymize = record.get("text", "")

        if not text_to_anonymize:
            continue

        analyzer_results = analyzer.analyze(
            text=text_to_anonymize,
            entities=["PHONE_NUMBER"],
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
        