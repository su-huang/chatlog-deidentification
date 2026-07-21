import json

with open("/data/shuan148/study_test_data.json") as f:
    records = json.load(f)

with open("/data/shuan148/study_test_data.jsonl", "w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")
