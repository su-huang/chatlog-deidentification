"""
Analysis stage: builds the Presidio AnalyzerEngine used by the pipeline.

Combines, in one registry:
- spaCy transformer NLP engine (en_core_web_trf) -> PERSON, LOCATION, ORGANIZATION
- Presidio's built-in pattern recognizers -> EMAIL_ADDRESS, PHONE_NUMBER,
  CREDIT_CARD, US_SSN, IP_ADDRESS, URL, IBAN_CODE, etc.
- openai/privacy-filter wrapped as a custom Presidio recognizer, adding
  ACCOUNT_NUMBER and SECRET (not covered by anything else in the stack).

Presidio's own conflict resolution merges overlapping spans across all of
these sources by score when analyzer.analyze() is called.
"""

from presidio_analyzer import (
    AnalyzerEngine,
    EntityRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from transformers import pipeline as hf_pipeline


# ---------------------------------------------------------------------------
# privacy-filter wrapped as a Presidio EntityRecognizer
# ---------------------------------------------------------------------------

PRIVACY_FILTER_LABEL_MAP = {
    "private_person": "PERSON",
    "private_email": "EMAIL_ADDRESS",
    "private_phone": "PHONE_NUMBER",
    "private_address": "LOCATION",
    "private_url": "URL",
    "private_date": "DATE_TIME",
    "account_number": "ACCOUNT_NUMBER",   # not covered by spaCy or Presidio's defaults
    "secret": "SECRET",                     # not covered by spaCy or Presidio's defaults
}


class PrivacyFilterRecognizer(EntityRecognizer):
    def __init__(self, model_name, device, min_score, aggregation_strategy, default_score):
        self.min_score = min_score
        self.default_score = default_score
        self.classifier = hf_pipeline(
            task="token-classification",
            model=model_name,
            aggregation_strategy=aggregation_strategy,
            device=device,
        )
        super().__init__(
            supported_entities=sorted(set(PRIVACY_FILTER_LABEL_MAP.values())),
            name="PrivacyFilterRecognizer",
            supported_language="en",
        )

    def load(self):
        pass  # model is already loaded in __init__

    def analyze(self, text, entities, nlp_artifacts=None):
        results = []
        for pred in self.classifier(text):
            score = pred.get("score", 1.0)
            if score < self.min_score:
                continue
            mapped = PRIVACY_FILTER_LABEL_MAP.get(pred["entity_group"])
            if mapped is None:
                continue
            if entities and mapped not in entities:
                continue
            # Calibrate score to the same rough scale Presidio's other
            # recognizers use, so conflict resolution isn't skewed by one
            # source's raw softmax confidence dominating everything.
            calibrated_score = min(score, self.default_score)
            results.append(
                RecognizerResult(
                    entity_type=mapped,
                    start=pred["start"],
                    end=pred["end"],
                    score=calibrated_score,
                )
            )
        return results


# ---------------------------------------------------------------------------
# Analyzer construction
# ---------------------------------------------------------------------------

def build_analyzer(cfg):
    nlp_cfg = cfg["nlp_engine"]
    nlp_configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": nlp_cfg.get("spacy_model", "en_core_web_trf")}],
    }
    provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
    nlp_engine = provider.create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine)

    presidio_cfg = cfg["presidio"]

    pf_cfg = cfg["privacy_filter"]
    if pf_cfg.get("enabled", True):
        pf_recognizer = PrivacyFilterRecognizer(
            model_name=pf_cfg.get("model_name", "openai/privacy-filter"),
            device=pf_cfg.get("device", -1),
            min_score=pf_cfg.get("min_score", 0.5),
            aggregation_strategy=pf_cfg.get("aggregation_strategy", "simple"),
            default_score=pf_cfg.get("calibrated_score", 0.7),
        )
        analyzer.registry.add_recognizer(pf_recognizer)

    return analyzer


def analyze_text(analyzer, text, cfg):
    """Run analysis on a single string. Returns a list of RecognizerResult,
    or an empty list if the text is empty/None."""
    if not text:
        return []

    presidio_cfg = cfg["presidio"]
    return analyzer.analyze(
        text=text,
        language=presidio_cfg.get("language", "en"),
        entities=presidio_cfg.get("entities") or None,
        score_threshold=presidio_cfg.get("score_threshold", 0.0),
        return_decision_process=cfg.get("audit", {}).get("enabled", False),
    )