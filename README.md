# Chatlog Deidentification 

This repository provides a high-performance, modular de-identification pipeline designed for the automated anonymization, sanitization, and detector evaluation of multi-turn AI chat logs and user interaction datasets, 
developed in collaboration with Katherine Van Koevering and Dr. Anjalie Field @ Johns Hopkins University Center for Language and Speech Processing.

Our work supports custom software built to capture detailed chatbot modifications, editor histories, and user interactions, serving as a critical data preparation layer to safeguard privacy in demographic studies 
on AI usage. The pipeline combines multi-layer ensemble detection, integrating transformer-based NER, pattern matching, and local LLM-assisted surrogate generation, with dedicated evaluation suites to benchmark 
standalone anonymization models while preserving dataset utility for downstream research.

We present two primary workflows:
1. Ensemble Pipeline (`pipeline/`): Unifies spaCy’s transformer-based Named Entity Recognition (NER), Microsoft Presidio’s pattern recognizers, and Hugging Face’s `openai/privacy-filter` into a single `AnalyzerEngine`.
   Supports static tag redaction, Faker synthetic surrogates, and context-aware LLM surrogates via Ollama.
2. Standalone Detector Evaluation Benchmarks (`detector_eval/`): Dedicated evaluation suites to isolate and benchmark individual detector architectures:
   * Presidio Suite (`detector_eval/presidio/`): Benchmarks baseline Presidio performance across configurable NLP backbones (spaCy transformer vs. Hugging Face NER models like `StanfordAIMI/stanford-deidentifier-base`).
   * Privacy Filter Suite (`detector_eval/privacy_filter/`): Runs direct token-classification inference using `openai/privacy-filter` with entity label mapping to standard Presidio tags.

---

### Pipeline Architecture & Key Features

* Multi-Layer Detection Stack: Combines three complementary detection layers with calibrated confidence scoring for balanced Presidio conflict resolution:
  * spaCy Transformer (`en_core_web_trf`): Extracts standard contextual named entities (`PERSON`, `LOCATION`, `ORGANIZATION`).
  * Presidio Pattern Recognizers: Matches deterministic patterns and checksums (`EMAIL_ADDRESS`, `PHONE_NUMBER`, `CREDIT_CARD`, `US_SSN`, `IP_ADDRESS`, `URL`, `IBAN_CODE`).
  * OpenAI Privacy Filter Integration (`openai/privacy-filter`): Wrapped as a custom Presidio `EntityRecognizer` to detect specialized targets such as `ACCOUNT_NUMBER` and `SECRET`.
* Standalone Evaluation Drivers: Isolated drivers in `detector_eval/` enable fine-grained benchmarking of standalone models against ground-truth datasets.
* Flexible Anonymization Modes (`presidio.operator`):
  * Static Tagging (`replace`): Converts detected PII into explicit `<ENTITY_TYPE>` tags.
  * Synthetic Surrogates (`surrogate`): Replaces sensitive values with plausible category-matched synthetic data using `Faker`.
  * Context-Aware LLM Surrogates (`surrogate_llm`): Replaces sensitive values with contextually fitting synthetic substitutes generated via a local Ollama model.
* Batched LLM Surrogate Generation: In `surrogate_llm` mode, all unique entities across a record are aggregated and sent in a single prompt to minimize inference latency and API overhead.
* Graceful Fallback Handling: Automatically degrades to `Faker` generation on a per-item basis if the local Ollama server times out, fails, or produces malformed output.
* Complex JSON Field Walking: Recursively traverses multi-turn chat exchanges, tool call inputs/outputs, survey responses, and editor histories while leaving structural metadata intact.
* Audit & Benchmarking Mode: Optional hit-count logging to track performance and output detailed breakdowns per entity type and recognizer source.
