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

Our pipeline de-identifies free-text fields in study session JSON records using an ensemble of:
1. spaCy transformer NER (`en_core_web_trf`): Context-based `PERSON`, `LOCATION`, `ORGANIZATION` detection
2. Presidio's built-in pattern recognizers: Regex-based `EMAIL_ADDRESS`, `PHONE_NUMBER`, `CREDIT_CARD`, `US_SSN`, `IP_ADDRESS`, `URL`, `IBAN_CODE`, etc.
3. [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter): A local HuggingFace token-classification model, registered as an additional Presidio recognizer. Also the only source for `ACCOUNT_NUMBER` and `SECRET`.
All three run inside a single Presidio `AnalyzerEngine`, so overlapping detections are reconciled automatically by Presidio's built-in conflict resolution (higher-scoring source wins).
 
Detected spans can then be handled three ways (`presidio.operator` in `settings.yml`):
 
| Mode | What happens | Example |
|---|---|---|
| `replace` | Tag the span with its entity type | `Microsoft` → `<ORGANIZATION>` |
| `surrogate` | Replace with a category-matched fake value (local, via [Faker](https://faker.readthedocs.io/)) | `Microsoft` → `Rivera-Bennett Solutions` |
| `surrogate_llm` | Replace with a context-aware fake value (local, via [Ollama](https://ollama.com) + Llama) | `Microsoft` (cloud context) → a plausible cloud provider |
 
Everything, including the LLM step, runs entirely locally. No chat-log text is ever sent to a third-party API.
 
---

### Pipeline Setup & Usage

#### 1. Set up the conda environment
 
```bash
cd pipeline
conda env create -f environment.yml
conda activate presidio          # or whatever name is set at the top of environment.yml
```
 
If you're updating an existing environment instead of creating a new one:
```bash
conda env update -f environment.yml --prune
```
 
#### GPU support (optional but recommended)
 
`environment.yml` installs a CUDA build of `torch` and `spacy[cuda12x]` by default. Two things to check:
 
- Match the CUDA version to your actual driver (`nvidia-smi` shows this at the top). If you're not on CUDA 12.x, edit the `--extra-index-url` line in `environment.yml` (e.g. `cu118` instead of `cu121`) and `cuda12x` → `cuda11x` for spaCy, before creating the env.
- Verify it actually picked up the GPU after setup:
```bash
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
  If `cupy` (spaCy's GPU dependency) is missing or mismatched with your driver, spaCy silently falls back to CPU with no error.
- To force a specific device or disable GPU: `export PRESIDIO_DEVICE=cuda` (or `cpu`) before running.
 
#### 2. Download the spaCy transformer model
 
```bash
python -m spacy download en_core_web_trf
```
 
#### 3. `openai/privacy-filter` setup
 
No manual download step needed as the first pipeline run automatically pulls the model (~1.5B params, few GB) from the HuggingFace Hub and caches it locally (typically under `~/.cache/huggingface`). Subsequent runs use the cache.
 
Device (CPU vs GPU) is set in `settings.yml` under `privacy_filter.device` (`-1` = CPU, `0` = first GPU).
 
#### 4. Ollama setup (only needed for `operator: surrogate_llm`)
   
Ollama's installer script assumes root/systemd access, which usually isn't available on a shared server. Manual install instead:
 
```bash
mkdir -p ~/ollama
curl -L https://ollama.com/download/ollama-linux-amd64.tar.zst -o ~/ollama-linux-amd64.tar.zst
zstd -d ~/ollama-linux-amd64.tar.zst -o ~/ollama-linux-amd64.tar
tar -xf ~/ollama-linux-amd64.tar -C ~/ollama
```
 
Add to PATH:
 
```bash
echo 'export PATH="$HOME/ollama/bin:$PATH"' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH="$HOME/ollama/lib/ollama:$LD_LIBRARY_PATH"' >> ~/.bashrc
source ~/.bashrc
ollama -v   # should print a client version, with a "could not connect" warning (expected -- no server running yet)
```
 
Start the server and pull the model:
 
```bash
nohup ollama serve > ~/ollama.log 2>&1 &
sleep 2
ollama -v   # should now print both client and server versions
ollama pull llama3.1:8b
```
 
Verify:

```bash
ollama list
```
 
#### 5. Configure `settings.yml`
 
Key sections:
 
```yaml
nlp_engine:
  spacy_model: en_core_web_trf     # spaCy model used for tokenization + PERSON/LOCATION/ORGANIZATION NER
 
presidio:
  operator: replace                 # replace | surrogate | surrogate_llm
  score_threshold: 0.0               # drop detections below this confidence
  entities: []                        # [] = detect everything; or list specific types to restrict to
  surrogate:
    consistency_scope: record        # record | global -- see note below
    locale: en_US
    seed: null                        # set an int for reproducible Faker output
 
llm_surrogate:                         # only used when operator: surrogate_llm
  model: llama3.1:8b
  host: http://localhost:11434
  temperature: 0.1
  context_window_chars: 60
  timeout_seconds: 60
 
privacy_filter:
  enabled: true
  model_name: openai/privacy-filter
  device: -1                          # -1 = CPU, 0 = first GPU
  min_score: 0.5
 
paths:
  input_path: /data/shuan148/study_test_data.json
  output_path: /data/shuan148/study_test_data_anonymized.json
 
audit:
  enabled: false                       # set true to log which recognizer caught each entity
  report_path: audit_report.json
```
 
`consistency_scope: record` vs `global`: determines whether the same original value (e.g. "Microsoft") maps to the same surrogate value only within one session record, or across the entire dataset run. `record` (default) is recommended as it keeps each transcript internally coherent without every occurrence of a common name/company converging on one fake value across the whole dataset.
 
#### 6. Run it
 
```bash
python main.py --config settings.yml
```
 
Progress prints per record (`--- Record N (session_id) ---`); the anonymized output is written to `paths.output_path`.
 
If `audit.enabled: true`, a breakdown of hits by recognizer and entity type is also written to `audit.report_path` — useful for comparing recall/precision contribution across the three detection sources.

---

### Pipeline Usage Recommendations
1. Start with `operator: replace` on a sample to sanity-check detection recall/precision before trusting a surrogate mode.
2. Turn on `audit.enabled: true` to see whether `PrivacyFilterRecognizer` is adding coverage beyond spaCy-trf + Presidio's regex set, or just duplicating it.
3. `SECRET` and `ACCOUNT_NUMBER` are only detected by `privacy-filter`, so if you ever set `privacy_filter.enabled: false`, you lose those categories entirely.
4. `SECRET` and `NRP` are never converted to surrogate values, even in `surrogate`/`surrogate_llm` mode.
5. If running `surrogate_llm` on the same machine as `en_core_web_trf` and `privacy-filter`, watch for memory contention between all three models, especially on a single GPU.
