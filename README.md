# Zeolite Procedure Relation Extraction

This workspace demonstrates an end-to-end GPT-4-powered pipeline for extracting structured experimental procedure relations from scientific text. The main implementation lives under `gpt4_proc_extraction/` and consumes the labeled corpus in `data/tot_dataset.json`.

## What¡¯s Inside

- **Dataset** ¨C `data/tot_dataset.json` contains paragraphs annotated with relations (`React`, `Add`, `Stir`, etc.) and typed entities (`material`, `container`, ...).
- **Pipeline package** ¨C `gpt4_proc_extraction/` is a minimal, runnable project that loads the dataset, prompts OpenAI GPT-4 (`gpt-4o-mini` by default), and normalizes the predictions.
- **Outputs** ¨C Generated files land in `gpt4_proc_extraction/outputs/` (`predictions.jsonl` and `metrics.json`).

## Quick Start

```bash
cd gpt4_proc_extraction
python -m venv .venv
. .venv/Scripts/activate  # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env  # add your OPENAI_API_KEY
```

## Run Extraction

```bash
python -m src.run_extract \
  --input ../data/tot_dataset.json \
  --out ./outputs/predictions.jsonl \
  --model gpt-4o-mini \
  --seed 42 \
  --max_items -1
```

## Evaluate Predictions

```bash
python -m src.run_eval \
  --input ../data/tot_dataset.json \
  --pred ./outputs/predictions.jsonl \
  --out ./outputs/metrics.json
```

The evaluator reports micro-averaged Precision, Recall, and F1 for both `(relation, entity, entity_type)` tuples and relation-only comparisons.

## Prompt & Retry Strategy

- System prompt enforces JSON-only responses with the required schema and surface-form fidelity.
- Two short few-shot examples are drawn dynamically from the dataset and included as user/assistant turns.
- Responses are parsed with `orjson`; on failure, the extractor re-prompts once before returning an empty structure.

Feel free to adapt the prompt heuristics, add caching, or integrate alternative evaluation metrics as you iterate.
