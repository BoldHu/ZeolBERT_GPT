# GPT-4 Experimental Procedure Extraction

This project runs GPT-4-based relation extraction on the `tot_dataset.json` corpus and evaluates predictions against the gold labels.

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env  # update OPENAI_API_KEY (and optionally base URL / model)
```

## Run Extraction

```bash
python -m src.run_extract \
  --input ./data/tot_dataset.json \
  --out ./outputs/predictions.jsonl \
  --model gpt-4o-mini \
  --seed 42 \
  --max_items -1
```

The script selects two concise few-shot exemplars from the dataset, injects them alongside the system prompt, and writes normalized JSONL predictions (`id`, `text`, `pred`).

## Evaluate Predictions

```bash
python -m src.run_eval \
  --input ./data/tot_dataset.json \
  --pred ./outputs/predictions.jsonl \
  --out ./outputs/metrics.json
```

The evaluator computes micro-averaged Precision/Recall/F1 for `(relation, entity, entity_type)` tuples and relation-only sets.

## Prompt Engineering Notes

- **System prompt** constrains the assistant to output only JSON matching `{"relations":[{"relation":"...","entities":[{"entity":"...","entity_type":"..."}]}]}` and emphasises surface-form fidelity.
- **Few-shot examples** are drawn dynamically from short dataset entries (first matching snippets), embedded directly in the chat history as user/assistant exchanges.
- **User prompt** reiterates the schema rules for each paragraph and demands JSON-only responses; the OpenAI client also enforces `response_format={"type": "json_object"}`.
- **Error recovery**: when parsing fails, the extractor re-prompts once with a stricter reminder before falling back to an empty prediction.

Outputs live in `./outputs/` by default (`predictions.jsonl`, `metrics.json`).
