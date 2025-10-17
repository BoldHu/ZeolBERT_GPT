"""High-level extraction pipeline that calls GPT-4 via the OpenAI SDK."""
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence

import orjson

from . import prompts
from .config import resolve_model
from .openai_client import safe_chat_complete

LOGGER = logging.getLogger(__name__)


def _dedupe_entities(entities: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    cleaned: List[Dict[str, str]] = []
    for item in entities or []:
        ent_text = (item.get("entity") or "").strip()
        ent_type = (item.get("entity_type") or "").strip()
        if not ent_text:
            continue
        key = (ent_text, ent_type)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"entity": ent_text, "entity_type": ent_type})
    return cleaned


def _normalise_payload(payload: Dict[str, object]) -> Dict[str, List[Dict[str, object]]]:
    relations_output: List[Dict[str, object]] = []
    raw_relations = payload.get("relations", []) if isinstance(payload, dict) else []
    if not isinstance(raw_relations, list):
        return {"relations": []}
    for rel in raw_relations:
        if not isinstance(rel, dict):
            continue
        relation_name = (rel.get("relation") or "").strip()
        if not relation_name:
            continue
        entities = rel.get("entities", [])
        if not isinstance(entities, list):
            entities = []
        relations_output.append(
            {
                "relation": relation_name,
                "entities": _dedupe_entities(entities),
            }
        )
    return {"relations": relations_output}


def _parse_response(raw: str) -> Optional[Dict[str, List[Dict[str, object]]]]:
    try:
        payload = orjson.loads(raw)
    except orjson.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return _normalise_payload(payload)


def extract_relations(
    text: str,
    model: Optional[str] = None,
    seed: Optional[int] = None,
    few_shot_messages: Optional[Sequence[Dict[str, str]]] = None,
) -> Dict[str, List[Dict[str, object]]]:
    """Extract relations from *text* using the configured GPT model."""
    effective_model = resolve_model(model)
    messages: List[Dict[str, str]] = [{"role": "system", "content": prompts.SYSTEM_PROMPT}]
    if few_shot_messages:
        messages.extend(list(few_shot_messages))
    messages.append({"role": "user", "content": prompts.build_user_prompt(text)})

    raw = safe_chat_complete(messages=messages, model=effective_model, seed=seed)
    parsed = _parse_response(raw)
    if parsed is not None:
        return parsed

    LOGGER.warning("Retrying after JSON parse failure.")
    messages.append({"role": "assistant", "content": raw})
    messages.append({"role": "user", "content": prompts.RETRY_PROMPT})
    retry_raw = safe_chat_complete(messages=messages, model=effective_model, seed=seed)
    retry_parsed = _parse_response(retry_raw)
    if retry_parsed is not None:
        return retry_parsed

    LOGGER.error("Falling back to empty relations after two invalid responses.")
    return {"relations": []}


def run_on_dataset(
    dataset: Sequence[Dict[str, object]],
    model: Optional[str] = None,
    seed: Optional[int] = None,
    max_items: int = -1,
    few_shot_messages: Optional[Sequence[Dict[str, str]]] = None,
) -> List[Dict[str, object]]:
    """Run extraction over the dataset, returning prediction records."""
    predictions: List[Dict[str, object]] = []
    limit = len(dataset) if max_items is None or max_items < 0 else min(len(dataset), max_items)
    for idx, item in enumerate(dataset):
        if idx >= limit:
            break
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str):
            LOGGER.warning("Skipping item %s without text field", idx)
            continue
        pred = extract_relations(
            text=text,
            model=model,
            seed=seed,
            few_shot_messages=few_shot_messages,
        )
        predictions.append({"id": idx, "text": text, "pred": pred})
        if (idx + 1) % 10 == 0:
            LOGGER.info("Processed %d examples", idx + 1)
    return predictions
