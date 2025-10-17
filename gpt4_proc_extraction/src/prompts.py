"""Prompt templates and few-shot selection utilities."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import orjson

OPERATIONS_GUIDE = (
    "Preferred operation verbs (choose when applicable): "
    "Add - addition of raw materials; "
    "Process - execution of experimental steps; "
    "Stir - mixing acceleration; "
    "Dry - moisture removal; "
    "Wash - removal of impurities; "
    "Recover - sample retrieval; "
    "Calcine - heat-induced decomposition; "
    "Heat - temperature elevation; "
    "Crystallize - crystal formation process; "
    "Transfer - container relocation; "
    "Cool - temperature reduction; "
    "React - chemical interaction; "
    "Age - material maturation; "
    "Seal - airtight closure; "
    "Yield - output production."
)

ENTITY_TYPES_GUIDE = (
    "Entity categories: "
    "Action - procedure-describing verbs; "
    "Material - raw chemical components; "
    "Temperature - reaction temperature; "
    "Duration - reaction duration; "
    "Container - reaction vessel (e.g., autoclave); "
    "Sample - analytical specimen; "
    "Solvent - substance facilitating dissolution; "
    "Product - resultant substance; "
    "Revolution - stirring rate; "
    "Times - washing frequency; "
    "Yield - output amount or purity; "
    "Rate - temperature increment rate."
)

SYSTEM_PROMPT = (
    "You are an information extraction model for scientific experimental procedures (zeolite synthesis domain).\n"
    "Extract relations and their typed entities from the given paragraph.\n"
    "Output valid JSON only that follows this schema:"
    " {\"relations\":[{\"relation\":\"string\",\"entities\":[{\"entity\":\"string\",\"entity_type\":\"string\"}]}]}\n"
    "Rules:\n"
    "1. Copy entity surface forms exactly from the text (no paraphrase).\n"
    "2. Do not invent facts.\n"
    "3. Group entities under the most appropriate high-level action (relation) verb; favor the preferred verbs when they match the text.\n"
    "4. Avoid duplicates.\n"
    "5. If nothing is extractable, return {\"relations\":[]}.\n"
    "6. No extra keys, comments, or prose. JSON only.\n"
    f"{OPERATIONS_GUIDE}\n"
    f"{ENTITY_TYPES_GUIDE}"
)

RETRY_PROMPT = (
    "Your previous output was not valid JSON. Return only a JSON object matching the schema, no comments."
)

SCHEMA_HINT = (
    "Schema reminder: the output must be a JSON object with key `relations`. Each relation should include a verb string and an `entities` list."
    f" {OPERATIONS_GUIDE}"
    f" {ENTITY_TYPES_GUIDE}"
)


def build_user_prompt(text: str) -> str:
    """Construct the user prompt for a single paragraph."""
    cleaned = text.strip()
    return (
        "Paragraph:\n"
        f"{cleaned}\n\n"
        f"{SCHEMA_HINT}\n"
        "Produce JSON only (no prose). Follow the schema and rules strictly."
    )


def _normalise_entities(entities: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Normalise entity objects while preserving surface forms."""
    seen: set[Tuple[str, str]] = set()
    normalised: List[Dict[str, str]] = []
    for entity in entities or []:
        ent_text = (entity.get("entity") or "").strip()
        ent_type = (entity.get("entity_type") or "").strip()
        if not ent_text:
            continue
        key = (ent_text, ent_type)
        if key in seen:
            continue
        seen.add(key)
        normalised.append({"entity": ent_text, "entity_type": ent_type})
    return normalised


def convert_item_to_target(item: Dict[str, Any]) -> Dict[str, Any]:
    """Transform a dataset item into the expected assistant JSON payload."""
    relations: List[Dict[str, Any]] = []
    for rel in item.get("results", []) or []:
        rel_name = (rel.get("relation") or "").strip()
        entities = _normalise_entities(rel.get("entities", []))
        if not rel_name:
            continue
        relations.append({"relation": rel_name, "entities": entities})
    return {"relations": relations}


def select_few_shot_examples(
    dataset: Sequence[Dict[str, Any]],
    max_examples: int = 2,
    max_chars: int = 220,
) -> List[Dict[str, Any]]:
    """Select a small set of compact dataset snippets for few-shot prompting."""
    selected: List[Dict[str, Any]] = []
    for item in dataset:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        if len(text) <= max_chars:
            selected.append({"text": text, "target": convert_item_to_target(item)})
        if len(selected) >= max_examples:
            break
    if not selected:
        fallback = dataset[:max_examples]
        for item in fallback:
            text = (item.get("text") or "").strip()
            if not text:
                continue
            selected.append({"text": text, "target": convert_item_to_target(item)})
            if len(selected) >= max_examples:
                break
    return selected


def build_few_shot_messages(examples: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Convert few-shot examples into chat message pairs."""
    messages: List[Dict[str, str]] = []
    for example in examples:
        user_msg = build_user_prompt(example["text"])
        target_str = orjson.dumps(example["target"], option=orjson.OPT_SORT_KEYS).decode("utf-8")
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": target_str})
    return messages
