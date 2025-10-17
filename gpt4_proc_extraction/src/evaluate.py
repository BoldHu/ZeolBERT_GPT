"""Evaluation utilities for relation and entity tuple metrics."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .prompts import convert_item_to_target

TupleType = Tuple[str, str, str]


def _tuples_from_gold(item: Dict[str, object]) -> Set[TupleType]:
    target = convert_item_to_target(item)
    tuples: Set[TupleType] = set()
    for relation in target.get("relations", []):
        rel_name = relation.get("relation") or ""
        for entity in relation.get("entities", []):
            ent_text = entity.get("entity") or ""
            ent_type = entity.get("entity_type") or ""
            if rel_name and ent_text:
                tuples.add((rel_name, ent_text, ent_type))
    return tuples


def _tuples_from_pred(item: Dict[str, object]) -> Set[TupleType]:
    tuples: Set[TupleType] = set()
    relations = item.get("pred", {}).get("relations", []) if isinstance(item.get("pred"), dict) else []
    if not isinstance(relations, list):
        return tuples
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        rel_name = (relation.get("relation") or "").strip()
        if not rel_name:
            continue
        entities = relation.get("entities", [])
        if not isinstance(entities, list):
            continue
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            ent_text = (entity.get("entity") or "").strip()
            ent_type = (entity.get("entity_type") or "").strip()
            if ent_text:
                tuples.add((rel_name, ent_text, ent_type))
    return tuples


def _relations_from_gold(item: Dict[str, object]) -> Set[str]:
    target = convert_item_to_target(item)
    return {relation.get("relation") for relation in target.get("relations", []) if relation.get("relation")}


def _relations_from_pred(item: Dict[str, object]) -> Set[str]:
    relations: Set[str] = set()
    pred_relations = item.get("pred", {}).get("relations", []) if isinstance(item.get("pred"), dict) else []
    if not isinstance(pred_relations, list):
        return relations
    for relation in pred_relations:
        if not isinstance(relation, dict):
            continue
        rel_name = (relation.get("relation") or "").strip()
        if rel_name:
            relations.add(rel_name)
    return relations


def _micro_stats(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_dataset(
    gold_dataset: Sequence[Dict[str, object]],
    predictions: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Compute tuple-level and relation-level micro metrics."""
    pred_map = {int(item.get("id")): item for item in predictions if "id" in item}
    gold_tuples: Set[TupleType] = set()
    pred_tuples: Set[TupleType] = set()
    gold_relations: Set[str] = set()
    pred_relations: Set[str] = set()

    for idx, gold_item in enumerate(gold_dataset):
        gold_tuples.update(_tuples_from_gold(gold_item))
        gold_relations.update(_relations_from_gold(gold_item))
        pred_item = pred_map.get(idx, {"pred": {"relations": []}})
        pred_tuples.update(_tuples_from_pred(pred_item))
        pred_relations.update(_relations_from_pred(pred_item))

    tuple_tp = len(gold_tuples & pred_tuples)
    tuple_fp = len(pred_tuples - gold_tuples)
    tuple_fn = len(gold_tuples - pred_tuples)

    rel_tp = len(gold_relations & pred_relations)
    rel_fp = len(pred_relations - gold_relations)
    rel_fn = len(gold_relations - pred_relations)

    return {
        "micro_tuple": _micro_stats(tuple_tp, tuple_fp, tuple_fn),
        "micro_relation": _micro_stats(rel_tp, rel_fp, rel_fn),
        "counts": {
            "gold_tuples": len(gold_tuples),
            "pred_tuples": len(pred_tuples),
            "gold_relations": len(gold_relations),
            "pred_relations": len(pred_relations),
        },
    }
