"""CLI entry point to run GPT-4 relation extraction over the dataset."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from . import extractor, prompts
from .config import SETTINGS
from .io_utils import load_dataset, write_jsonl

LOGGER = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GPT-4 relation extraction")
    parser.add_argument("--input", type=Path, default=SETTINGS.default_input_path, help="Path to the input dataset JSON array")
    parser.add_argument("--out", type=Path, default=SETTINGS.default_predictions_path, help="Destination JSONL file for predictions")
    parser.add_argument("--model", type=str, default=SETTINGS.default_model, help="OpenAI model name")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic seed passed to the API")
    parser.add_argument("--max_items", type=int, default=-1, help="Limit the number of items processed (-1 for all)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    dataset = load_dataset(args.input)
    few_shot_examples = prompts.select_few_shot_examples(dataset)
    few_shot_messages = prompts.build_few_shot_messages(few_shot_examples)
    LOGGER.info("Selected %d few-shot examples", len(few_shot_examples))

    predictions = extractor.run_on_dataset(
        dataset=dataset,
        model=args.model,
        seed=args.seed,
        max_items=args.max_items,
        few_shot_messages=few_shot_messages,
    )

    write_jsonl(args.out, predictions)
    LOGGER.info("Wrote %d prediction records to %s", len(predictions), args.out)


if __name__ == "__main__":  # pragma: no cover
    main()
