"""CLI entry point for computing extraction metrics."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from .evaluate import evaluate_dataset
from .io_utils import load_dataset, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GPT-4 extraction predictions")
    parser.add_argument("--input", type=Path, help="Ground-truth dataset JSON file")
    parser.add_argument("--pred", type=Path, help="Predictions JSONL file")
    parser.add_argument("--out", type=Path, default=Path("./outputs/metrics.json"), help="Where to store metrics JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    dataset = load_dataset(args.input)
    predictions = list(read_jsonl(args.pred))
    metrics = evaluate_dataset(dataset, predictions)

    write_json(args.out, metrics)
    LOGGER.info("Precision: %.3f Recall: %.3f F1: %.3f", metrics["micro_tuple"]["precision"], metrics["micro_tuple"]["recall"], metrics["micro_tuple"]["f1"])
    LOGGER.info("Metrics saved to %s", args.out)


if __name__ == "__main__":  # pragma: no cover
    main()
