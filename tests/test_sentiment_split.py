"""Verify isolation and reporting of synthetic sentiment validation data."""

from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.benchmark_analyzers import benchmark_sentiment
from scripts.prepare_callcenter_data import generate_dataset, split_examples, write_csv


def test_generated_splits_are_disjoint() -> None:
    """Repetition within each split must never cross the split boundary."""
    train, val = generate_dataset()
    assert (len(train), len(val)) == (3500, 500)
    assert {row["text"].casefold() for row in train}.isdisjoint(
        row["text"].casefold() for row in val
    )
    assert {row["label"] for row in val} == {"positiv", "neutral", "negativ"}


def test_conflicting_labels_are_rejected() -> None:
    """Case and whitespace variants must agree."""
    rows = [{"text": "Bra svar", "label": "positiv"}, {"text": " BRA  svar", "label": "neutral"}]
    with pytest.raises(ValueError, match="Conflicting"):
        split_examples(rows, 1, 1)


def test_benchmark_reports_leakage(tmp_path: Path) -> None:
    """Report the number of affected rows separately from the distinct text count."""
    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    write_csv(str(train), [{"text": "Bra svar", "label": "positiv"}])
    write_csv(str(val), [{"text": " BRA  svar", "label": "positiv"}] * 2)
    with patch("scripts.benchmark_analyzers.run_evaluation") as evaluate:
        evaluate.return_value = ({"accuracy": 1.0, "macro_f1": 1.0}, [])
        report = benchmark_sentiment({"train_file": str(train), "testset": str(val)})
    assert report["distinct_texts"] == 1
    assert report["rows_in_training"] == 2
