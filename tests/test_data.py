"""Check dataset curation and partition integrity."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from sentinel_ml.data import BENIGN, SEED, audit_dataset, load, split

DATA = Path("data/raw/rt-iot2022.zip")
PROCESSED = Path("data/processed/cleaned_dataset.parquet")


def test_audit_and_partition_integrity():
    clean, parts, audit = audit_dataset(DATA)
    assert audit["ambiguous_vectors"] == 4
    assert audit["source_duplicate_rows_excluding_index"] == 5195
    assert not clean.duplicated(
        subset=clean.columns.drop(["Unnamed: 0", "Attack_type"]).tolist()
    ).any()
    baseline = json.loads(Path("reports/data_audit.json").read_text())
    assert json.loads(json.dumps(audit)) == baseline

    # Compare actual source rows with the original label-index split.
    y = (~clean.Attack_type.isin(BENIGN)).astype(int)
    old_train, old_rest = train_test_split(
        clean.index, test_size=0.4, stratify=y, random_state=SEED
    )
    old_validation, old_test = train_test_split(
        old_rest, test_size=0.5, stratify=y.loc[old_rest], random_state=SEED
    )
    for name, old in zip(
        ("train", "validation", "test"), (old_train, old_validation, old_test)
    ):
        assert clean.index[parts[name]].equals(old)

    processed = pd.read_parquet(PROCESSED)
    again = split(processed)
    positions = np.concatenate(list(parts.values()))
    assert all(indices.dtype == np.int32 for indices in parts.values())
    assert np.array_equal(np.sort(positions), np.arange(len(processed)))
    assert all(np.array_equal(parts[name], again[name]) for name in parts)
    for name, indices in parts.items():
        assert (
            processed.iloc[indices].Attack_type.tolist()
            == clean.iloc[indices].Attack_type.tolist()
        )
        assert processed.iloc[
            indices
        ].binary_target.value_counts().sort_index().to_dict() == {
            int(k): v for k, v in baseline["partitions"][name]["binary"].items()
        }
        assert len(indices) == baseline["partitions"][name]["rows"]


def test_split_independent_of_index_labels():
    frame = pd.DataFrame({"binary_target": [0, 1] * 50, "row": range(100)})
    relabeled = frame.set_axis([f"row-{i // 2}" for i in range(len(frame))])
    parts = split(frame)
    other = split(relabeled)
    assert [len(parts[name]) for name in ("train", "validation", "test")] == [
        60,
        20,
        20,
    ]
    assert all(np.array_equal(parts[name], other[name]) for name in parts)
    for indices in parts.values():
        assert frame.iloc[indices].row.tolist() == relabeled.iloc[indices].row.tolist()
        assert frame.iloc[indices].binary_target.value_counts().to_dict() == {
            0: len(indices) // 2,
            1: len(indices) // 2,
        }


@pytest.mark.parametrize(
    "values", [[0, 1, 2], [0, 1, -1], [0, 1, np.nan], [0, 1, pd.NA], [0, 1, "1"]]
)
def test_split_rejects_invalid_targets(values):
    with pytest.raises(ValueError, match="binary_target"):
        split(pd.DataFrame({"binary_target": values}))


def test_split_rejects_missing_target():
    with pytest.raises(ValueError, match="binary_target"):
        split(pd.DataFrame({"Attack_type": ["Thing_Speak"]}))


def test_checksum_rejected(tmp_path):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="checksum"):
        load(path)
