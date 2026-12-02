"""Verify curation operations and the reproducible archive-to-Parquet workflow."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sentinel_ml.data import (
    CHECKSUM,
    add_binary_target,
    load,
    remove_ambiguous_vectors,
    remove_duplicate_vectors,
    validate_processed,
)

SOURCE = Path("data/raw/rt-iot2022.zip")
OUTPUT = Path("data/processed/cleaned_dataset.parquet")
LOG = Path("data/processed/transformation_log.json")


def test_operations_preserve_inputs_and_first_source_label():
    frame = pd.DataFrame(
        {
            "feature": [1, 1, 2, 2, 3],
            "Attack_type": [
                "Thing_Speak",
                "DOS_SYN_Hping",
                "Thing_Speak",
                "MQTT_Publish",
                "DOS_SYN_Hping",
            ],
        }
    )
    original = frame.copy(deep=True)
    labeled = add_binary_target(frame)
    assert labeled.binary_target.tolist() == [0, 1, 0, 0, 1]
    labeled_copy = labeled.copy(deep=True)
    unambiguous, conflicts = remove_ambiguous_vectors(labeled)
    unambiguous_copy = unambiguous.copy(deep=True)
    clean, duplicates = remove_duplicate_vectors(unambiguous)
    assert conflicts["ambiguous_vectors"] == 1
    assert conflicts["ambiguous_rows"] == 2
    assert duplicates["duplicate_rows_removed"] == 1
    assert clean.Attack_type.tolist() == ["Thing_Speak", "DOS_SYN_Hping"]
    assert_frame_equal(frame, original)
    assert_frame_equal(labeled, labeled_copy)
    assert_frame_equal(unambiguous, unambiguous_copy)


def test_altered_and_corrupt_archive_rejected(tmp_path):
    for contents in (
        b"not a zip",
        SOURCE.read_bytes() + b"altered" if SOURCE.exists() else b"altered",
    ):
        path = tmp_path / "bad.zip"
        path.write_bytes(contents)
        with pytest.raises(ValueError, match="checksum"):
            load(path)


def test_saved_transformation_provenance():
    """Check the existing curated output without regenerating the data or log."""
    log = json.loads(LOG.read_text())
    frame = pd.read_parquet(OUTPUT)
    assert (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        == CHECKSUM
        == log["source_sha256"]
    )
    assert (
        hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
        == log["transformations"][6]["execution"]["parquet_sha256"]
    )
    assert [step["step"] for step in log["transformations"]] == list(range(1, 8))
    assert log["transformations"][3]["execution"]["rows_removed"] == 107
    assert log["transformations"][4]["execution"]["rows_removed"] == 5099
    assert frame.shape == (117911, 85)
    validate_processed(frame)
    audit = json.loads(Path("reports/data_audit.json").read_text())
    assert audit["clean_classes"] == frame.Attack_type.value_counts().to_dict()
