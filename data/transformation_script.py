#!/usr/bin/env python3
"""Transform the validated RT-IoT2022 archive into Parquet and a provenance log."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from sentinel_ml.data import (
    add_binary_target,
    load,
    remove_ambiguous_vectors,
    remove_duplicate_vectors,
    validate_processed,
)

SOURCE = Path("data/raw/rt-iot2022.zip")
OUTPUT = Path("data/processed/cleaned_dataset.parquet")
LOG = Path("data/processed/transformation_log.json")


def sha256(path):
    """Return the SHA-256 digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(
    step,
    operation,
    description,
    file,
    function,
    before,
    after,
    execution=None,
    validation=None,
):
    """Describe an executed stage with its row counts and checks."""
    return {
        "step": step,
        "operation": operation,
        "description": description,
        "implementation": {"file": file, "function": function},
        "execution": {"rows_before": before, "rows_after": after, **(execution or {})},
        "validation": validation or {},
    }


def main():
    """Run the seven transformations and write the validated dataset and log."""
    implementation = "src/sentinel_ml/data.py"
    script = "data/transformation_script.py"
    steps = []

    # Step 1 - Load and validate the archive
    # Reject any source that does not match the approved schema and checksum.
    raw_df = load(SOURCE)
    steps.append(
        record(
            1,
            "load_and_validate",
            "Validate the original archive, schema and traffic labels.",
            implementation,
            "load",
            len(raw_df),
            len(raw_df),
            validation={"source_validated": True},
        )
    )
    print(f"Raw observations: {len(raw_df):,}")

    # Step 2 - Remove the exported index
    # The exported row number is not a traffic predictor.
    without_index_df = raw_df.drop(columns="Unnamed: 0")
    steps.append(
        record(
            2,
            "remove_exported_index",
            "Remove the exported row index.",
            script,
            "main",
            len(raw_df),
            len(without_index_df),
            validation={"index_removed": "Unnamed: 0" not in without_index_df},
        )
    )

    # Step 3 - Construct the binary target
    # Map the established benign traffic labels to zero and all other labels to one.
    labeled_df = add_binary_target(without_index_df)
    steps.append(
        record(
            3,
            "construct_binary_target",
            "Map traffic labels to benign and malicious targets.",
            implementation,
            "add_binary_target",
            len(without_index_df),
            len(labeled_df),
            {
                "binary_classes": labeled_df.binary_target.value_counts()
                .sort_index()
                .to_dict()
            },
            {"mapping_validated": True},
        )
    )

    # Step 4 - Remove contradictory-label observations
    # Exclude all observations associated with predictor vectors having conflicting binary labels.
    rows_before = len(labeled_df)
    unambiguous_df, conflict_audit = remove_ambiguous_vectors(labeled_df)
    rows_removed = rows_before - len(unambiguous_df)
    _, remaining_conflicts = remove_ambiguous_vectors(unambiguous_df)
    steps.append(
        record(
            4,
            "remove_ambiguous_predictor_vectors",
            "Exclude observations whose identical predictor values have contradictory binary labels.",
            implementation,
            "remove_ambiguous_vectors",
            rows_before,
            len(unambiguous_df),
            {
                "conflicting_vectors": conflict_audit["ambiguous_vectors"],
                "rows_removed": rows_removed,
                "removed_benign": conflict_audit["ambiguous_binary"].get(0, 0),
                "removed_malicious": conflict_audit["ambiguous_binary"].get(1, 0),
                "removed_classes": conflict_audit["ambiguous_classes"],
            },
            {
                "remaining_conflicting_vectors": remaining_conflicts[
                    "ambiguous_vectors"
                ],
                "row_count_reconciled": rows_before - rows_removed
                == len(unambiguous_df),
            },
        )
    )
    print(f"Ambiguous observations removed: {rows_removed:,}")
    print(f"Remaining observations: {len(unambiguous_df):,}")

    # Step 5 - Remove duplicate vectors
    # Keep the first source observation for each remaining predictor vector.
    cleaned_df, duplicate_audit = remove_duplicate_vectors(unambiguous_df)
    steps.append(
        record(
            5,
            "remove_duplicate_predictor_vectors",
            "Keep the first observation for each predictor vector.",
            implementation,
            "remove_duplicate_vectors",
            len(unambiguous_df),
            len(cleaned_df),
            {
                "rows_removed": duplicate_audit["duplicate_rows_removed"],
                "removed_classes": duplicate_audit["duplicate_classes"],
                "removed_binary": duplicate_audit["duplicate_binary"],
            },
            {
                "row_count_reconciled": len(unambiguous_df)
                - duplicate_audit["duplicate_rows_removed"]
                == len(cleaned_df)
            },
        )
    )
    print(
        f"Duplicate observations removed: {duplicate_audit['duplicate_rows_removed']:,}"
    )

    # Step 6 - Validate the cleaned dataset
    # Check the schema, targets, numeric values and predictor uniqueness before export.
    validate_processed(cleaned_df)
    steps.append(
        record(
            6,
            "validate_cleaned_dataset",
            "Validate the final schema, targets, values and predictor uniqueness.",
            implementation,
            "validate_processed",
            len(cleaned_df),
            len(cleaned_df),
            {
                "columns": len(cleaned_df.columns),
                "classes": cleaned_df.Attack_type.value_counts().to_dict(),
                "binary_classes": cleaned_df.binary_target.value_counts()
                .sort_index()
                .to_dict(),
            },
            {
                "processed_validated": True,
                "remaining_duplicate_vectors": 0,
                "remaining_conflicting_vectors": 0,
            },
        )
    )
    print(f"Final dataset: {len(cleaned_df):,} rows, {len(cleaned_df.columns)} columns")

    # Step 7 - Export and verify
    # Read the Parquet back to ensure it preserves the processed data.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_parquet(OUTPUT, index=False)
    pd.testing.assert_frame_equal(
        cleaned_df.reset_index(drop=True), pd.read_parquet(OUTPUT)
    )
    steps.append(
        record(
            7,
            "export_parquet_and_log",
            "Export Parquet and record execution provenance after readback validation.",
            script,
            "main",
            len(cleaned_df),
            len(cleaned_df),
            {"parquet_path": OUTPUT.as_posix(), "parquet_sha256": sha256(OUTPUT)},
            {"parquet_readback_equal": True},
        )
    )
    log = {
        "dataset": "RT-IoT2022",
        "source_archive": SOURCE.as_posix(),
        "source_sha256": sha256(SOURCE),
        "transformations": steps,
        "limitations": [
            "Ambiguous-vector exclusion removes hard-to-distinguish traffic.",
            "Deduplication changes traffic frequencies and class distributions.",
            "When source labels share a binary class and predictors, the retained source label depends on source order.",
        ],
    }
    LOG.write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
