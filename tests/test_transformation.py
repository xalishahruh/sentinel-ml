"""Verify curation operations and the reproducible archive-to-Parquet workflow."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sentinel_ml.data import (CHECKSUM, add_binary_target, load, remove_ambiguous_vectors,
                              remove_duplicate_vectors, validate_processed)

SOURCE = Path('data/raw/rt-iot2022.zip')
OUTPUT = Path('data/processed/cleaned_dataset.parquet')
LOG = Path('data/processed/transformation_log.json')


def test_operations_preserve_inputs_and_first_source_label():
    frame = pd.DataFrame({'feature': [1, 1, 2, 2, 3],
                          'Attack_type': ['Thing_Speak', 'DOS_SYN_Hping', 'Thing_Speak', 'MQTT_Publish', 'DOS_SYN_Hping']})
    original = frame.copy(deep=True)
    labeled = add_binary_target(frame)
    assert labeled.binary_target.tolist() == [0, 1, 0, 0, 1]
    labeled_copy = labeled.copy(deep=True)
    unambiguous, conflicts = remove_ambiguous_vectors(labeled)
    unambiguous_copy = unambiguous.copy(deep=True)
    clean, duplicates = remove_duplicate_vectors(unambiguous)
    assert conflicts['ambiguous_vectors'] == 1
    assert conflicts['ambiguous_rows'] == 2
    assert duplicates['duplicate_rows_removed'] == 1
    assert clean.Attack_type.tolist() == ['Thing_Speak', 'DOS_SYN_Hping']
    assert_frame_equal(frame, original)
    assert_frame_equal(labeled, labeled_copy)
    assert_frame_equal(unambiguous, unambiguous_copy)


def test_altered_and_corrupt_archive_rejected(tmp_path):
    for contents in (b'not a zip', SOURCE.read_bytes() + b'altered' if SOURCE.exists() else b'altered'):
        path = tmp_path / 'bad.zip'
        path.write_bytes(contents)
        with pytest.raises(ValueError, match='checksum'):
            load(path)


@pytest.mark.skipif(not SOURCE.exists(), reason='Original archive not available')
def test_pipeline_reproducibility_and_audit():
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert source_hash == CHECKSUM
    env = {**os.environ, 'PYTHONPATH': 'src'}
    subprocess.run([sys.executable, 'data/transformation_script.py'], check=True, env=env)
    first_log = json.loads(LOG.read_text())
    first = pd.read_parquet(OUTPUT)
    parquet_hash = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    subprocess.run([sys.executable, 'data/transformation_script.py'], check=True, env=env)
    log = json.loads(LOG.read_text())
    second = pd.read_parquet(OUTPUT)
    assert_frame_equal(first, second)
    assert first_log == log
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_hash
    assert log['source_sha256'] == source_hash
    assert log['transformations'][6]['execution']['parquet_sha256'] == hashlib.sha256(OUTPUT.read_bytes()).hexdigest() == parquet_hash
    assert [step['step'] for step in log['transformations']] == list(range(1, 8))
    conflict = log['transformations'][3]
    assert conflict['execution']['conflicting_vectors'] == 4
    assert conflict['execution']['rows_removed'] == 107
    assert (conflict['execution']['removed_benign'], conflict['execution']['removed_malicious']) == (78, 29)
    assert conflict['execution']['rows_after'] == 123010
    assert conflict['validation'] == {'remaining_conflicting_vectors': 0, 'row_count_reconciled': True}
    assert log['transformations'][4]['execution']['rows_removed'] == 5099
    assert first.shape == (117911, 85)
    validate_processed(first)
    assert first.columns[-2:].tolist() == ['Attack_type', 'binary_target']
    assert log['transformations'][5]['execution']['binary_classes'] == {'0': 12011, '1': 105900}
    assert log['transformations'][6]['validation']['parquet_readback_equal']
    baseline = json.loads(Path('reports/data_audit.json').read_text())
    assert baseline['clean_classes'] == first.Attack_type.value_counts().to_dict()
    assert baseline['duplicate_classes'] == log['transformations'][4]['execution']['removed_classes']
