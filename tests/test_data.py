"""Check Gate A dataset curation and partition integrity."""
from pathlib import Path

import pytest

from sentinel_ml.data import audit_dataset, load

DATA = Path('data/raw/rt-iot2022.zip')


def test_audit_and_partition_integrity():
    clean, parts, audit = audit_dataset(DATA)
    assert audit['ambiguous_vectors'] == 4
    assert audit['source_duplicate_rows_excluding_index'] == 5195
    assert not clean.duplicated(subset=clean.columns.drop(['Unnamed: 0', 'Attack_type']).tolist()).any()
    sets = [set(indices) for indices in parts.values()]
    assert sum(map(len, sets)) == len(set.union(*sets)) == len(clean)
    _, again, _ = audit_dataset(DATA)
    assert all(parts[k].equals(again[k]) for k in parts)


def test_checksum_rejected(tmp_path):
    path = tmp_path / 'bad.zip'
    path.write_bytes(b'not the archive')
    with pytest.raises(ValueError, match='checksum'):
        load(path)
