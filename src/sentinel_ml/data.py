"""Integrity checks and deterministic curation of RT-IoT2022."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CHECKSUM = 'bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e'
BENIGN = {'Thing_Speak', 'MQTT_Publish', 'Wipro_bulb'}
LABELS = BENIGN | {'DOS_SYN_Hping', 'ARP_poisioning', 'NMAP_UDP_SCAN', 'NMAP_XMAS_TREE_SCAN', 'NMAP_OS_DETECTION', 'NMAP_TCP_scan', 'DDOS_Slowloris', 'Metasploit_Brute_Force_SSH', 'NMAP_FIN_SCAN'}
SEED = 42


def load(path):
    """Load and validate the source archive at path and return its DataFrame."""
    path = Path(path)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != CHECKSUM:
        raise ValueError(f'Unexpected archive checksum {checksum}; verify the original dataset source.')
    with ZipFile(path) as archive:
        if archive.namelist() != ['RT_IOT2022']:
            raise ValueError('Unexpected ZIP members; expected only RT_IOT2022.')
        frame = pd.read_csv(archive.open('RT_IOT2022'))
    columns = json.loads(Path(__file__).with_name('schema.json').read_text())
    if frame.shape != (123117, 85) or frame.columns.tolist() != columns:
        raise ValueError('Unexpected dataset shape or columns; inspect the archive and schema.')
    if set(frame.Attack_type.dropna()) != LABELS or frame.Attack_type.isna().any():
        raise ValueError('Unexpected or missing target labels; inspect Attack_type before proceeding.')
    numeric = frame.drop(columns=['proto', 'service', 'Attack_type'])
    if not all(pd.api.types.is_numeric_dtype(t) for t in numeric.dtypes):
        raise ValueError('Unexpected non-numeric field; inspect source schema.')
    if frame.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError('Missing or infinite values detected; investigate before curation.')
    return frame


def add_binary_target(frame):
    """Return a copy with benign (0) and malicious (1) targets derived from Attack_type."""
    return frame.assign(binary_target=(~frame.Attack_type.isin(BENIGN)).astype(int))


def predictor_columns(frame):
    """Return predictor names, excluding the export index and both targets."""
    return frame.columns.drop(['Unnamed: 0', 'Attack_type', 'binary_target'], errors='ignore').tolist()


def remove_ambiguous_vectors(frame):
    """Remove all rows in predictor groups with conflicting binary targets and return their audit."""
    predictors = predictor_columns(frame)
    conflicting = frame.binary_target.groupby([frame[c] for c in predictors], dropna=False).transform('nunique').gt(1)
    removed = frame.loc[conflicting]
    audit = {'ambiguous_vectors': len(removed[predictors].drop_duplicates()),
             'ambiguous_rows': len(removed), 'ambiguous_classes': removed.Attack_type.value_counts().to_dict(),
             'ambiguous_binary': removed.binary_target.value_counts().sort_index().to_dict()}
    return frame.loc[~conflicting].copy(), audit


def remove_duplicate_vectors(frame):
    """Keep the first row per predictor vector and return counts of removed rows."""
    duplicate = frame.duplicated(subset=predictor_columns(frame), keep='first')
    removed = frame.loc[duplicate]
    audit = {'duplicate_rows_removed': len(removed), 'duplicate_classes': removed.Attack_type.value_counts().to_dict(),
             'duplicate_binary': removed.binary_target.value_counts().sort_index().to_dict()}
    return frame.loc[~duplicate].copy(), audit


def validate_processed(frame):
    """Validate the processed schema, targets, numeric values and unique predictor vectors."""
    columns = json.loads(Path(__file__).with_name('schema.json').read_text())[1:] + ['binary_target']
    if frame.columns.tolist() != columns or frame.isna().any().any():
        raise ValueError('Unexpected processed columns or missing values.')
    numeric = frame.drop(columns=['proto', 'service', 'Attack_type'])
    if not all(pd.api.types.is_numeric_dtype(t) for t in numeric.dtypes) or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError('Unexpected or non-finite processed numeric values.')
    if not set(frame.Attack_type).issubset(LABELS) or not frame.binary_target.equals((~frame.Attack_type.isin(BENIGN)).astype(int)):
        raise ValueError('Unexpected processed labels or binary mapping.')
    if frame.duplicated(subset=predictor_columns(frame)).any():
        raise AssertionError('Duplicate predictor vectors remain after curation.')


def curate(frame):
    """Curate source rows without changing the input; return the original columns and audit."""
    labeled = add_binary_target(frame)
    eligible, ambiguity = remove_ambiguous_vectors(labeled)
    clean, duplicates = remove_duplicate_vectors(eligible)
    audit = {'original_rows': len(frame), 'original_classes': frame.Attack_type.value_counts().to_dict(),
             **ambiguity, 'duplicate_rows_removed': duplicates['duplicate_rows_removed'],
             'duplicate_classes': duplicates['duplicate_classes'], 'clean_rows': len(clean),
             'clean_classes': clean.Attack_type.value_counts().to_dict(),
             'clean_binary': clean.binary_target.value_counts().sort_index().to_dict()}
    return clean.drop(columns='binary_target'), audit


def split(frame):
    """Return deterministic stratified positional indices for each partition."""
    if 'binary_target' not in frame or frame.binary_target.isna().any():
        raise ValueError('Expected binary_target containing only 0 and 1.')
    y = frame.binary_target.to_numpy(copy=False)
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Expected binary_target containing only 0 and 1.')
    positions = np.arange(len(frame), dtype=np.int32)
    train, rest = train_test_split(positions, test_size=.4, stratify=y, random_state=SEED)
    validation, test = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=SEED)
    return {'train': train, 'validation': validation, 'test': test}


def audit_dataset(path):
    """Return curated rows, split indices and a dataset audit for an archive."""
    frame = load(path)
    clean, audit = curate(frame)
    labeled = add_binary_target(clean[['Attack_type']])
    parts = split(labeled)
    audit['source_sha256'] = CHECKSUM
    audit['source_duplicate_rows_excluding_index'] = int(frame.drop(columns='Unnamed: 0').duplicated().sum())
    audit['missing_values'] = int(frame.isna().sum().sum())
    audit['infinite_numeric_values'] = int(np.isinf(frame.select_dtypes(include='number').to_numpy()).sum())
    audit['split_seed'] = SEED
    audit['partitions'] = {name: {'rows': len(idx), 'binary': labeled.binary_target.iloc[idx].value_counts().sort_index().to_dict()} for name, idx in parts.items()}
    return clean, parts, audit
