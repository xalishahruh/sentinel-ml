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


def curate(frame):
    predictors = frame.columns.drop(['Unnamed: 0', 'Attack_type']).tolist()
    binary = (~frame.Attack_type.isin(BENIGN)).astype(int)
    # transform retains every row in a conflicting predictor group, including duplicates.
    conflicting = binary.groupby([frame[c] for c in predictors], dropna=False).transform('nunique').gt(1)
    eligible = frame.loc[~conflicting]
    duplicate = eligible.duplicated(subset=predictors, keep='first')
    clean = eligible.loc[~duplicate].copy()
    audit = {'original_rows': len(frame), 'original_classes': frame.Attack_type.value_counts().to_dict(),
             'ambiguous_vectors': int(frame.loc[conflicting, predictors].drop_duplicates().shape[0]),
             'ambiguous_rows': int(conflicting.sum()), 'ambiguous_classes': frame.loc[conflicting, 'Attack_type'].value_counts().to_dict(),
             'ambiguous_binary': binary.loc[conflicting].value_counts().sort_index().to_dict(),
             'duplicate_rows_removed': int(duplicate.sum()), 'duplicate_classes': eligible.loc[duplicate, 'Attack_type'].value_counts().to_dict(),
             'clean_rows': len(clean), 'clean_classes': clean.Attack_type.value_counts().to_dict(),
             'clean_binary': (~clean.Attack_type.isin(BENIGN)).astype(int).value_counts().sort_index().to_dict()}
    if clean.duplicated(subset=predictors).any():
        raise AssertionError('Duplicate predictor vectors remain after curation.')
    return clean, audit


def split(clean):
    y = (~clean.Attack_type.isin(BENIGN)).astype(int)
    train, rest = train_test_split(clean.index, test_size=.4, stratify=y, random_state=SEED)
    validation, test = train_test_split(rest, test_size=.5, stratify=y.loc[rest], random_state=SEED)
    return {'train': train, 'validation': validation, 'test': test}


def audit_dataset(path):
    frame = load(path)
    clean, audit = curate(frame)
    parts = split(clean)
    audit['source_sha256'] = CHECKSUM
    audit['source_duplicate_rows_excluding_index'] = int(frame.drop(columns='Unnamed: 0').duplicated().sum())
    audit['missing_values'] = int(frame.isna().sum().sum())
    audit['infinite_numeric_values'] = int(np.isinf(frame.select_dtypes(include='number').to_numpy()).sum())
    audit['split_seed'] = SEED
    audit['partitions'] = {name: {'rows': len(idx), 'binary': (~clean.loc[idx, 'Attack_type'].isin(BENIGN)).astype(int).value_counts().sort_index().to_dict()} for name, idx in parts.items()}
    return clean, parts, audit
