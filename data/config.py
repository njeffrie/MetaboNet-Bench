"""Preprocessing configuration (data/preprocessing.yaml)."""
import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / 'preprocessing.yaml'
METADATA_KEY = b'metabonet_preprocessing'


def load_config(path=None) -> dict:
    """Read a preprocessing configuration; it must have every default key."""
    config = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    default = yaml.safe_load(DEFAULT_CONFIG.read_text())
    for stage, params in default.items():
        missing = set(params) - set(config.get(stage) or {})
        unknown = set(config.get(stage) or {}) - set(params)
        if missing or unknown:
            raise ValueError(f'{path}: stage {stage!r} lacks {sorted(missing)} '
                             f'or has unknown {sorted(unknown)}')
    return config


def file_config(parquet_path) -> dict:
    """The configuration a preprocessed parquet was written with."""
    metadata = pq.read_schema(parquet_path).metadata or {}
    if METADATA_KEY not in metadata:
        raise ValueError(f'{parquet_path} has no preprocessing configuration: '
                         'rerun data/preprocess.py on it.')
    return json.loads(metadata[METADATA_KEY])
