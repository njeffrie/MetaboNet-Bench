"""Participant splits on tiny MetaboNet-like train and test files."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_splits import load_train_val, sample_sequences  # noqa: E402
from data.config import load_config  # noqa: E402
from data.preprocess import write_preprocessed  # noqa: E402


def rows(source, pid, start, n, is_test):
    return pd.DataFrame({
        'source_file': source, 'id': pid, 'is_test': is_test, 'CGM': 120.0,
        'date': pd.date_range(start, periods=n, freq='5min')})


def test_splits_keep_test_participants_out(tmp_path):
    train = pd.concat(
        [rows(s, f'p{i}', '2021-01-01', 10, False) for s in ('A', 'B') for i in range(20)]
        # p_mixed is split in time by MetaboNet: earlier rows in train, later in test.
        + [rows('A', 'p_mixed', '2021-01-01', 10, False)])
    test = pd.concat([rows('A', 'p_mixed', '2021-02-01', 10, True),
                      rows('B', 'p_test', '2021-02-01', 10, True)])
    train.to_parquet(tmp_path / 'train.parquet')
    test.to_parquet(tmp_path / 'test.parquet')
    out = tmp_path / 'splits'
    subprocess.run([sys.executable, ROOT / 'data' / 'build_splits.py',
                    '--metabonet', tmp_path / 'train.parquet',
                    '--metabonet', tmp_path / 'test.parquet', '--out_dir', out],
                   check=True)

    groups = pd.read_csv(out / 'participant_split.csv').set_index(['source_file', 'id'])['group']
    assert groups[('A', 'p_mixed')] == groups[('B', 'p_test')] == 'test'
    # 15 % of the 20 non-test participants of each dataset go to validation.
    assert (groups == 'validation').groupby(level='source_file').sum().tolist() == [3, 3]

    tr = pd.read_parquet(out / 'train_raw.parquet')
    va = pd.read_parquet(out / 'validation_raw.parquet')
    assert not tr['is_test'].any() and not va['is_test'].any()
    assert ('p_test' not in set(tr['id'])) and ('p_mixed' not in set(va['id']))
    # The earlier MetaboNet train rows of p_mixed go to training.
    assert (tr['id'] == 'p_mixed').sum() == 10
    assert not set(zip(tr['source_file'], tr['id'])) & set(zip(va['source_file'], va['id']))


def test_load_train_val_checks_participants_and_config(tmp_path):
    config = load_config()
    df = pd.DataFrame({'DatasetName': ['A', 'A'], 'PtID': ['p1', 'p2'], 'CGM': [1.0, 2.0]})
    write_preprocessed(df, tmp_path / 'train.parquet', config)
    write_preprocessed(df.iloc[1:], tmp_path / 'val.parquet', config)
    with pytest.raises(ValueError, match='1 participants'):
        load_train_val(tmp_path / 'train.parquet', tmp_path / 'val.parquet')
    write_preprocessed(df.iloc[1:].assign(DatasetName='B'), tmp_path / 'val.parquet', config)
    train, val = load_train_val(tmp_path / 'train.parquet', tmp_path / 'val.parquet')
    assert len(train) == 2 and len(val) == 1
    assert train.attrs['window_selection'] == config['window_selection']
    other = load_config()
    other['window_selection']['meal_lookback_minutes'] = 360
    write_preprocessed(df.iloc[1:].assign(DatasetName='B'), tmp_path / 'val.parquet', other)
    with pytest.raises(ValueError, match='different configurations'):
        load_train_val(tmp_path / 'train.parquet', tmp_path / 'val.parquet')


def test_sample_sequences_keeps_whole_sequences():
    df = pd.DataFrame({'SequenceID': np.repeat(np.arange(10), 5), 'CGM': 1.0})
    sub = sample_sequences(df, 0.3, seed=0)
    assert sub['SequenceID'].nunique() == 3
    assert (sub.groupby('SequenceID').size() == 5).all()
    assert sample_sequences(df, 1.0, seed=0) is df
