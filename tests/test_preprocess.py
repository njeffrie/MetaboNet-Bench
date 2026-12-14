"""End-to-end test of data/preprocess.py on a synthetic raw parquet."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N = 700  # 5-minute samples per patient


def patient(pid, source, carbs, start, cgm_gaps=()):
    cgm = np.full(N, 100.0)
    for lo, hi in cgm_gaps:
        cgm[lo:hi] = np.nan
    return pd.DataFrame({
        'CGM': cgm, 'insulin': 0.1, 'carbs': carbs, 'id': pid,
        'date': pd.date_range(start, periods=N, freq='5min'),
        'source_file': source, 'insulin_delivery_device': 'pump',
        'insulin_delivery_modality': 'AID'})


def test_preprocess_keeps_patients_separate(tmp_path):
    meal = np.full(N, np.nan)
    meal[::60] = 30.0  # a meal every 5 hours
    # Patient 'a': a 20-minute CGM gap is interpolated, a 25-minute and a
    # 60-minute gap each split the sequence, and three absent rows are
    # regridded back in.
    a = patient('a', 'S1', meal, '2020-01-02',
                [(100, 104), (200, 205), (404, 416)]).drop(range(50, 53))
    # Patient 'c': meals at steps 0 and 400 only, 150 minutes without insulin
    # from step 300 (too long) and 120 minutes from step 600 (allowed).
    c = patient('c', 'S2', np.nan, '2020-01-01')
    c.loc[[0, 400], 'carbs'] = 30.0
    c.loc[300:329, 'insulin'] = np.nan
    c.loc[600:623, 'insulin'] = 0.0
    raw = pd.concat([
        a,
        # A dataset with no carb records must be dropped.
        patient('b', 'S3', np.nan, '2020-01-01'),
        c,
    ])
    src = tmp_path / 'raw_test.parquet'
    raw.to_parquet(src, index=False)
    subprocess.run([sys.executable, ROOT / 'data' / 'preprocess.py',
                    '--path_to_dataset', src], check=True)
    out = pd.read_parquet(tmp_path / 'metabonet_test.parquet')

    assert set(out['PtID']) == {'a', 'c'}
    assert out.notna().all().all()
    assert (out.groupby('SequenceID')['PtID'].nunique() == 1).all()
    steps = out.groupby('SequenceID')['DataDtTm'].diff().dropna()
    assert (steps == pd.Timedelta('5min')).all()
    a = out[out['PtID'] == 'a']
    assert a['SequenceID'].nunique() == 3
    assert len(a) == N - 17  # only the 25- and 60-minute gaps are left out
    # A window starting at step i is kept when a meal lies in the 24 hours
    # before its prediction (i <= 108 or i >= 221) and its input avoids the
    # 150 minutes without insulin (not 145 <= i <= 305).
    i = np.arange(N)
    assert (out[out['PtID'] == 'c']['Keep'] == (
        (i <= 108) | ((i >= 306) & (i <= N - 192)))).all()
