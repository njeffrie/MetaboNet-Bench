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
    # Patient 'a': a 15-minute CGM gap is interpolated, two 60-minute gaps
    # each split the sequence, and three absent rows are regridded back in.
    a = patient('a', 'S1', meal, '2020-01-02',
                [(100, 103), (200, 212), (404, 416)]).drop(range(50, 53))
    raw = pd.concat([
        a,
        # No carb records and earlier timestamps than 'a': must be dropped,
        # not zero-filled off the back of the neighbouring patient.
        patient('b', 'S1', np.nan, '2020-01-01'),
        patient('c', 'S2', meal, '2020-01-01'),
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
    assert len(a) == N - 24  # only the two 60-minute gaps are left out
