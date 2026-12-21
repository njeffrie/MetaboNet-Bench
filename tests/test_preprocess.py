"""Stages 1 and 2 of preprocessing (data/preprocess.py) on synthetic raw parquets."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.config import DEFAULT_CONFIG, file_config, load_config  # noqa: E402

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


def run_preprocess(tmp_path, raw, config=None):
    src = tmp_path / 'raw_test.parquet'
    raw.to_parquet(src, index=False)
    args = [sys.executable, ROOT / 'data' / 'preprocess.py', '--path_to_dataset', src]
    if config is not None:
        (tmp_path / 'config.yaml').write_text(yaml.safe_dump(config))
        args += ['--config', tmp_path / 'config.yaml']
    subprocess.run(args, check=True)
    return pd.read_parquet(tmp_path / 'metabonet_test.parquet')


def test_preprocess_keeps_patients_separate(tmp_path):
    meal = np.full(N, np.nan)
    meal[::60] = 30.0  # a meal every 5 hours
    # Patient 'a': a 20-minute CGM gap (3 missing readings) is interpolated,
    # two 65-minute gaps each split the sequence, and three absent rows are
    # regridded back in.
    a = patient('a', 'S1', meal, '2020-01-02',
                [(100, 103), (200, 212), (404, 416)]).drop(range(50, 53))
    raw = pd.concat([
        a,
        # No meal of their own, in a dataset with meals: kept (carbs 0); rule 3
        # of window selection gives them no window.
        patient('b', 'S1', np.nan, '2020-01-01'),
        patient('d', 'S1', 0.0, '2020-01-01'),
        # Dataset S3 has no carbs > 0 at all (NaN and explicit 0): excluded.
        patient('e', 'S3', np.nan, '2020-01-01'),
        patient('f', 'S3', 0.0, '2020-01-01'),
        patient('c', 'S2', meal, '2020-01-01'),
    ])
    out = run_preprocess(tmp_path, raw)

    assert set(out['PtID']) == {'a', 'b', 'c', 'd'}
    assert out.notna().all().all()
    assert np.isinf(out.loc[out['PtID'].isin(['b', 'd']), 'MinutesSinceMeal']).all()
    assert (out.groupby('SequenceID')['PtID'].nunique() == 1).all()
    steps = out.groupby('SequenceID')['DataDtTm'].diff().dropna()
    assert (steps == pd.Timedelta('5min')).all()
    a = out[out['PtID'] == 'a']
    assert a['SequenceID'].nunique() == 3
    assert len(a) == N - 24  # only the two long gaps are left out
    # interpolated and regridded CGM values are flagged as not observed
    assert (~a['CGMObserved']).sum() == 6

    assert file_config(tmp_path / 'metabonet_test.parquet') == load_config()
    summary = json.loads((tmp_path / 'metabonet_test.parquet.json').read_text())
    attrition = pd.DataFrame(summary['attrition'])
    assert list(attrition['participants']) == [6, 4, 4, 4, 4]
    assert list(attrition['datasets']) == [3, 2, 2, 2, 2]


def test_cgm_gap_threshold(tmp_path):
    # gaps of 3 missing readings (20 min between readings) and 4 (25 min)
    raw = patient('a', 'S1', 30.0, '2020-01-01', [(100, 103), (300, 304)])
    out = run_preprocess(tmp_path, raw)
    assert out['SequenceID'].nunique() == 2          # the 25-min gap splits
    assert len(out) == N - 4
    config = load_config()
    config['continuous_series']['cgm_max_interpolation_minutes'] = 30
    out30 = run_preprocess(tmp_path, raw, config)
    assert out30['SequenceID'].nunique() == 1        # both interpolated at 30 min
    assert len(out30) == N
    assert file_config(tmp_path / 'metabonet_test.parquet') == config


def test_missing_insulin_and_carbs_never_drop_rows(tmp_path):
    insulin = np.full(N, np.nan)
    insulin[0] = 1.0                 # recorded at 00:00 only
    carbs = np.full(N, np.nan)
    carbs[10] = 0.0                  # an explicit 0 is not a meal
    carbs[20] = 40.0                 # meal at 01:40
    out = run_preprocess(tmp_path, patient('a', 'S1', carbs, '2020-01-01').assign(insulin=insulin))
    assert len(out) == N
    assert (out['Insulin'].iloc[1:] == 0).all() and out['Carbs'].notna().all()
    assert np.isinf(out['MinutesSinceMeal'].iloc[:20]).all()
    assert out['MinutesSinceMeal'].iloc[20] == 0 and out['MinutesSinceMeal'].iloc[32] == 60


def test_mdi_participants_excluded(tmp_path):
    mixed = patient('x', 'S1', 20.0, '2020-01-01')
    mixed.loc[:10, 'insulin_delivery_device'] = 'Multiple Daily Injections'
    raw = pd.concat([patient('a', 'S1', 20.0, '2020-01-01'),
                     patient('m', 'S1', 20.0, '2020-01-01').assign(
                         insulin_delivery_modality='MDI'),
                     mixed])  # MDI on some rows only: the whole participant goes
    assert set(run_preprocess(tmp_path, raw)['PtID']) == {'a'}
    config = load_config()
    config['datasets_and_participants']['exclude_mdi_participants'] = False
    assert set(run_preprocess(tmp_path, raw, config)['PtID']) == {'a', 'm', 'x'}


def test_default_config_is_complete():
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert load_config() == config
    assert list(config) == ['datasets_and_participants', 'continuous_series',
                            'window_selection']
