"""End-to-end test: train Ridge and LightGBM on a tiny parquet, and load the
committed Ridge weights through the benchmark registry."""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.config import load_config  # noqa: E402
from data.preprocess import write_preprocessed  # noqa: E402
from models.models import get_model  # noqa: E402
from models.tabular_local import TabularLocal  # noqa: E402


def test_train_tabular_and_load_ridge(tmp_path):
    ts = pd.date_range('2021-03-01', periods=400, freq='5min')
    df = pd.concat([pd.DataFrame({
        'PtID': f'p{i}', 'SequenceID': i, 'DatasetName': 'S', 'DataDtTm': ts,
        'CGM': 140 + 40 * np.sin(np.arange(400) / 20 + i),
        'Insulin': 0.1, 'Carbs': 0.0, 'CGMObserved': True, 'MinutesSinceMeal': 0.0,
    }) for i in range(8)])
    # Validation holds other participants, as data/build_splits.py writes it.
    write_preprocessed(df[df['SequenceID'] >= 6], tmp_path / 'val.parquet', load_config())
    write_preprocessed(df[df['SequenceID'] < 6], tmp_path / 'train.parquet', load_config())
    # Tune (Ridge alpha, two LightGBM trials), then train with the result.
    data = [tmp_path / 'train.parquet', tmp_path / 'val.parquet']
    tuned = tmp_path / 'tabular.json'
    for args in (['ridge'], ['lightgbm', 'cgm', '--n_trials', '2', '--subset', '1']):
        subprocess.run([sys.executable, ROOT / 'train' / 'tune_tabular.py',
                        args[0], *data, tuned, *args[1:]], check=True)
    params = json.loads(tuned.read_text())
    assert set(params['ridge']) == {'cgm', 'insulin', 'carbs', 'all'}
    assert params['lightgbm']['cgm']['early_stopping_rounds'] > 0
    for args in (['ridge'], ['lightgbm', 'cgm']):
        subprocess.run([sys.executable, ROOT / 'train' / 'train_tabular.py',
                        args[0], *data, tmp_path, *args[1:], '--hparams', tuned], check=True)

    x = np.full((2, 74), 140.0)
    x[:, -2:] = 0, 1  # hour_sin, hour_cos at midnight
    with open(tmp_path / 'models' / 'ridge_all.pkl', 'rb') as f:
        ridge = pickle.load(f)
    assert ridge['config']['n_features'] == 74
    assert np.isfinite(ridge['model'].predict(x)).all()
    boosters = list((tmp_path / 'weights' / 'lightgbm_cgm').glob('horizon_*'))
    assert len(boosters) == 12

    flat = np.full((2, 180), 140.0)
    stamps = np.tile(ts[:180].as_unit('ns').values.astype(np.int64), (2, 1))
    pred = get_model('ridge-all').predict(
        stamps.astype(float), flat, flat * 0, flat * 0)
    assert pred.shape == (2, 12) and np.abs(pred - 140).max() < 20

    # The trained folder itself loads as a benchmark model (METABONET_TABULAR_DIR).
    for kind, variant in (('ridge', 'all'), ('lightgbm', 'cgm')):
        local = TabularLocal(kind, variant, tmp_path).predict(
            stamps, flat, flat * 0, flat * 0)
        assert local.shape == (2, 12) and np.isfinite(local).all()
    assert np.allclose(TabularLocal('ridge', 'all', tmp_path).predict(
        stamps, flat, flat * 0, flat * 0), ridge['model'].predict(x))
