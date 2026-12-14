"""End-to-end test: train Ridge and LightGBM on a tiny parquet, and load the
committed Ridge weights through the benchmark registry."""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.models import get_model  # noqa: E402


def test_train_tabular_and_load_ridge(tmp_path):
    ts = pd.date_range('2021-03-01', periods=400, freq='5min')
    pd.concat([pd.DataFrame({
        'PtID': f'p{i}', 'SequenceID': i, 'DatasetName': 'S', 'DataDtTm': ts,
        'CGM': 140 + 40 * np.sin(np.arange(400) / 20 + i),
        'Insulin': 0.1, 'Carbs': 0.0, 'Keep': True,
    }) for i in range(8)]).to_parquet(tmp_path / 'train.parquet')
    for args in (['ridge'], ['lightgbm', 'cgm']):
        subprocess.run([sys.executable, ROOT / 'train' / 'train_tabular.py',
                        args[0], tmp_path / 'train.parquet', tmp_path,
                        *args[1:]], check=True)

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
