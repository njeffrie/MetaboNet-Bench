"""GluForecast gets time-of-day and day-of-week inputs in training and prediction."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.config import load_config  # noqa: E402
from data.preprocess import write_preprocessed  # noqa: E402
from models.gluforecast import GluForecast, time_features  # noqa: E402


def test_time_features_exact_in_float64():
    ts = pd.to_datetime(['2021-03-01 00:00', '2021-03-01 06:00', '2021-03-04 12:00'])
    for stamps in (ts.values, ts.as_unit('ns').values.astype(np.int64),
                   ts.as_unit('ns').values.astype(np.int64).astype(float) / 1e9):
        f = time_features(stamps)
        # 2021-03-01 is a Monday; 1970-01-01 (phase 0 of the week) a Thursday.
        assert np.allclose(f[:, :2], [[0, 1], [1, 0], [0, -1]], atol=1e-6)
        assert np.allclose(f[0, 2:], [np.sin(4 / 7 * 2 * np.pi), np.cos(4 / 7 * 2 * np.pi)],
                           atol=1e-6)


def test_train_then_predict_uses_time(tmp_path, monkeypatch):
    ts = pd.date_range('2021-03-01', periods=400, freq='5min')
    df = pd.concat([pd.DataFrame({
        'PtID': f'p{i}', 'SequenceID': i, 'DatasetName': 'S', 'DataDtTm': ts,
        'CGM': 140 + 40 * np.sin(np.arange(400) / 20 + i),
        'Insulin': 0.1, 'Carbs': 0.0, 'CGMObserved': True, 'MinutesSinceMeal': 0.0,
    }) for i in range(8)])
    write_preprocessed(df[df['SequenceID'] >= 6], tmp_path / 'val.parquet', load_config())
    write_preprocessed(df[df['SequenceID'] < 6], tmp_path / 'train.parquet', load_config())
    hparams = {'model_type': 'gluforecast', 'train': {'batch_size': 16},
               'gluforecast': {'d_model': 16, 'n_heads': 2, 'n_layers': 1}}
    (tmp_path / 'hparams.json').write_text(json.dumps(hparams))
    subprocess.run(
        [sys.executable, ROOT / 'train' / 'train.py', '--models', 'gluforecast',
         '--feature_sets', 'cgm', '--data_path', 'train.parquet', '--val_data_path', 'val.parquet',
         '--hparams_json', 'hparams.json', '--epochs', '1'],
        cwd=tmp_path, check=True)

    ckpt = tmp_path / 'checkpoints' / 'gluforecast_cgm.pth'
    runner = GluForecast(ckpt, feature_set='cgm')
    cgm = np.stack([140 + 40 * np.sin(np.arange(180) / 20)] * 2)
    stamps = np.stack([ts[:180].as_unit('ns').values.astype(np.int64)] * 2).astype(float)
    stamps[1] += 6 * 3600e9  # same CGM, six hours later
    pred = runner.predict(stamps, cgm, None, None)
    assert pred.shape == (2, 12) and np.isfinite(pred).all()
    assert not np.allclose(pred[0], pred[1])

    # A checkpoint trained without time inputs is refused.
    old = torch.load(ckpt, weights_only=True)
    del old['time_inputs']
    torch.save(old, tmp_path / 'old.pth')
    with pytest.raises(ValueError, match='without time inputs'):
        GluForecast(tmp_path / 'old.pth', feature_set='cgm')
