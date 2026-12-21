"""End-to-end test: train Gluformer on a tiny parquet, then benchmark it."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.gluformer import gluformer_features  # noqa: E402
from data.config import load_config  # noqa: E402
from data.preprocess import write_preprocessed  # noqa: E402
from models.models import get_model  # noqa: E402


def test_train_then_predict(tmp_path, monkeypatch):
    ts = pd.date_range('2020-12-31 23:30', periods=400, freq='5min')
    df = pd.concat([pd.DataFrame({
        'PtID': f'p{i}', 'SequenceID': i, 'DatasetName': 'S', 'DataDtTm': ts,
        'CGM': 140 + 40 * np.sin(np.arange(400) / 20 + i),
        'Insulin': 0.1, 'Carbs': 0.0, 'CGMObserved': True, 'MinutesSinceMeal': 0.0,
    }) for i in range(8)])
    # Validation holds other participants, as data/build_splits.py writes it.
    write_preprocessed(df[df['SequenceID'] >= 6], tmp_path / 'val.parquet', load_config())
    write_preprocessed(df[df['SequenceID'] < 6], tmp_path / 'train.parquet', load_config())
    hparams = {'model_type': 'gluformer', 'train': {'batch_size': 16},
               'gluformer': {'d_model': 24, 'n_heads': 4, 'd_fcn': 32}}
    (tmp_path / 'hparams.json').write_text(json.dumps(hparams))
    subprocess.run(
        [sys.executable, ROOT / 'train' / 'train.py', '--models', 'gluformer',
         '--feature_sets', 'cgm', '--data_path', 'train.parquet', '--val_data_path', 'val.parquet',
         '--hparams_json', 'hparams.json', '--epochs', '2'],
        cwd=tmp_path, check=True)

    monkeypatch.chdir(tmp_path)  # checkpoints/ is resolved from the cwd
    runner = get_model('gluformer-cgm')
    ns = ts[:180].as_unit('ns').values.astype(np.int64).astype(float)
    cgm = 140 + 40 * np.sin(np.arange(180) / 20)
    pred = runner.predict(np.stack([ns] * 3), np.stack([cgm] * 3), None, None)
    assert pred.shape == (3, 12) and np.isfinite(pred).all()

    # Time features of 2020-12-31 23:30 and of one hour later, whatever the
    # resolution the timestamps arrive in.
    expected = [366 / 182.5 - 1, 31 / 15.5 - 1, 3 / 3.5 - 1, 23 / 12 - 1, 0,
                1 / 182.5 - 1, 1 / 15.5 - 1, 4 / 3.5 - 1, -1, 0]
    for stamps in (ts.as_unit('us').values, ns):
        features = gluformer_features(stamps[:1], [100])
        assert np.allclose(features[0, 1:], expected, atol=1e-6)
