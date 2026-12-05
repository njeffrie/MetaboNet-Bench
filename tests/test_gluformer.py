"""End-to-end test: train Gluformer on a tiny parquet, then benchmark it."""
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
N = 400  # 5-minute samples per sequence

from models.gluformer import gluformer_features  # noqa: E402
from models.models import get_model  # noqa: E402


def test_features_cross_new_year():
    """Calendar features are right whatever the timestamp resolution."""
    ts = pd.date_range('2020-12-31 23:30', periods=2, freq='5min')
    expected = [100,
                366 / 182.5 - 1, 31 / 15.5 - 1, 3 / 3.5 - 1, 23 / 12 - 1, 0,
                1 / 182.5 - 1, 1 / 15.5 - 1, 4 / 3.5 - 1, -1, 0]
    for stamps in (ts.as_unit('us').values, ts.as_unit('ns').values,
                   ts.as_unit('ns').values.astype(np.int64).astype(float)):
        features = gluformer_features(stamps, [100, 100])
        assert np.allclose(features[0], expected, atol=1e-6)


def test_train_then_predict(tmp_path):
    t = np.arange(N)
    pd.concat([pd.DataFrame({
        'PtID': f'p{i}', 'SequenceID': i, 'DatasetName': 'S',
        'DataDtTm': pd.date_range('2020-12-30', periods=N, freq='5min'),
        'CGM': 140 + 40 * np.sin(t / 20 + i), 'Insulin': 0.0, 'Carbs': 0.0,
    }) for i in range(8)]).to_parquet(tmp_path / 'train.parquet')
    hparams = {'model_type': 'gluformer', 'train': {'batch_size': 16},
               'gluformer': {'d_model': 24, 'n_heads': 4, 'd_fcn': 32}}
    (tmp_path / 'hparams.json').write_text(json.dumps(hparams))
    (tmp_path / 'train').mkdir()  # train.py writes its summary here
    subprocess.run(
        [sys.executable, ROOT / 'train' / 'train.py', '--models', 'gluformer',
         '--feature_sets', 'cgm', '--data_path', 'train.parquet',
         '--hparams_json', 'hparams.json', '--epochs', '2'],
        cwd=tmp_path, check=True)

    summary = json.loads((tmp_path / 'train/training_summary.json').read_text())
    assert np.isfinite(summary[0]['best_val_loss'])
    # Same parameter names as the Hub model, so weights are interchangeable.
    ckpt = torch.load(tmp_path / 'checkpoints/gluformer_cgm.pth',
                      weights_only=True)
    assert 'model.enc_embedding.value_embedding.conv.weight' in (
        ckpt['model_state_dict'])

    with contextlib.chdir(tmp_path):
        runner = get_model('gluformer-cgm')
    ts = (pd.date_range('2020-12-31 20:00', periods=180, freq='5min')
          .values.astype(np.int64))
    cgm = 140 + 40 * np.sin(np.arange(180) / 20)
    batch = [np.stack([x] * 3).astype(float) for x in (ts, cgm)]
    pred = runner.predict(*batch, None, None)
    assert pred.shape == (3, 12) and np.isfinite(pred).all()
    assert np.allclose(pred, pred[0])  # identical inputs, eval mode
