"""Retrain the Ridge and LightGBM tabular baselines on MetaboNet.

Each example is one benchmark window: features come from the last 24 of its
180 input steps (CGM, and insulin and/or carbs by variant, plus hour of day),
targets are the next 12 CGM values. Windows follow data/windowing.py, and
validation is the held-out participant file train/train.py also uses, so
every model in the benchmark is fitted and validated on the same windows.

Hyperparameters are read from train/hparams/tabular.json, or from the file
given with --hparams (train/tune_tabular.py writes one). A LightGBM entry
with early_stopping_rounds stops each horizon early on the validation
windows, num_iterations being the cap. Outputs follow the layout
scripts/build_other_models_hub.py turns into Hub files.

    python train/train_tabular.py ridge <train.parquet> <validation.parquet> <out_dir> [--hparams F]
    python train/train_tabular.py lightgbm <train.parquet> <validation.parquet> <out_dir> <variant> [--hparams F]
"""
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.build_splits import load_train_val  # noqa: E402
from data.windowing import PRED_LEN, SEQ_LEN, rules_of, window_starts  # noqa: E402

HISTORY = 24
CHANNELS = {'cgm': ['CGM'], 'insulin': ['CGM', 'Insulin'],
            'carbs': ['CGM', 'Carbs'], 'all': ['CGM', 'Insulin', 'Carbs']}
LGB_DIRS = {'cgm': 'lightgbm_cgm', 'insulin': 'lightgbm_insulin',
            'carbs': 'lgbm_carbs', 'all': 'lgbm_all'}
TARGETS = [f'CGM_t+{i}' for i in range(1, PRED_LEN + 1)]


def feature_names(variant):
    return [f'{c}_t{i}' for c in CHANNELS[variant] for i in range(HISTORY)] + [
        'hour_sin', 'hour_cos']


def windows(df, variant):
    """(features, targets) for every benchmark window in `df`."""
    xs, ys = [], []
    lags = np.arange(SEQ_LEN - HISTORY, SEQ_LEN)
    rules = rules_of(df)
    for _, seq in df.groupby('SequenceID'):
        starts = window_starts(seq, rules)
        if not len(starts):
            continue
        cols = [seq[c].values.astype(np.float32)[starts[:, None] + lags]
                for c in CHANNELS[variant]]
        last = seq['DataDtTm'].values.astype('datetime64[ns]').astype(
            np.int64)[starts + SEQ_LEN - 1]
        hour = 2 * np.pi * ((last // 3_600_000_000_000) % 24) / 24
        xs.append(np.column_stack(cols + [np.sin(hour), np.cos(hour)]))
        ys.append(seq['CGM'].values.astype(np.float32)[
            starts[:, None] + SEQ_LEN + np.arange(PRED_LEN)])
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ys))


def report(name, pred, y):
    rmse = np.sqrt(((pred - y) ** 2).mean(axis=0))
    overall = float(np.sqrt(((pred - y) ** 2).mean()))
    print(f'{name}: validation RMSE overall {overall:.2f}, 15/30/60 min '
          f'{rmse[2]:.2f}/{rmse[5]:.2f}/{rmse[11]:.2f}', flush=True)
    return {'horizons_rmse': rmse.tolist(), 'overall_rmse': overall}


def config(variant, **extra):
    names = feature_names(variant)
    return {'history_length': HISTORY, 'horizon_length': PRED_LEN,
            'feature_names': names, 'target_names': TARGETS,
            'n_features': len(names), 'n_targets': PRED_LEN, **extra}


def train_ridge(train, val, out, params):
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    (out / 'models').mkdir(parents=True, exist_ok=True)
    for variant, alpha in params.items():
        (x, y), (xv, yv) = windows(train, variant), windows(val, variant)
        model = Pipeline([('scaler', StandardScaler()), (
            'regressor', MultiOutputRegressor(Ridge(alpha=alpha)))]).fit(x, y)
        metrics = report(f'ridge-{variant} (alpha {alpha:.4f}, {len(x):,} '
                         'rows)', model.predict(xv), yv)
        with open(out / 'models' / f'ridge_{variant}.pkl', 'wb') as f:
            pickle.dump({
                'model': model, 'timestamp': datetime.now().isoformat(),
                'config': config(variant, alpha=alpha, metrics=metrics)}, f)


def train_lightgbm(train, val, out, variant, params):
    import lightgbm as lgb
    params = dict(params)
    rounds = params.pop('num_iterations')
    stop = params.pop('early_stopping_rounds', None)
    (x, y), (xv, yv) = windows(train, variant), windows(val, variant)
    print(f'lightgbm-{variant}: {len(x):,} rows, {x.shape[1]} features, '
          f'{rounds} rounds, {params}', flush=True)
    dst = out / 'weights' / LGB_DIRS[variant]
    dst.mkdir(parents=True, exist_ok=True)
    pred = np.empty_like(yv)
    for h in range(PRED_LEN):
        t0 = time.time()
        data = lgb.Dataset(x, label=y[:, h], feature_name=feature_names(variant))
        if stop:
            booster = lgb.train(
                params, data, num_boost_round=rounds,
                valid_sets=[lgb.Dataset(xv, label=yv[:, h], reference=data)],
                callbacks=[lgb.early_stopping(stop, verbose=False)])
        else:
            booster = lgb.train(params, data, num_boost_round=rounds)
        booster.save_model(str(dst / f'horizon_{h:02d}.txt'))
        pred[:, h] = booster.predict(xv)
        rmse = float(np.sqrt(((pred[:, h] - yv[:, h]) ** 2).mean()))
        print(f'  horizon {h:02d}: validation RMSE {rmse:.2f}, '
              f'{booster.best_iteration or booster.num_trees()} trees '
              f'[{time.time() - t0:.0f}s]', flush=True)
    metrics = report(f'lightgbm-{variant}', pred, yv)
    (dst / 'metrics.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    args = sys.argv[1:]
    hparams = Path(__file__).parent / 'hparams' / 'tabular.json'
    if '--hparams' in args:
        i = args.index('--hparams')
        hparams = Path(args[i + 1])
        del args[i:i + 2]
    kind = args[0] if args else ''
    if len(args) != {'ridge': 4, 'lightgbm': 5}.get(kind):
        sys.exit(__doc__)
    data, val_data, out = args[1], args[2], Path(args[3])
    params = json.loads(hparams.read_text())
    print(f'hyperparameters from {hparams}', flush=True)
    train, val = load_train_val(data, val_data)
    print(f'train {train.SequenceID.nunique()} sequences, '
          f'validation {val.SequenceID.nunique()}', flush=True)
    if kind == 'ridge':
        train_ridge(train, val, out, params['ridge'])
    else:
        variant = args[4]
        train_lightgbm(train, val, out, variant, params['lightgbm'][variant])
