"""Tune the Ridge and LightGBM baselines on the benchmark windows.

Same data and validation as the deep models (train/optuna_search.py): windows
follow data/windowing.py and the score is the MSE on the held-out validation file.
The results are written to a hyperparameter file in the layout of
train/hparams/tabular.json, which train/train_tabular.py reads with
--hparams.

Ridge: alpha is chosen on a log grid, on the full training windows.

LightGBM: Optuna (TPE) over the tree parameters, on a random fraction of the
training sequences (--subset). Each trial fits the 15, 30 and 60 min
horizons with early stopping on the validation windows and scores their mean
MSE. The number of trees is not stored: the final fit
(train_tabular.py) stops early on validation per horizon, as the deep models
do (EARLY_STOPPING_ROUNDS, MAX_ROUNDS).

    python train/tune_tabular.py ridge    <train> <validation> <out.json>
    python train/tune_tabular.py lightgbm <train> <validation> <out.json> <variant> \\
        [--n_trials 30] [--subset 0.1] [--seed 42]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.train_tabular import CHANNELS, feature_names, windows  # noqa: E402
from data.build_splits import load_train_val, sample_sequences  # noqa: E402

RIDGE_ALPHAS = np.logspace(-3, 4, 15)
TUNE_HORIZONS = [2, 5, 11]          # 15, 30 and 60 min ahead
EARLY_STOPPING_ROUNDS = 50
MAX_ROUNDS = 3000


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {'ridge': {}, 'lightgbm': {}}


def save(path: Path, params: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2) + '\n')


def tune_ridge(train, val, out: Path) -> None:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    params = load(out)
    for variant in CHANNELS:
        t0 = time.time()
        (x, y), (xv, yv) = windows(train, variant), windows(val, variant)
        scaler = StandardScaler().fit(x)
        x, xv = scaler.transform(x), scaler.transform(xv)
        scores = []
        for alpha in RIDGE_ALPHAS:
            pred = Ridge(alpha=alpha).fit(x, y).predict(xv)
            scores.append(float(((pred - yv) ** 2).mean()))
        best = int(np.argmin(scores))
        params['ridge'][variant] = float(RIDGE_ALPHAS[best])
        print(f'ridge-{variant}: alpha {RIDGE_ALPHAS[best]:.4g}, validation RMSE '
              f'{np.sqrt(scores[best]):.3f} (grid RMSE {np.sqrt(min(scores)):.3f}-'
              f'{np.sqrt(max(scores)):.3f}) [{time.time() - t0:.0f}s]', flush=True)
        save(out, params)


def tune_lightgbm(train, val, out: Path, variant: str, n_trials: int, seed: int) -> None:
    import lightgbm as lgb
    import optuna

    (x, y), (xv, yv) = windows(train, variant), windows(val, variant)
    names = feature_names(variant)
    print(f'lightgbm-{variant}: tuning on {len(x):,} train / {len(xv):,} validation '
          f'windows, horizons {TUNE_HORIZONS}', flush=True)
    threads = int(os.environ.get('OMP_NUM_THREADS', 0)) or os.cpu_count()
    # The datasets are built once and reused by every trial, so LightGBM must
    # not pre-filter features with the first trial's min_data_in_leaf.
    train_sets = {h: lgb.Dataset(x, label=y[:, h], feature_name=names, free_raw_data=False,
                                 params={'feature_pre_filter': False})
                  for h in TUNE_HORIZONS}
    val_sets = {h: lgb.Dataset(xv, label=yv[:, h], reference=train_sets[h])
                for h in TUNE_HORIZONS}

    def space(trial):
        return {
            'boosting': 'gbdt', 'objective': 'regression', 'verbosity': -1,
            'seed': seed, 'num_threads': threads,
            'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 511, log=True),
            'max_depth': trial.suggest_int('max_depth', 4, 16),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 20, 2000, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
            'bagging_freq': 1,
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-3, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-3, 10.0, log=True),
        }

    def objective(trial):
        p, mse, rounds = space(trial), [], []
        for h in TUNE_HORIZONS:
            booster = lgb.train(p, train_sets[h], num_boost_round=MAX_ROUNDS,
                                valid_sets=[val_sets[h]],
                                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS,
                                                              verbose=False)])
            mse.append(booster.best_score['valid_0']['l2'])
            rounds.append(booster.best_iteration)
        trial.set_user_attr('rounds', rounds)
        return float(np.mean(mse))

    def log(study, trial):
        print(f'  trial {trial.number}: validation RMSE {np.sqrt(trial.value):.3f}, '
              f'rounds {trial.user_attrs["rounds"]}, best {np.sqrt(study.best_value):.3f} '
              f'[{trial.duration.total_seconds():.0f}s]', flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, callbacks=[log])

    best = space(optuna.trial.FixedTrial(study.best_params))
    best.pop('num_threads')
    best.update(num_iterations=MAX_ROUNDS, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    params = load(out)
    params['lightgbm'][variant] = best
    params.setdefault('tuning', {})[f'lightgbm_{variant}'] = {
        'n_trials': n_trials, 'train_windows': len(x), 'validation_windows': len(xv),
        'horizons': TUNE_HORIZONS, 'best_validation_rmse': float(np.sqrt(study.best_value)),
        'best_rounds': study.best_trial.user_attrs['rounds']}
    save(out, params)
    print(f'lightgbm-{variant}: best validation RMSE {np.sqrt(study.best_value):.3f}, '
          f'params {study.best_params}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['ridge', 'lightgbm'])
    ap.add_argument('train')
    ap.add_argument('validation')
    ap.add_argument('out', type=Path)
    ap.add_argument('variant', nargs='?', choices=list(CHANNELS))
    ap.add_argument('--n_trials', type=int, default=30)
    ap.add_argument('--subset', type=float, default=0.1,
                    help='fraction of training sequences used to tune LightGBM')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    train, val = load_train_val(a.train, a.validation)
    if a.kind == 'ridge':
        tune_ridge(train, val, a.out)
    else:
        if a.variant is None:
            ap.error('lightgbm needs a variant: ' + ', '.join(CHANNELS))
        tune_lightgbm(sample_sequences(train, a.subset, a.seed), val, a.out, a.variant,
                      a.n_trials, a.seed)


if __name__ == '__main__':
    main()
