"""Continuous forecasts for the event evaluation: one every 5 minutes.

The benchmark predicts once an hour. An alarm needs a forecast at every CGM
reading, so here a model predicts at every 5-min step t of every sequence of
a preprocessed file (the last input step) where
- CGM is observed at t, as a device predicts when a reading arrives;
- the window starting SEQ_LEN - 1 steps before t passes the benchmark's
  window selection (data/windowing.py: the full 15 h input and 60 min of
  targets inside the sequence, the insulin and the meal rules).
At the hourly starts these are the benchmark's windows, so the events are
evaluated on the benchmark's data.

Outputs, in --out_dir:
  <cohort>_cgm.parquet            observed CGM, the truth: DatasetName, PtID, SequenceID, DataDtTm, CGM
                                  (participants with at least one prediction time)
  <cohort>_<model>_pred.parquet   DatasetName, PtID, SequenceID, DataDtTm (= t), pred_5 ... pred_60

    python events/predict.py --cohort test --model zoh,le,ridge-cgm
    python events/predict.py --cohort validation --model zoh,le,ridge-cgm
"""
import sys
import time
from pathlib import Path

import click
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.windowing import (PRED_LEN, SEQ_LEN, WINDOW_LEN, load_preprocessed,  # noqa: E402
                            rule_masks, rules_of)
from models.models import get_model  # noqa: E402

COHORTS = {'test': 'data/metabonet_test.parquet',
           'validation': 'data/metabonet_validation.parquet'}
KEYS = ['DatasetName', 'PtID', 'SequenceID', 'DataDtTm']


def prediction_times(df: pd.DataFrame, rules: dict) -> np.ndarray:
    """Row indices of the prediction times of df (sorted by sequence and time)."""
    out = []
    bounds = np.flatnonzero(np.diff(df['SequenceID'].to_numpy(), prepend=np.nan, append=np.nan))
    observed = df['CGMObserved'].to_numpy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        starts = np.arange(0, b - a - WINDOW_LEN + 1)
        if not len(starts):
            continue
        m = rule_masks(df.iloc[a:b], starts, rules)
        t = starts + SEQ_LEN - 1
        out.append(a + t[m['insulin'] & m['meal'] & observed[a + t]])
    return np.concatenate(out) if out else np.zeros(0, np.int64)


@click.command()
@click.option('--cohort', type=click.Choice(sorted(COHORTS)), required=True)
@click.option('--data_path', default=None,
              help='Preprocessed file of the cohort [default: data/metabonet_<cohort>.parquet].')
@click.option('--model', 'models', required=True,
              help='Comma-separated model names, as in benchmark.py (zoh, le, ridge-cgm, lstm-cgm, '
                   'gluformer, ...).')
@click.option('--out_dir', default='events/data', show_default=True)
@click.option('--device', default='cpu', show_default=True)
@click.option('--batch_size', default=4096, show_default=True)
def main(cohort, data_path, models, out_dir, device, batch_size):
    out = ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    df = load_preprocessed(data_path or ROOT / COHORTS[cohort])
    rules = rules_of(df)
    df = df.sort_values(['SequenceID', 'DataDtTm'], kind='stable').reset_index(drop=True)
    ends = prediction_times(df, rules)
    keys = df.loc[ends, KEYS].reset_index(drop=True)
    kept = keys[['DatasetName', 'PtID']].drop_duplicates()
    truth = df.loc[df['CGMObserved'], KEYS + ['CGM']].merge(kept, on=['DatasetName', 'PtID'])
    truth.to_parquet(out / f'{cohort}_cgm.parquet', index=False)
    print(f'{cohort}: {len(kept)} participants, {len(ends):,} prediction times', flush=True)

    ts = df['DataDtTm'].values.astype('datetime64[ns]').astype(np.int64).astype(np.float64)
    cgm, ins, carbs = (df[c].to_numpy(np.float64) for c in ('CGM', 'Insulin', 'Carbs'))
    lags = np.arange(-SEQ_LEN + 1, 1)
    for name in [m.strip() for m in models.split(',') if m.strip()]:
        runner = get_model(name, device=device)
        pred = np.empty((len(ends), PRED_LEN), dtype=np.float32)
        t0 = time.perf_counter()
        for i in range(0, len(ends), batch_size):
            idx = ends[i:i + batch_size, None] + lags
            p = runner.predict(ts[idx], cgm[idx], ins[idx], carbs[idx])
            pred[i:i + batch_size] = np.asarray(p, dtype=np.float32).reshape(len(idx), PRED_LEN)
        res = keys.copy()
        for k in range(PRED_LEN):
            res[f'pred_{5 * (k + 1)}'] = pred[:, k]
        res.to_parquet(out / f'{cohort}_{name}_pred.parquet', index=False)
        print(f'{name}: {time.perf_counter() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
