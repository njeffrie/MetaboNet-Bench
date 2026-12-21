"""Compact summaries of the benchmark predictions, read by every figure script.

The figures only need sums of errors over groups of predictions, so instead of
loading the full prediction table (one row per model x window, ~18 M rows) in
each script, this script reads it once, one model at a time, and writes small
tables of sufficient statistics. RMSE, MARD, standard errors and participant
bootstrap CIs of any grouping are then exact functions of these sums.

A participant is (dataset, user_id). Horizons are in minutes (5..60); horizon
0 means "all horizons", where the unit is a window: its error is the mean over
the horizons it has (window MSE for squared errors).

Statistics columns (sums over the predictions of a group):
  n        number of predictions (or windows, horizon 0)
  sum_se   squared errors              -> RMSE = sqrt(sum_se / n)
  sum_se2  squared errors, squared     -> SD of squared errors (SE of RMSE)
  sum_rse  sqrt of squared errors (|error|, or window RMSE at horizon 0)
  sum_err  signed errors (prediction - label)
  sum_ape  absolute percentage errors  -> MARD = sum_ape / n

Output tables (parquet, in --out_dir):
  participants.parquet    one row per participant: demographics, cgm_mean, cgm_std
  by_participant.parquet  model x participant x horizon (0, 5..60): all stats
  by_condition.parquet    model x participant x condition x horizon (5..60):
                          n, sum_se, sum_se2. Conditions:
                            has_meal: carbs > 0 in the past 30 min, (t0-30, t0];
                            no_meal: no carbs in the past 4 h, (t0-240, t0],
                              with at least 4 h of history before t0.
                              Both from the carb records of --test_data, and
                              only for participants who log carbs (any carbs >
                              0 in the test data; missing carbs count as none);
                            hyper_correction / hyper_no_correction: CGM at t0 >
                              250 mg/dL with / without insulin > 2 U at
                              t-5..t-25 min (rows with CGM and the five insulin
                              values);
                            carbs_t0, carbs_t-5, ..., carbs_t-25: carbs > 0 at
                              that time.
  by_glucose.parquet      model x horizon (5..60) x label_bin x cgm_std_bin:
                          n, sum_se, sum_se2, sum_err (signed error,
                          prediction - label). label_bin = floor(label) in mg/dL
                          (1 mg/dL bins), cgm_std_bin = participant CGM SD
                          floored to 1 mg/dL (any binning with integer edges
                          is exact).
  signed_errors.parquet   model x horizon (5..60) x error_bin: n, histogram of
                          signed errors in 1 mg/dL bins (floor), clipped to
                          [-400, 400].
  dts_zones.parquet       model x zone (A..E): n, Diabetes Technology Society
                          error-grid zone counts at 30 min (all predictions).
  dts_points.parquet      model, label, pred: a fixed random sample of 30-min
                          predictions per model (seed 0), for error-grid plots.

  python figures/summarize_results.py --input results_summary/combined_with_demographics.parquet \
      --out_dir results_summary/figure_summary
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

PARTICIPANT = ['dataset', 'user_id']
N_STEPS = 12
HORIZONS = [5 * (t + 1) for t in range(N_STEPS)]
DEMOGRAPHICS = ['age', 'gender', 'weight', 'height', 'age_of_diagnosis', 'ethnicity',
                'insulin_delivery_modality', 'cgm_device',
                'subject_split_across_traintest', 'cgm_mean', 'cgm_std']
CARB_LAGS = ['carbs_tminus_1', 'carbs_tminus_2', 'carbs_tminus_3', 'carbs_tminus_4',
             'carbs_tminus_5']
INSULIN_LAGS = ['insulin_tminus_1', 'insulin_tminus_2', 'insulin_tminus_3',
                'insulin_tminus_4', 'insulin_tminus_5']
MEAL_WINDOW = 30         # min, past window with carbs > 0 for has_meal
CONTROL_WINDOW = 240     # min, past window without carbs for no_meal
RECENT_CARBS = [('carbs', 'carbs_t0')] + [
    (c, f'carbs_t-{5 * (i + 1)}') for i, c in enumerate(CARB_LAGS)]
HYPER_THRESHOLD = 250.0  # mg/dL, CGM at t0 for the correction conditions
CORRECTION_UNITS = 2.0   # U, insulin dose counted as a correction
STD_BIN = 1.0            # mg/dL, width of the cgm_std bins
ERR_CLIP = 400           # mg/dL, signed-error histogram range
DTS_HORIZON = 30         # min, horizon of the DTS error grid
DTS_SAMPLE = 2000        # predictions per model kept for error-grid plots
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval_utils import dts_zones  # noqa: E402


def _stats(keys: pd.DataFrame, se, err=None, ape=None, rse=None, signed=None) -> pd.DataFrame:
    """Group sums of the error arrays by the key columns (NaN errors dropped).
    signed: signed errors only (sum_err), without the other sums of err."""
    ok = np.isfinite(se)
    d = keys.loc[ok].copy()
    se = se[ok]
    d['n'] = 1
    d['sum_se'] = se
    d['sum_se2'] = se ** 2
    if err is not None:
        d['sum_rse'] = np.sqrt(se) if rse is None else rse[ok]
        d['sum_err'] = err[ok]
        d['sum_ape'] = ape[ok]
    elif signed is not None:
        d['sum_err'] = signed[ok]
    return d.groupby(list(keys.columns), observed=True, dropna=False).sum().reset_index()


def meal_flags(test_data: Path) -> pd.DataFrame:
    """
    has_meal / no_meal flags at every time of the test data (see the module
    docstring), keyed by dataset, user_id (string) and timestamp_t0.
    """
    d = pd.read_parquet(test_data, columns=['source_file', 'id', 'date', 'carbs'])
    d = d.sort_values(['source_file', 'id', 'date'], kind='mergesort').reset_index(drop=True)
    pos = (d['carbs'] > 0).to_numpy()
    t = d['date'].to_numpy('datetime64[ns]')
    meal = np.zeros(len(d), bool)
    ctrl = np.zeros(len(d), bool)
    for _, idx in d.groupby(['source_file', 'id'], sort=False).indices.items():
        p = pos[idx]
        if not p.any():          # participant does not log carbs
            continue
        tt = t[idx]
        cum = np.concatenate([[0], np.cumsum(p)])
        hi = np.arange(1, len(idx) + 1)          # counts up to and including t0
        for win, out, want in ((MEAL_WINDOW, meal, 'any'), (CONTROL_WINDOW, ctrl, 'none')):
            lo = np.searchsorted(tt, tt - np.timedelta64(win, 'm'), side='right')
            n_pos = cum[hi] - cum[lo]
            if want == 'any':
                out[idx] = n_pos > 0
            else:
                out[idx] = (n_pos == 0) & (tt - tt[0] >= np.timedelta64(win, 'm'))
    flags = pd.DataFrame({'dataset': d['source_file'], 'user_id': d['id'].astype(str),
                          'timestamp_t0': d['date'], 'has_meal': meal, 'no_meal': ctrl})
    return flags[flags['has_meal'] | flags['no_meal']]


def summarize_model(df: pd.DataFrame, model: str) -> dict:
    label = df[[f'label_t{t}' for t in range(N_STEPS)]].to_numpy(float)
    pred = df[[f'pred_t{t}' for t in range(N_STEPS)]].to_numpy(float)
    err = pred - label
    se = err ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        ape = 100.0 * np.abs(err) / label
    part = df[PARTICIPANT].reset_index(drop=True)
    out = {k: [] for k in ('by_participant', 'by_condition', 'by_glucose', 'signed_errors',
                           'dts_zones', 'dts_points')}

    # per participant, each horizon
    for t, h in enumerate(HORIZONS):
        s = _stats(part, se[:, t], err[:, t], ape[:, t])
        out['by_participant'].append(s.assign(horizon=h))
    # per participant, all horizons: one unit per window (mean over its horizons)
    with warnings.catch_warnings():  # windows with no horizon at all -> NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        w_se = np.nanmean(se, axis=1)
        w_err = np.nanmean(err, axis=1)
        w_ape = np.nanmean(ape, axis=1)
    s = _stats(part, w_se, w_err, w_ape, rse=np.sqrt(w_se))
    out['by_participant'].append(s.assign(horizon=0))

    # conditions
    conds = {}
    if 'has_meal' in df.columns:
        conds['no_meal'] = df['no_meal'].eq(True).to_numpy()
        conds['has_meal'] = df['has_meal'].eq(True).to_numpy()
    ins = df[INSULIN_LAGS]
    cgm0 = df['cgm_at_t0'].to_numpy(float)
    valid = np.isfinite(cgm0) & ins.notna().all(axis=1).to_numpy()
    with np.errstate(invalid='ignore'):
        hyper = valid & (cgm0 > HYPER_THRESHOLD)
    corr = (ins > CORRECTION_UNITS).any(axis=1).to_numpy()
    conds['hyper_correction'] = hyper & corr
    conds['hyper_no_correction'] = hyper & ~corr
    for col, name in RECENT_CARBS:
        v = df[col].to_numpy(float)
        with np.errstate(invalid='ignore'):
            conds[name] = np.isfinite(v) & (v > 0)
    for name, mask in conds.items():
        if not mask.any():
            continue
        p = part.loc[mask].reset_index(drop=True)
        for t, h in enumerate(HORIZONS):
            s = _stats(p, se[mask, t])
            out['by_condition'].append(s.assign(condition=name, horizon=h))

    # glucose bins x participant CGM SD bins
    std_bin = (np.floor(df['cgm_std'].to_numpy(float) / STD_BIN) * STD_BIN)
    for t, h in enumerate(HORIZONS):
        lab = label[:, t]
        ok = np.isfinite(lab)
        keys = pd.DataFrame({'label_bin': np.floor(lab[ok]).astype(int),
                             'cgm_std_bin': std_bin[ok]})
        s = _stats(keys, se[ok, t], signed=err[ok, t])
        out['by_glucose'].append(s.assign(horizon=h))

    # signed-error histograms
    for t, h in enumerate(HORIZONS):
        e = err[:, t]
        e = e[np.isfinite(e)]
        b = np.clip(np.floor(e), -ERR_CLIP, ERR_CLIP).astype(int)
        vals, counts = np.unique(b, return_counts=True)
        out['signed_errors'].append(pd.DataFrame({'horizon': h, 'error_bin': vals, 'n': counts}))

    # DTS error grid at 30 min: zone counts over all predictions, plus a sample
    t = DTS_HORIZON // 5 - 1
    ok = np.isfinite(label[:, t]) & np.isfinite(pred[:, t])
    lab, prd = label[ok, t], pred[ok, t]
    zones, counts = np.unique(dts_zones(lab, prd), return_counts=True)
    out['dts_zones'].append(pd.DataFrame({'zone': zones, 'n': counts}))
    idx = np.random.default_rng(0).choice(len(lab), min(DTS_SAMPLE, len(lab)), replace=False)
    out['dts_points'].append(pd.DataFrame({'label': lab[idx], 'pred': prd[idx]}))

    return {k: pd.concat(v, ignore_index=True).assign(model=model) for k, v in out.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--input', type=Path, required=True,
                    help='combined results parquet (one row per model x window)')
    ap.add_argument('--out_dir', type=Path, required=True)
    ap.add_argument('--models', default=None, help='comma-separated subset (default: all)')
    ap.add_argument('--test_data', type=Path, default=Path('data/metabonet_public_test.parquet'),
                    help='test data with carb records (source_file, id, date, carbs), '
                         'for the meal conditions; skipped if missing')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = set(pq.read_schema(args.input).names)
    dataset = ds.dataset(args.input)
    models = sorted(pq.read_table(args.input, columns=['model'])['model'].unique().to_pylist())
    if args.models:
        models = [m for m in models if m in args.models.split(',')]
    cols = (['model'] + PARTICIPANT + [f'{k}_t{t}' for k in ('label', 'pred') for t in range(N_STEPS)]
            + ['timestamp_t0', 'cgm_at_t0', 'cgm_std', 'carbs'] + CARB_LAGS + INSULIN_LAGS)
    missing = [c for c in cols if c not in names]
    if missing:
        raise SystemExit(f'missing columns in {args.input}: {missing}')
    demo = [c for c in DEMOGRAPHICS if c in names]

    flags = None
    if args.test_data.exists():
        t0 = time.time()
        flags = meal_flags(args.test_data)
        print(f'meal flags from {args.test_data}: {flags["has_meal"].sum():,} meal, '
              f'{flags["no_meal"].sum():,} control times [{time.time() - t0:.0f}s]', flush=True)
    else:
        print(f'no {args.test_data}: meal conditions skipped')

    tables = {}
    participants = None
    for i, model in enumerate(models, 1):
        t0 = time.time()
        read = cols + ([c for c in demo if c not in cols] if participants is None else [])
        df = dataset.to_table(columns=read, filter=ds.field('model') == model).to_pandas()
        if flags is not None:
            df = df.assign(_uid=df['user_id'].astype(str)).merge(
                flags, left_on=['dataset', '_uid', 'timestamp_t0'],
                right_on=['dataset', 'user_id', 'timestamp_t0'], how='left',
                suffixes=('', '_flags')).drop(columns=['_uid', 'user_id_flags'])
        if participants is None:
            participants = df[PARTICIPANT + demo].groupby(PARTICIPANT, dropna=False).first().reset_index()
        for k, v in summarize_model(df, model).items():
            tables.setdefault(k, []).append(v)
        print(f'[{i}/{len(models)}] {model}: {len(df):,} windows [{time.time() - t0:.0f}s]', flush=True)
        del df

    order = {'by_participant': ['model', 'dataset', 'user_id', 'horizon'],
             'by_condition': ['model', 'dataset', 'user_id', 'condition', 'horizon'],
             'by_glucose': ['model', 'horizon', 'label_bin', 'cgm_std_bin'],
             'signed_errors': ['model', 'horizon', 'error_bin'],
             'dts_zones': ['model', 'zone'],
             'dts_points': ['model']}
    for k, frames in tables.items():
        t = pd.concat(frames, ignore_index=True)
        stats = [c for c in t.columns if c not in order[k]]
        t = t[order[k] + stats].sort_values(order[k]).reset_index(drop=True)
        t.to_parquet(args.out_dir / f'{k}.parquet', index=False)
        print(f'written {k}.parquet: {len(t):,} rows')
    participants.to_parquet(args.out_dir / 'participants.parquet', index=False)
    print(f'written participants.parquet: {len(participants):,} rows')


if __name__ == '__main__':
    main()
