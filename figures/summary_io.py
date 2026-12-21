"""Read the compact figure summaries (figures/summarize_results.py) and turn
their sums of errors into metrics.

Every figure script reads a summary directory instead of the full prediction
table, so figures render in seconds with little memory. All metrics below are
exact functions of the stored sums.
"""
from pathlib import Path

import numpy as np
import pandas as pd

STATS = ['n', 'sum_se', 'sum_se2', 'sum_rse', 'sum_err', 'sum_ape']
PARTICIPANT = ['dataset', 'user_id']
TABLES = ('participants', 'by_participant', 'by_condition', 'by_glucose', 'signed_errors')


def add_summary_arg(parser, required: bool = True):
    """--summary DIR (alias --input): output directory of summarize_results.py."""
    parser.add_argument(
        '--summary', '--input', dest='summary', type=Path, required=required,
        help='figure summary directory written by figures/summarize_results.py')


def load(summary_dir: Path, table: str, models=None) -> pd.DataFrame:
    """Load one summary table, optionally restricted to a list of models."""
    summary_dir = Path(summary_dir)
    path = summary_dir / f'{table}.parquet'
    if not path.exists():
        if summary_dir.suffix == '.parquet':
            raise SystemExit(f'{summary_dir} is a prediction table, not a summary directory: '
                             f'run figures/summarize_results.py --input {summary_dir} --out_dir DIR first')
        raise SystemExit(f'missing {path}: run figures/summarize_results.py first')
    df = pd.read_parquet(path)
    if models is not None and 'model' in df.columns:
        df = df[df['model'].isin(list(models))]
    return df


def model_names(summary_dir: Path) -> list:
    return sorted(load(summary_dir, 'by_participant', None)['model'].unique().tolist())


def with_participants(df: pd.DataFrame, summary_dir: Path) -> pd.DataFrame:
    """Attach the participant columns (demographics, cgm_mean, cgm_std)."""
    return df.merge(load(summary_dir, 'participants'), on=PARTICIPANT, how='left')


def aggregate(df: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Sum the statistics columns over everything but `keys`."""
    stats = [c for c in STATS if c in df.columns]
    return df.groupby(keys, observed=True, dropna=True)[stats].sum().reset_index()


def add_metrics(df: pd.DataFrame, ddof: int = 0) -> pd.DataFrame:
    """Add rmse, mse, mard, mean error and standard errors from the sums.

    rmse_sem: delta-method SE of the RMSE, SD(squared errors) / (2 RMSE sqrt(n)).
    rse_sem: SE of the mean of sqrt(squared error) (|error|, or window RMSE at
    horizon 0), SD / sqrt(n).
    """
    df = df.copy()
    n = df['n'].astype(float)
    df['mse'] = df['sum_se'] / n
    df['rmse'] = np.sqrt(df['mse'])
    corr = n / (n - ddof) if ddof else 1.0
    if 'sum_se2' in df.columns:
        var_se = np.clip(df['sum_se2'] / n - df['mse'] ** 2, 0, None) * corr
        df['mse_sem'] = np.sqrt(var_se / n)
        df['rmse_sem'] = np.where(df['rmse'] > 0, np.sqrt(var_se) / (2 * df['rmse'] * np.sqrt(n)), 0.0)
    if 'sum_rse' in df.columns:
        mean_r = df['sum_rse'] / n
        var_r = np.clip(df['mse'] - mean_r ** 2, 0, None) * corr
        df['rse_sem'] = np.sqrt(var_r / n)
    if 'sum_ape' in df.columns:
        df['mard'] = df['sum_ape'] / n
    if 'sum_err' in df.columns:
        df['mean_error'] = df['sum_err'] / n
    return df


def binned(values: pd.Series, edges, labels=None, right: bool = False):
    """Bin `values` with np.digitize semantics clipped to the edge range
    (the convention of the original figure code): values below the first edge
    go to the first bin, values at or above the last edge to the last bin."""
    edges = np.asarray(edges, dtype=float)
    idx = np.clip(np.digitize(values.to_numpy(float), edges) - 1, 0, len(edges) - 2)
    idx = np.where(np.isfinite(values.to_numpy(float)), idx, -1)
    if labels is None:
        return idx
    labels = np.asarray(labels, dtype=object)
    out = np.where(idx >= 0, labels[np.clip(idx, 0, None)], None)
    return out


def weighted_percentile(values, weights, q: float) -> float:
    """Percentile (0-100) of a histogram, linear interpolation between order
    statistics as numpy.percentile does on the raw values."""
    order = np.argsort(values)
    v = np.asarray(values, float)[order]
    w = np.asarray(weights, float)[order]
    n = w.sum()
    pos = q / 100 * (n - 1)  # 0-based rank
    cum = np.cumsum(w)
    lo = int(np.searchsorted(cum, np.floor(pos) + 1))
    hi = int(np.searchsorted(cum, np.ceil(pos) + 1))
    frac = pos - np.floor(pos)
    return float(v[lo] + frac * (v[min(hi, len(v) - 1)] - v[lo]))


def condition_rmse(summary_dir: Path, models, condition: str, steps) -> pd.DataFrame:
    """RMSE per model (rows) and horizon step (columns, 0 = 5 min) for one
    condition of by_condition.parquet (no_meal, has_meal, hyper_correction,
    hyper_no_correction, carbs_t0, carbs_t-5, ...)."""
    d = load(summary_dir, 'by_condition', models)
    d = d[d['condition'] == condition]
    m = add_metrics(aggregate(d, ['model', 'horizon']))
    m['step'] = m['horizon'] // 5 - 1
    out = m.pivot(index='model', columns='step', values='rmse')
    return out.reindex(columns=list(steps))


def condition_counts(summary_dir: Path, models, condition: str, step: int) -> pd.Series:
    """Number of predictions per model for one condition at one horizon step."""
    d = load(summary_dir, 'by_condition', models)
    d = d[(d['condition'] == condition) & (d['horizon'] == 5 * (step + 1))]
    return d.groupby('model')['n'].sum()
