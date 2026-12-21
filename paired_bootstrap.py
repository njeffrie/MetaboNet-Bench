"""Paired participant-level bootstrap of RMSE / MARD / DTS A / DTS C-E differences between models.

For every pair of models (A, B), every horizon (and all horizons pooled) and
every subset (all participants; with --by_split also known and new ones),
resample participants with replacement, recompute both models' pooled RMSE, MARD, DTS zone A share and
DTS zones C-E share (% of predictions in zone A, or in zones C to E, of the DTS
error grid) on the same resample, and take the percentile CI of RMSE_A - RMSE_B
(and of the MARD, DTS A and DTS C-E differences).

Pairing removes the between-participant difficulty that both models share, so
the CI of a difference is much narrower than the two separate CIs suggest.
The same resamples are used for every pair, horizon and subset (seeded).

Two p-values per difference (two-sided):
- <metric>_p: percentile bootstrap, 2 * min(P(diff <= 0), P(diff >= 0)),
  floored at 1 / n_bootstrap (cannot resolve smaller values);
- <metric>_p_normal: normal approximation, z = diff / bootstrap SD.
Holm adjustment (<metric>_p_holm) uses p_normal, over all pairs within each
(subset, horizon) group: with many pairs the floored bootstrap p could never
pass a Holm-corrected 0.05.

Only rows where the label and every model's prediction are present are used,
so all models are compared on exactly the same targets.

    python paired_bootstrap.py --input_path results/combined_results.parquet \
        --output_path results/paired_differences.csv [--by_split]
"""
from itertools import combinations
from pathlib import Path

import click
import numpy as np
import pandas as pd
from scipy.stats import norm

from eval_utils import (cluster_ids, dts_zones, load_results, participant_weights,
                        prediction_columns)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda iterable, **_: iterable


def _subsets(df, by_split):
    yield "overall", np.ones(len(df), dtype=bool)
    if by_split:
        if "subject_split_across_traintest" not in df.columns:
            raise click.ClickException("--by_split requires a subject_split_across_traintest column")
        known = df["subject_split_across_traintest"].fillna(False).astype(bool).to_numpy()
        yield "known_patients", known
        yield "new_patients", ~known


def _holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


# metric name -> pooled value from the mean of its per-row values
METRICS = {"rmse": np.sqrt, "mard": lambda m: m, "dts_a": lambda m: m, "dts_cde": lambda m: m}


def paired_differences(values, clusters, models, n_bootstrap, ci, rng_seed):
    """values: metric -> (rows, models) per-row values whose mean gives the metric
    through METRICS (squared error, absolute % error, 100 * in DTS zone A, 100 * in DTS
    zones C-E)."""
    codes = pd.factorize(clusters)[0]
    n_groups = int(codes.max()) + 1
    count = np.bincount(codes, minlength=n_groups).astype(np.float64)
    w = participant_weights(n_groups, n_bootstrap, rng_seed)
    n_boot = w @ count                                   # (B,)
    stats = []
    for name, v in values.items():
        sums = np.stack([np.bincount(codes, weights=v[:, k], minlength=n_groups)
                         for k in range(len(models))], axis=1)
        f = METRICS[name]
        stats.append((name, f(sums.sum(0) / count.sum()),       # (M,)
                      f((w @ sums) / n_boot[:, None])))         # (B, M)
    alpha = (100 - ci) / 2
    rows = []
    for a, b in combinations(range(len(models)), 2):
        row = {"model_a": models[a], "model_b": models[b],
               "n_participants": n_groups, "n_predictions": int(count.sum())}
        for name, point, boot in stats:
            d = boot[:, a] - boot[:, b]
            lo, hi = np.percentile(d, [alpha, 100 - alpha])
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            sd = d.std(ddof=1)
            z = (point[a] - point[b]) / sd if sd > 0 else np.inf
            row.update({
                f"{name}_diff_se": sd,
                f"{name}_p_normal": float(2 * norm.sf(abs(z))),
                f"{name}_a": point[a], f"{name}_b": point[b],
                f"{name}_diff": point[a] - point[b],
                f"{name}_diff_ci_lower": lo, f"{name}_diff_ci_upper": hi,
                f"{name}_p": max(min(p, 1.0), 1.0 / n_bootstrap),
            })
        rows.append(row)
    return rows


@click.command()
@click.option("--input_path", type=click.Path(exists=True, path_type=Path), required=True,
              help="Combined wide results parquet (one prediction column per model).")
@click.option("--output_path", type=click.Path(path_type=Path), required=True)
@click.option("--models", type=str, default=None,
              help="Comma-separated models to compare. Default: every prediction column.")
@click.option("--n_bootstrap", type=int, default=10000, show_default=True)
@click.option("--ci", type=float, default=95.0, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--by_split", is_flag=True,
              help="Also compare within known / new participants.")
def main(input_path, output_path, models, n_bootstrap, ci, seed, by_split):
    """Paired participant bootstrap of metric differences between models."""
    df = load_results(input_path)
    models = models.split(",") if models else sorted(prediction_columns(df))
    preds = df[models].to_numpy(dtype=np.float64)
    label = df["label"].to_numpy(dtype=np.float64)
    keep = np.isfinite(label) & np.isfinite(preds).all(axis=1)
    print(f"{keep.sum():,} of {len(df):,} rows have a label and every prediction "
          f"({(~keep).sum():,} dropped)")
    df, preds, label = df[keep], preds[keep], label[keep]
    err = preds - label[:, None]
    sq = err ** 2
    ape = np.abs(err) / np.abs(label)[:, None] * 100
    zones = [dts_zones(label, preds[:, k]) for k in range(len(models))]
    in_a = np.stack([(z == "A") * 100.0 for z in zones], axis=1)
    in_cde = np.stack([np.isin(z, ["C", "D", "E"]) * 100.0 for z in zones], axis=1)
    del zones
    values = {"rmse": sq, "mard": ape, "dts_a": in_a, "dts_cde": in_cde}
    clusters = cluster_ids(df)
    horizon = df["horizon"].to_numpy()

    rows = []
    groups = [(int(h), int(h) * 5) for h in sorted(np.unique(horizon))] + [("overall", "overall")]
    for split_type, mask in tqdm(list(_subsets(df, by_split)), desc="subsets"):
        for h_step, h_min in groups:
            m = mask if h_step == "overall" else mask & (horizon == h_step)
            for r in paired_differences({k: v[m] for k, v in values.items()},
                                        clusters[m], models, n_bootstrap, ci, seed):
                rows.append({"split_type": split_type, "horizon_step": h_step,
                             "horizon_minutes": h_min, **r})
    out = pd.DataFrame(rows)
    for name in METRICS:
        out[f"{name}_p_holm"] = out.groupby(["split_type", "horizon_minutes"])[
            f"{name}_p_normal"].transform(_holm)
    out["n_bootstrap"] = n_bootstrap
    out["ci"] = ci
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Saved {len(out)} pair rows to {output_path}")


if __name__ == "__main__":
    main()
