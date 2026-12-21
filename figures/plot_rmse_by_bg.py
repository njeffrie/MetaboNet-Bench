#!/usr/bin/env python3
"""
Plot RMSE vs reference CGM label value with binned means and confidence bounds.
Shows how prediction error varies with actual glucose level.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_styles import (
    add_legends_below,
    get_marker_edge_kwargs,
    get_model_linestyle,
    get_model_marker,
    line_style_for,
    add_figsize_arg,
    add_model_filter_args,
    add_model_legend_below,
    apply_model_filter,
    get_model_color_for,
    get_model_label,
    paper_rank,
    sort_models_for_render,
)
from summary_io import add_summary_arg, aggregate, load, model_names, weighted_percentile


def compute_error_by_label(summary_dir: Path, models: list, timestep: int) -> pd.DataFrame:
    """
    Squared-error sums per model and 1 mg/dL label bin at one timestep, from
    the figure summary.

    Returns:
        DataFrame with model, label (lower edge of the 1 mg/dL bin), n, sum_se,
        sum_se2 columns
    """
    g = load(summary_dir, 'by_glucose', models)
    g = g[g['horizon'] == 5 * (timestep + 1)]
    g = aggregate(g, ['model', 'label_bin']).rename(columns={'label_bin': 'label'})
    return g


def _label_xrange(error_df: pd.DataFrame, bg_min: float = 39.0, bg_max: float | None = None) -> tuple:
    """Shared x-range used by every BG-axis chart in this script.

    Lower bound defaults to 39 mg/dL (CGM physical floor). Upper bound defaults to the
    99th percentile of label values when not given (1 mg/dL resolution), to avoid a
    long sparse tail.
    """
    if bg_max is None:
        one = error_df[error_df['model'] == error_df['model'].iloc[0]]
        bg_max = weighted_percentile(one['label'].to_numpy(float), one['n'].to_numpy(float), 99)
    return float(bg_min), float(bg_max)


def _nice_xticks(xmin: float, xmax: float, max_ticks: int = 10) -> np.ndarray:
    """Round-number ticks in [xmin, xmax], at most max_ticks of them."""
    span = xmax - xmin
    if span <= 0 or not np.isfinite(span):
        return np.array([xmin])
    for step in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        start = int(np.ceil(xmin / step)) * step
        ticks = np.arange(start, xmax + step / 2, step)
        if 0 < len(ticks) <= max_ticks:
            return ticks
    return np.linspace(xmin, xmax, max_ticks)


def compute_binned_rmse(model_data: pd.DataFrame, n_bins=30, min_count=10, bg_min=39.0, bg_max=None):
    """
    Binned RMSE with standard error, from 1 mg/dL squared-error sums.

    Args:
        model_data: rows of compute_error_by_label for one model
        n_bins: Number of bins
        min_count: Minimum samples per bin to include
        bg_min: Lower bin edge (mg/dL). Defaults to 39 (CGM physical floor).
        bg_max: Upper bin edge (mg/dL). Defaults to the 99th percentile of the labels.

    Each 1 mg/dL label bin goes to the plotting bin of its midpoint.

    Returns:
        bin_centers, rmse_values, rmse_sems, counts
    """
    if bg_max is None:
        bg_max = weighted_percentile(model_data['label'].to_numpy(float),
                                     model_data['n'].to_numpy(float), 99)

    bins = np.linspace(float(bg_min), float(bg_max), n_bins + 1)
    bin_indices = np.clip(np.digitize(model_data['label'].to_numpy(float) + 0.5, bins) - 1, 0, n_bins - 1)
    agg = model_data.assign(bin=bin_indices).groupby('bin')[['n', 'sum_se', 'sum_se2']].sum()
    agg = agg.reindex(range(n_bins), fill_value=0)

    bin_centers = (bins[:-1] + bins[1:]) / 2
    counts = agg['n'].to_numpy(float)
    rmse_values = np.full(n_bins, np.nan)
    rmse_sems = np.full(n_bins, np.nan)
    ok = counts >= min_count
    mse = agg['sum_se'].to_numpy(float)[ok] / counts[ok]
    rmse_values[ok] = np.sqrt(mse)
    # SEM for RMSE (delta method): SE(RMSE) ~ std(squared_errors) / (2 * RMSE * sqrt(n))
    std_se = np.sqrt(np.clip(agg['sum_se2'].to_numpy(float)[ok] / counts[ok] - mse ** 2, 0, None))
    rmse_sems[ok] = std_se / (2 * rmse_values[ok] * np.sqrt(counts[ok]))

    valid = ~np.isnan(rmse_values)
    return bin_centers[valid], rmse_values[valid], rmse_sems[valid], counts[valid]


def plot_rmse_vs_label(
    error_df: pd.DataFrame,
    horizon_minutes: int,
    output_path: Path,
    figsize: tuple = (7.0, 5.0),
    dpi: int | None = None,
    n_bins: int = 30,
    bg_min: float = 39.0,
    bg_max: float | None = None,
) -> None:
    """
    Create plot of RMSE vs label value with binned RMSE and CI.

    Args:
        error_df: DataFrame with model, label, squared_error columns
        horizon_minutes: Prediction horizon in minutes (for title)
        output_path: Path to save the plot
        figsize: Figure size in inches
        dpi: Resolution for saved figure (default: paper style, 600 dpi)
        n_bins: Number of bins for computing stats
    """
    models = sorted(error_df['model'].unique())
    n_models = len(models)
    cols = 3
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=True, sharey=True)
    axes = axes.flatten()

    xmin, xmax = _label_xrange(error_df, bg_min=bg_min, bg_max=bg_max)

    for idx, model in enumerate(models):
        ax = axes[idx]
        model_data = error_df[error_df['model'] == model]

        if model_data['n'].sum() < 50:
            ax.text(0.5, 0.5, 'Insufficient data', transform=ax.transAxes,
                    ha='center', va='center')
            ax.set_title(model)
            continue

        # Binned RMSE
        bin_centers, rmse_values, rmse_sems, counts = compute_binned_rmse(
            model_data, n_bins=n_bins, bg_min=bg_min, bg_max=bg_max,
        )

        ci_mult = 1.96  # 95% CI

        ax.plot(bin_centers, rmse_values, 'r-', linewidth=1.2, label='RMSE')
        ax.fill_between(
            bin_centers,
            rmse_values - ci_mult * rmse_sems,
            rmse_values + ci_mult * rmse_sems,
            color='red', alpha=0.2, label='95% CI'
        )

        # Stats annotation
        overall_rmse = np.sqrt(model_data['sum_se'].sum() / model_data['n'].sum())
        ax.text(
            0.05, 0.95,
            f'RMSE = {overall_rmse:.1f}\nn = {int(model_data["n"].sum()):,}',
            transform=ax.transAxes,
            va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        )

        ax.set_title(model)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(_nice_xticks(xmin, xmax))

        if idx >= (rows - 1) * cols:
            ax.set_xlabel('Reference CGM (mg/dL)')
        if idx % cols == 0:
            ax.set_ylabel('RMSE (mg/dL)')

    # Hide unused subplots
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    title = f'RMSE vs Reference CGM at {horizon_minutes}min Horizon'
    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved plot to {output_path}")


def plot_rmse_vs_label_combined(
    error_df: pd.DataFrame,
    horizon_minutes: int,
    output_path: Path,
    figsize: tuple = (7.0, 4.2),
    dpi: int | None = None,
    n_bins: int = 30,
    color_by: str = 'arch',
    bg_min: float = 39.0,
    bg_max: float | None = None,
    ylim: tuple | None = None,
    legend: str = 'right',
    legend_fontsize: float | None = None,
) -> None:
    """
    Create a single plot with all models' binned RMSE curves and CIs.

    Args:
        error_df: DataFrame with model, label, squared_error columns
        horizon_minutes: Prediction horizon in minutes (for title)
        output_path: Path to save the plot
        figsize: Figure size in inches
        dpi: Resolution for saved figure (default: paper style, 600 dpi)
        n_bins: Number of bins for computing stats
    """
    fig, ax = plt.subplots(figsize=figsize)

    models = sort_models_for_render(error_df['model'].unique())

    ci_mult = 1.96  # 95% CI

    for model in models:
        model_data = error_df[error_df['model'] == model]

        if model_data['n'].sum() < 50:
            continue

        # Binned RMSE
        bin_centers, rmse_values, rmse_sems, counts = compute_binned_rmse(
            model_data, n_bins=n_bins, bg_min=bg_min, bg_max=bg_max,
        )

        color = get_model_color_for(model, color_by=color_by)
        ax.plot(bin_centers, rmse_values, color=color,
                label=get_model_label(model, color_by=color_by),
                markevery=5,
                **line_style_for(model, color_by),
                **get_marker_edge_kwargs())
        ax.fill_between(bin_centers, rmse_values - ci_mult * rmse_sems, rmse_values + ci_mult * rmse_sems, color=color, alpha=0.15)

    ax.set_xlabel('Reference CGM (mg/dL)')
    ax.set_ylabel('RMSE (mg/dL)')
    ax.set_title(f'RMSE vs Reference CGM at {horizon_minutes}min Horizon')
    xmin, xmax = _label_xrange(error_df, bg_min=bg_min, bg_max=bg_max)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(_nice_xticks(xmin, xmax))
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if legend == 'none':
        pass
    elif legend == 'right':
        # Single combined legend stacked to the right of the axes.
        handles, labels = ax.get_legend_handles_labels()
        if color_by == 'feature':
            from model_styles import (
                _parse_model as _pm,
                ARCH_STYLES as _AS,
                FEATURE_COLORS as _FC,
                get_arch_legend_handles as _arch_h,
                get_feature_legend_handles as _feat_h,
            )
            parsed = [_pm(label) for label in labels]
            archs_present = [a for a in _AS.keys() if a in [p[0] for p in parsed]] or list(_AS.keys())
            feats_present = [k for k in _FC.keys() if k in [p[1] for p in parsed]] or list(_FC.keys())
            common = dict(
                fontsize=legend_fontsize,
                title_fontsize=legend_fontsize,
                framealpha=0.9,
                borderpad=0.6,
                handlelength=2.5,
                handletextpad=0.6,
            )
            feat_legend = ax.legend(
                handles=_feat_h(feats_present),
                title='Feature set',
                loc='upper left',
                bbox_to_anchor=(1.02, 1.0),
                **common,
            )
            ax.add_artist(feat_legend)
            ax.legend(
                handles=_arch_h(archs_present),
                title='Architecture',
                loc='upper left',
                bbox_to_anchor=(1.02, 0.55),
                **common,
            )
        else:
            ax.legend(
                handles, labels,
                loc='upper left',
                bbox_to_anchor=(1.02, 1.0),
                fontsize=legend_fontsize,
                framealpha=0.9,
                borderpad=0.6,
            )
    else:  # 'below' (legacy default)
        if color_by == 'feature':
            add_legends_below(fig, ax)
        else:
            add_model_legend_below(fig, ax)
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved combined plot to {output_path}")


def plot_rmse_vs_bg_panel(
    errors: dict,
    output_path: Path,
    figsize: tuple = (7.0, 3.0),
    n_bins: int = 30,
    color_by: str = 'arch',
    bg_min: float = 39.0,
    bg_max: float | None = None,
    ylim: tuple | None = None,
    hypo: float = 70.0,
    hyper: float = 180.0,
    legend: str = 'right',
    compact: bool = False,
) -> None:
    """
    One paper figure: a column per horizon, binned RMSE of every model on top
    (shared y axis) and the distribution of reference CGM as a strip below
    (shared x axis). The hypoglycemic (< `hypo` mg/dL) and hyperglycemic
    (> `hyper` mg/dL) ranges are shaded and a single legend, in the paper
    order of the models (PAPER_ORDER), sits on the right. With one horizon this is the
    standalone figure of that horizon.

    compact (one text column): no horizon title (give it in the caption), a
    shorter count strip with a one-line label, and the legend closer below.

    Args:
        errors: {horizon in minutes: compute_error_by_label rows}
    """
    horizons = list(errors)
    fig, axes = plt.subplots(
        2, len(horizons), figsize=figsize, sharex=True, sharey='row', squeeze=False,
        gridspec_kw={'height_ratios': [4.0, 1] if compact else [3.2, 1],
                     'hspace': 0.06 if compact else 0.08, 'wspace': 0.08},
    )
    first = errors[horizons[0]]
    xmin, xmax = _label_xrange(first, bg_min=bg_min, bg_max=bg_max)
    bins = np.linspace(xmin, xmax, n_bins + 1)
    models = sort_models_for_render(first['model'].unique())
    last_rmse = {}

    for j, h in enumerate(horizons):
        ax, ax_n = axes[0, j], axes[1, j]
        df = errors[h]
        for model in models:
            md = df[df['model'] == model]
            if md['n'].sum() < 50:
                continue
            x, r, sem, _ = compute_binned_rmse(md, n_bins=n_bins, bg_min=xmin, bg_max=xmax)
            color = get_model_color_for(model, color_by=color_by)
            style = line_style_for(model, color_by) | {'linewidth': 1.0, 'markersize': 3}
            ax.plot(x, r, color=color, label=get_model_label(model, color_by=color_by),
                    markevery=(0, 5), **style, **get_marker_edge_kwargs())
            ax.fill_between(x, r - 1.96 * sem, r + 1.96 * sem, color=color, alpha=0.15, lw=0)
            last_rmse[model] = np.sqrt(md['sum_se'].sum() / md['n'].sum())
        for a in (ax, ax_n):
            a.axvspan(xmin, hypo, color='0.9', zorder=0, lw=0)
            a.axvspan(hyper, xmax, color='0.95', zorder=0, lw=0)
        if not compact:
            ax.set_title(f'{h}-min horizon')
        ax.grid(True, axis='y', color='0.8', linewidth=0.4)
        if j == 0:
            ax.set_ylabel('RMSE (mg/dL)')
            ax.text((xmin + hypo) / 2, 0.98, 'hypo', transform=ax.get_xaxis_transform(),
                    ha='center', va='top', color='0.45', fontsize=6)
            ax.text(hyper + 4, 0.98, 'hyper', transform=ax.get_xaxis_transform(),
                    ha='left', va='top', color='0.45', fontsize=6)

        one = df[df['model'] == df['model'].iloc[0]]
        counts, _ = np.histogram(one['label'].to_numpy(float) + 0.5, bins=bins,
                                 weights=one['n'].to_numpy(float))
        ax_n.bar((bins[:-1] + bins[1:]) / 2, counts / 1e3, width=np.diff(bins) * 0.9,
                 color='0.6', lw=0)
        # faint grid drawn over the bars so it stays visible
        ax_n.grid(True, axis='y', color='white', linewidth=0.4, alpha=0.8)
        ax_n.set_axisbelow(False)
        ax_n.set_xlabel('Reference CGM (mg/dL)')
        if j == 0:
            ax_n.set_ylabel('n (×10³)' if compact else 'Windows\n(×1000)')
        ax_n.set_xlim(xmin, xmax)
        ax_n.set_xticks(_nice_xticks(xmin, xmax, max_ticks=7 if len(horizons) > 1 else 10))
    if ylim is not None:
        axes[0, 0].set_ylim(ylim)

    handles, labels = axes[0, -1].get_legend_handles_labels()
    # legend in the fixed paper order of the models (then by RMSE within an architecture)
    rank = {get_model_label(m, color_by=color_by): (paper_rank(m), v) for m, v in last_rmse.items()}
    order = sorted(range(len(labels)), key=lambda i: rank.get(labels[i], (np.inf, np.inf)))
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.align_ylabels(axes[:, 0])
    if legend == 'right':
        axes[0, -1].legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1.0),
                           handlelength=1.8)
    elif legend == 'below':
        fig.canvas.draw()   # place the legend right under the x label
        renderer = fig.canvas.get_renderer()
        bottom = axes[-1, 0].get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
        fig.legend(handles, labels, loc='upper center',
                   bbox_to_anchor=(0.5, bottom - (0.005 if compact else 0.0)),
                   ncol=4, handlelength=1.5, columnspacing=1.0)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved panel plot to {output_path}")


def plot_label_support(
    error_df: pd.DataFrame,
    horizon_minutes: int,
    output_path: Path,
    figsize: tuple = (7.0, 2.5),
    dpi: int | None = None,
    n_bins: int = 30,
    bg_min: float = 39.0,
    bg_max: float | None = None,
) -> None:
    """Bar chart of sample counts per Reference CGM bin (matches plot_rmse_by_bg x-axis)."""
    # Sample support is identical across models (one row per model per sample),
    # so use any single model's labels to bin once.
    one_model = error_df['model'].iloc[0]
    one = error_df[error_df['model'] == one_model]
    if one['n'].sum() == 0:
        print(f"No labels available for support plot; skipping {output_path}")
        return

    # Use the same bin edges that compute_binned_rmse uses (bg_min .. bg_max, n_bins).
    xmin, xmax = _label_xrange(error_df, bg_min=bg_min, bg_max=bg_max)
    bins = np.linspace(xmin, xmax, n_bins + 1)
    counts, _ = np.histogram(one['label'].to_numpy(float) + 0.5, bins=bins, weights=one['n'].to_numpy(float))
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_width = bins[1] - bins[0]

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(bin_centers, counts, width=bin_width * 0.9, color='steelblue', edgecolor='none')
    ax.set_xlabel('Reference CGM (mg/dL)')
    ax.set_ylabel('Samples')
    ax.set_title(
        f'Reference CGM Distribution (n = {int(one["n"].sum()):,})',
    )
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(_nice_xticks(xmin, xmax))
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved support plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot prediction error vs reference CGM label"
    )
    add_summary_arg(parser)
    parser.add_argument(
        "--horizon",
        type=int,
        choices=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
        default=60,
        help="Prediction horizon in minutes (default: 60)",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=30,
        help="Number of bins for computing stats (default: 30)",
    )
    parser.add_argument(
        "--bg-min",
        type=float,
        default=39.0,
        help="Lower x-axis / bin edge in mg/dL (default: 39, the CGM physical floor)",
    )
    parser.add_argument(
        "--bg-max",
        type=float,
        default=None,
        help="Upper x-axis / bin edge in mg/dL (default: 99th percentile of label values)",
    )
    parser.add_argument(
        "--panel",
        type=int,
        nargs='+',
        default=None,
        metavar='H',
        help="One paper figure: a column per horizon H (minutes) with RMSE curves "
             "and the CGM distribution below (e.g. --panel 30 60)",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Create a single plot with all models instead of grid",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output plot file (auto-generated if not specified)",
    )
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=None,
        metavar=('YMIN', 'YMAX'),
        help="Y-axis limits for the combined RMSE plot (e.g. --ylim 0 70)",
    )
    parser.add_argument(
        "--legend",
        choices=['right', 'below', 'none'],
        default='right',
        help="Legend placement for the combined plot (default: right)",
    )
    parser.add_argument(
        "--legend-fontsize",
        type=float,
        default=None,
        help="Legend font size for the combined plot (default: paper style, 7 pt)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Panel mode, one text column: no horizon title, shorter count strip",
    )
    add_model_filter_args(parser)
    add_figsize_arg(parser, default=(7.0, 4.2), help_suffix=' [combined mode]')
    add_figsize_arg(parser, name='--figsize-grid', default=(7.0, 5.0), help_suffix=' [grid mode]')
    add_figsize_arg(parser, name='--figsize-support', default=(7.0, 2.5), help_suffix=' [support bar chart]')

    args = parser.parse_args()

    if args.output is None:
        suffix = "_combined" if args.combined else "_grid"
        args.output = Path(f"error_vs_label_{args.horizon}min{suffix}.png")

    keep_models, color_by = apply_model_filter(model_names(args.summary), args)
    print(f"Models: {', '.join(keep_models)}")

    if args.panel:
        errors = {h: compute_error_by_label(args.summary, keep_models, h // 5 - 1) for h in args.panel}
        plot_rmse_vs_bg_panel(
            errors, args.output, figsize=tuple(args.figsize), n_bins=args.n_bins,
            color_by=color_by, bg_min=args.bg_min, bg_max=args.bg_max,
            ylim=tuple(args.ylim) if args.ylim is not None else None,
            legend=args.legend, compact=args.compact,
        )
        return 0

    # Convert horizon to timestep
    timestep = (args.horizon // 5) - 1
    print(f"Using {args.horizon}min horizon (timestep {timestep})")

    # Compute error by label
    print("Computing prediction errors...")
    error_df = compute_error_by_label(args.summary, keep_models, timestep)
    print(f"Errors of {int(error_df['n'].sum()):,} predictions")

    # Plot
    print(f"Generating plot with {args.n_bins} bins...")
    if args.combined:
        plot_rmse_vs_label_combined(
            error_df, args.horizon, args.output,
            figsize=tuple(args.figsize),
            n_bins=args.n_bins, color_by=color_by,
            bg_min=args.bg_min, bg_max=args.bg_max,
            ylim=tuple(args.ylim) if args.ylim is not None else None,
            legend=args.legend,
            legend_fontsize=args.legend_fontsize,
        )
    else:
        plot_rmse_vs_label(
            error_df, args.horizon, args.output,
            figsize=tuple(args.figsize_grid),
            n_bins=args.n_bins,
            bg_min=args.bg_min, bg_max=args.bg_max,
        )

    # Always emit a companion support bar chart at the same dimensions as the
    # main figure so the two PNGs share an identical footprint when stacked.
    # --figsize-support is only honored if the user passes it explicitly.
    support_output = args.output.with_stem(args.output.stem + '_support')
    main_figsize = tuple(args.figsize) if args.combined else tuple(args.figsize_grid)
    support_figsize = (
        tuple(args.figsize_support) if '--figsize-support' in sys.argv else main_figsize
    )
    plot_label_support(
        error_df, args.horizon, support_output,
        figsize=support_figsize,
        n_bins=args.n_bins,
        bg_min=args.bg_min, bg_max=args.bg_max,
    )

    return 0


if __name__ == "__main__":
    exit(main())
