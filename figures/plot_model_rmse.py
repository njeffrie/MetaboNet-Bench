#!/usr/bin/env python3
"""
Plot RMSE by prediction horizon for each model.

Each timestep represents 5 minutes, so we plot RMSE at 5m, 10m, 15m, ..., 60m.
"""

import argparse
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
    sort_models_for_render,
)
from summary_io import add_metrics, add_summary_arg, aggregate, load, model_names


def compute_rmse_by_timestep(summary_dir: Path, models: list) -> pd.DataFrame:
    """
    RMSE of each model at each horizon, from the figure summary.

    Returns:
        DataFrame with model, timestep, minutes, rmse columns
    """
    bp = load(summary_dir, 'by_participant', models)
    m = add_metrics(aggregate(bp[bp['horizon'] > 0], ['model', 'horizon']))
    return pd.DataFrame({'model': m['model'], 'timestep': m['horizon'] // 5 - 1,
                         'minutes': m['horizon'], 'rmse': m['rmse']})


def draw_rmse_by_timestep(ax, rmse_df: pd.DataFrame, color_by: str = 'arch',
                          mmol_axis: bool = True) -> list:
    """RMSE against horizon, one line per model, on ``ax``; returns the models
    in drawing order."""
    # Within each render-order group (non-gluforecast first, gluforecast last on top),
    # order worst -> best by mean RMSE so better models within the group draw on top.
    mean_rmse = rmse_df.groupby('model')['rmse'].mean()
    models = sort_models_for_render(
        rmse_df['model'].unique(),
        secondary_key=lambda m: -mean_rmse[m],
    )

    for i, model in enumerate(models):
        model_data = rmse_df[rmse_df['model'] == model].sort_values('minutes')
        ax.plot(
            model_data['minutes'],
            model_data['rmse'],
            label=get_model_label(model, color_by=color_by),
            color=get_model_color_for(model, color_by=color_by),
            zorder=2 + i,
            **line_style_for(model, color_by),
            **get_marker_edge_kwargs(),
        )

    ax.set_xlabel('Prediction Horizon (minutes)')
    ax.set_ylabel('RMSE (mg/dL)')

    if mmol_axis:
        # Mirror y-axis in mmol/L on the right (1 mmol/L = 18.0182 mg/dL)
        MGDL_PER_MMOL = 18.0182
        ax_right = ax.secondary_yaxis(
            'right',
            functions=(lambda y: y / MGDL_PER_MMOL, lambda y: y * MGDL_PER_MMOL),
        )
        ax_right.set_ylabel('RMSE (mmol/L)')

    # Set x-axis ticks at each 5-minute interval
    time_minutes = [(t + 1) * 5 for t in range(12)]
    ax.set_xticks(time_minutes)
    ax.set_xlim(0, 65)
    ax.grid(True, alpha=0.3)
    return models


def add_ranked_legend(ax, rmse_df: pd.DataFrame, models: list, color_by: str,
                      **legend_kw) -> None:
    """One column inside the empty upper-left corner, best model (at the last
    horizon) first."""
    handles, labels = ax.get_legend_handles_labels()
    last = rmse_df[rmse_df['minutes'] == rmse_df['minutes'].max()].set_index('model')['rmse']
    rank = {get_model_label(m, color_by=color_by): last.get(m, np.inf) for m in models}
    order = sorted(range(len(labels)), key=lambda i: rank[labels[i]])
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc='upper left', **{'handlelength': 1.6, **legend_kw})


def plot_rmse_by_timestep(
    rmse_df: pd.DataFrame,
    output_path: Path,
    figsize: tuple = (7, 4.5),
    dpi: int | None = None,
    color_by: str = 'arch',
) -> None:
    """
    Create line plot of RMSE by timestep for each model.

    Args:
        rmse_df: DataFrame with model, minutes, rmse columns
        output_path: Path to save the plot
        figsize: Figure size in inches
        dpi: Resolution for saved figure (default: paper style, 600 dpi)
    """
    fig, ax = plt.subplots(figsize=figsize)
    models = draw_rmse_by_timestep(ax, rmse_df, color_by)

    plt.tight_layout()
    if color_by == 'feature':
        add_legends_below(fig, ax)
    else:
        add_ranked_legend(ax, rmse_df, models, color_by)
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot RMSE by prediction horizon for each model"
    )
    add_summary_arg(parser)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model_rmse_by_timestep.png"),
        help="Output plot file (default: model_rmse_by_timestep.png)",
    )
    add_model_filter_args(parser)
    add_figsize_arg(parser, default=(7.0, 4.5))

    args = parser.parse_args()

    keep, color_by = apply_model_filter(model_names(args.summary), args)
    print(f"Models: {', '.join(keep)}")

    rmse_df = compute_rmse_by_timestep(args.summary, keep)

    pivot_table = rmse_df.pivot(index='minutes', columns='model', values='rmse')
    print("\nRMSE (mg/dL) by model and prediction horizon:")
    print(pivot_table.round(2).to_string())

    plot_rmse_by_timestep(rmse_df, args.output, figsize=tuple(args.figsize), color_by=color_by)

    return 0


if __name__ == "__main__":
    exit(main())
