#!/usr/bin/env python3
"""
One-column figure: DTS error grid of the best model at 30 min (top) and RMSE
against prediction horizon for every model (bottom). With --grid-output, also
the DTS grid of the best model alone, as compact as possible for one column.

Top: the vector DTS grid (figures/dts_vector.py) of the model with the lowest
30-min RMSE, a fixed random sample of its 30-min predictions on top, and a
risk-grade strip below with the share of all its predictions in every zone.
Bottom: the RMSE-by-horizon plot of plot_model_rmse.py. Reads the figure
summary (by_participant, dts_points, dts_zones) written by summarize_results.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import dts_vector
from model_styles import (
    COLUMN_WIDTH,
    add_figsize_arg,
    add_model_filter_args,
    apply_model_filter,
    get_model_label,
)
from plot_model_rmse import add_ranked_legend, compute_rmse_by_timestep, draw_rmse_by_timestep
from summary_io import add_summary_arg, load, model_names

ZONES = 'ABCDE'
INK = plt.rcParams['axes.edgecolor']  # grey of the paper style, for ticks and spines
VMAX_GRID = 600  # mg/dL: the full DTS grid


def draw_zone_strip(ax, pct):
    """Five risk-grade cells under the grid: zone letter and share inside,
    risk name below."""
    for k, zone in enumerate(ZONES):
        ax.add_patch(plt.Rectangle((k, 0), 1, 1, facecolor=dts_vector.COLORS[k],
                                   edgecolor='black', linewidth=0.6))
        ax.text(k + 0.5, 0.5, f'{zone}  {pct[zone]:.2f}%', ha='center', va='center',
                fontsize=6.5, color='black')
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(5) + 0.5)
    ax.set_xticklabels(dts_vector.RISK, fontsize=6.5)
    ax.tick_params(axis='x', length=0, pad=2)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_best_grid(ax, points, vmax=VMAX_GRID, mmol_axes=True, tick_size=7, label_size=8,
                   letter_size=7):
    """DTS grid on 0..vmax mg/dL with the predictions as small dark dots
    (white rim), which stand out on every zone color."""
    dts_vector.draw_grid(ax, line_width=0.8, letter_size=letter_size, tick_size=tick_size,
                         label_size=label_size, tick_step=100, mmol_step=10 if vmax > 450 else 5,
                         mmol_axes=mmol_axes, vmax=vmax, ink=INK)
    ax.scatter(points['label'], points['pred'], s=5, facecolors='0.1', edgecolors='white',
               linewidths=0.25, alpha=0.9, zorder=2, clip_on=True, rasterized=True)
    ax.set_box_aspect(1)


def draw_zone_column(ax, pct):
    """Five risk-grade cells stacked beside the grid (A at the bottom), with the
    zone, its risk and the share of all predictions inside each cell."""
    for k, zone in enumerate(ZONES):
        ax.add_patch(plt.Rectangle((0, k), 1, 1, facecolor=dts_vector.COLORS[k],
                                   edgecolor='black', linewidth=0.6))
        ax.text(0.5, k + 0.5, f'{zone}: {dts_vector.RISK[k]}\n{pct[zone]:.2f}%',
                ha='center', va='center', fontsize=7, color='black', linespacing=1.25)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_grid_only(points, pct, output_path, figsize, vmax):
    """Compact one-column DTS grid: square grid in mg/dL, zone shares in a
    column of cells on its right."""
    fig = plt.figure(figsize=figsize)
    w, h = figsize
    # inches; grid is side x side, then the mmol/L axis, then the zone cells
    left, bottom, top_pad = 0.50, 0.36, 0.06
    mmol_w, strip_w, gap = 0.40, 0.62, 0.03
    side = min(h - bottom - top_pad, w - left - mmol_w - gap - strip_w - 0.02)
    ax = fig.add_axes([left / w, bottom / h, side / w, side / h])
    cax = fig.add_axes([(left + side + mmol_w + gap) / w, bottom / h, strip_w / w, side / h])
    draw_best_grid(ax, points, vmax=vmax, mmol_axes={'right'})
    ax.set_xlabel('Reference glucose (mg/dL)', labelpad=2)
    ax.set_ylabel('Predicted glucose (mg/dL)', labelpad=2)
    for sec in ax.child_axes:   # the mmol/L axis drawn by dts_vector
        sec.set_ylabel('Predicted glucose (mmol/L)', rotation=270, labelpad=10)
    draw_zone_column(cax, pct)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved plot to {output_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    add_summary_arg(parser)
    parser.add_argument('--output', type=Path, default=Path('dts_rmse_column.png'))
    parser.add_argument('--horizon', type=int, default=30,
                        help='horizon (minutes) that picks the best model (default 30, '
                             'the horizon of the DTS points)')
    parser.add_argument('--grid-output', type=Path, default=None,
                        help='also write the compact DTS grid of the best model alone '
                             '(one column) to this file')
    parser.add_argument('--grid-figsize', type=float, nargs=2, default=(COLUMN_WIDTH, 2.45),
                        metavar=('W', 'H'))
    parser.add_argument('--vmax', type=float, default=VMAX_GRID,
                        help=f'DTS axis range 0..vmax mg/dL (default {VMAX_GRID}, the full grid)')
    add_model_filter_args(parser)
    add_figsize_arg(parser, default=(COLUMN_WIDTH, 5.6))
    args = parser.parse_args()

    keep, color_by = apply_model_filter(model_names(args.summary), args)
    rmse_df = compute_rmse_by_timestep(args.summary, keep)
    at_h = rmse_df[rmse_df['minutes'] == args.horizon].set_index('model')['rmse']
    best = at_h.idxmin()
    print(f'Best model at {args.horizon} min: {best} (RMSE {at_h[best]:.2f} mg/dL)')

    points = load(args.summary, 'dts_points', [best])
    zones = load(args.summary, 'dts_zones', [best]).set_index('zone')['n'].reindex(
        list(ZONES), fill_value=0)
    pct = 100 * zones / zones.sum()

    if args.grid_output is not None:
        plot_grid_only(points, pct, args.grid_output, tuple(args.grid_figsize), args.vmax)

    fig = plt.figure(figsize=tuple(args.figsize))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.075, 0.82], hspace=0.0)
    ax_grid = fig.add_subplot(gs[0])
    ax_strip = fig.add_subplot(gs[1])
    ax_rmse = fig.add_subplot(gs[2])

    # ---- top: DTS grid of the best model ----
    draw_best_grid(ax_grid, points, vmax=args.vmax)
    ax_grid.set_title(f'{get_model_label(best)}, {args.horizon}-min predictions', pad=4)
    draw_zone_strip(ax_strip, pct)

    # ---- bottom: RMSE against horizon ----
    models = draw_rmse_by_timestep(ax_rmse, rmse_df, color_by)
    add_ranked_legend(ax_rmse, rmse_df, models, color_by, fontsize=6.5,
                      labelspacing=0.2, handlelength=1.4)
    ax_rmse.tick_params(axis='x', labelsize=7)

    # strip right under the grid (same width), RMSE panel below with room for
    # the grid's x label
    fig.canvas.draw()
    g = ax_grid.get_position()
    s = ax_strip.get_position()
    strip_h = s.height * 0.75
    gap = 0.075  # figure fraction between the grid and the strip, for the x label
    ax_strip.set_position([g.x0, g.y0 - gap - strip_h, g.width, strip_h])
    r = ax_rmse.get_position()
    ax_rmse.set_position([r.x0, r.y0, r.width, g.y0 - gap - strip_h - 0.06 - r.y0])

    # panel letters at the same x, level with the top of each panel
    for ax, letter in ((ax_grid, 'a'), (ax_rmse, 'b')):
        fig.text(0.0, ax.get_position().y1, letter, fontsize=9, fontweight='bold',
                 va='bottom', ha='left', color='0.25')

    fig.savefig(args.output, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved plot to {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
