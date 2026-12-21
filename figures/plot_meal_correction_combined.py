#!/usr/bin/env python3
"""
Combined figure: side-by-side RMSE-difference plots for the meal-impact and
corrective-bolus analyses, sharing a single legend.

Left panel  : RMSE(has meal) - RMSE(no meal)            (per model, per horizon)
Right panel : RMSE(with correction) - RMSE(without)     (per model, per horizon)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from model_styles import (
    ARCH_DISPLAY_NAMES,
    ARCH_STYLES,
    FEATURE_COLORS,
    FEATURE_SUFFIX,
    add_model_filter_args,
    apply_model_filter,
    get_arch_legend_handles,
    get_feature_legend_handles,
    get_marker_edge_kwargs,
    get_model_color,
    get_model_color_for,
    get_model_label,
    get_model_linestyle,
    get_model_marker,
    line_style_for,
    sort_models_for_render,
    _parse_model,
)
from summary_io import add_summary_arg, condition_counts, condition_rmse, model_names


def rmse_per_model_per_horizon(summary_dir: Path, models: list[str], condition: str,
                               horizons: list[int]) -> pd.DataFrame:
    """RMSE indexed by model with one column per horizon step, for one
    condition of the figure summary."""
    return condition_rmse(summary_dir, models, condition, horizons)


def rmse_dict(summary_dir: Path, models: list[str], condition: str,
              horizons: list[int]) -> dict[str, list[float]]:
    """Per-model RMSE list (one entry per horizon)."""
    rmse_df = rmse_per_model_per_horizon(summary_dir, models, condition, horizons)
    nan_row = [np.nan] * len(horizons)
    return {
        m: rmse_df.loc[m, horizons].tolist() if m in rmse_df.index else nan_row
        for m in models
    }


def _plot_lines(ax, models, horizon_minutes, results, color_by):
    for model in models:
        ax.plot(
            horizon_minutes, results[model],
            label=get_model_label(model, color_by=color_by),
            color=get_model_color_for(model, color_by=color_by),
            **line_style_for(model, color_by),
            **get_marker_edge_kwargs(),
        )


def plot_side_by_side(
    output_path: Path,
    figsize: tuple,
    models: list[str],
    horizon_minutes: list[int],
    color_by: str,
    left_results: dict,
    right_results: dict,
    left_title: str,
    right_title: str,
    ylabel: str,
    suptitle: str,
    ylim: tuple | None,
    show_zero_line: bool,
    show_legend: bool,
    legend_fontsize: int,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    _plot_lines(ax1, models, horizon_minutes, left_results, color_by)
    _plot_lines(ax2, models, horizon_minutes, right_results, color_by)

    for ax in (ax1, ax2):
        if show_zero_line:
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax.set_xlabel('Prediction Horizon (minutes)')
        ax.set_xticks(horizon_minutes)
        ax.grid(alpha=0.3)

    ax1.set_ylabel(ylabel)
    ax1.set_title(left_title)
    ax2.set_title(right_title)

    if ylim is not None:
        ax1.set_ylim(ylim)
        ax2.set_ylim(ylim)

    if suptitle:
        plt.suptitle(suptitle, y=1.02)
    plt.tight_layout()

    if show_legend:
        add_shared_style_legend(
            fig, ax1,
            color_by=color_by,
            fontsize=legend_fontsize,
            title_fontsize=legend_fontsize,
        )

    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def add_shared_style_legend(
    fig,
    ax,
    color_by: str,
    fontsize: float | None = None,
    title_fontsize: float | None = None,
    y: float = -0.03,
) -> None:
    """One legend below the figure: feature-set + architecture (or per-model fallback)."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return

    if color_by == 'feature':
        parsed = [_parse_model(label) for label in labels]
        plotted_archs = [a for a, _ in parsed]
        plotted_features = [f for _, f in parsed]
        arch_keys = [a for a in ARCH_STYLES.keys() if a in plotted_archs] or list(ARCH_STYLES.keys())
        feat_keys = [k for k in FEATURE_COLORS.keys() if k in plotted_features] or list(FEATURE_COLORS.keys())

        common = dict(
            fontsize=fontsize,
            title_fontsize=title_fontsize,
            framealpha=0.9,
            columnspacing=1.2,
            handletextpad=0.5,
            borderpad=0.5,
            borderaxespad=0.0,
        )
        fig.legend(
            handles=get_feature_legend_handles(feat_keys),
            title='Feature set',
            loc='upper right',
            bbox_to_anchor=(0.49, y),
            ncol=2,
            **common,
        )
        fig.legend(
            handles=get_arch_legend_handles(arch_keys),
            title='Architecture',
            loc='upper left',
            bbox_to_anchor=(0.51, y),
            ncol=min(len(arch_keys), 4),
            **common,
        )
    else:
        ncol = min(len(handles), 4)
        fig.legend(
            handles, labels,
            loc='upper center',
            bbox_to_anchor=(0.5, y),
            ncol=ncol,
            fontsize=fontsize,
            title_fontsize=title_fontsize,
            framealpha=0.9,
        )


def plot_ablation_scatter(
    output_path: Path,
    cohorts: list[tuple[str, str, str, str, str]],
    summary_dir: Path,
    models: list[str],
    horizons: list[int],
    figsize: tuple,
    ylim: tuple | None,
    show_legend: bool,
    legend_fontsize: int,
    layout: str = 'row',
    ylabel: str = 'RMSE, mean over horizons (mg/dL)',
) -> None:
    """Paired scatter: ``no-event`` vs ``has-event`` mean RMSE per model variant.

    Within each architecture group the 4 feature variants are at small horizontal
    offsets, colored by feature set. At each x-offset two markers are drawn — an
    open circle for the ``no-event`` cohort and a filled circle for the
    ``has-event`` cohort — connected by a dotted vertical line so the gap is
    visually obvious. A bracket right of each cluster gives the spread between
    the best and worst feature set (Δ); it is offset in points from the last
    marker so it never sits under a dot, whatever the figure width.

    ``cohorts`` items are ``(title, condition_neg, condition_pos, neg_label, pos_label)``;
    the labels define the control and event cohorts under the title.
    ``layout`` is ``'row'`` (panels side by side, full page width) or
    ``'column'`` (panels stacked, one text column).
    """
    import matplotlib.transforms as mtransforms
    from matplotlib.lines import Line2D

    feature_order = ['none', 'carbs', 'insulin', 'insulin+carbs']
    arch_order = ['lstm', 'gluforecast', 'units', 'lightgbm', 'ridge']

    by_arch: dict[str, dict[str, str]] = {}
    for m in models:
        arch, feat = _parse_model(m)
        if arch in arch_order:
            by_arch.setdefault(arch, {})[feat] = m
    archs_present = [a for a in arch_order if a in by_arch]

    if not archs_present:
        print(f"  Skipping ablation scatter: no recognised ablation architectures in {models}")
        return

    column = layout == 'column'
    n_panels = len(cohorts)
    if column:
        fig, axes = plt.subplots(n_panels, 1, figsize=figsize, sharex=True)
    else:
        # own y range per panel: the correction cohorts sit ~10 mg/dL higher,
        # a shared axis would squeeze both clusters
        fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    axes = np.atleast_1d(axes)

    n_groups = len(archs_present)
    arch_spacing = 1.3           # horizontal distance between architecture groups
    spread = 0.42 if column else 0.48  # total spread of the 4 feature dots within a group
    marker_size = 14 if column else 22
    bracket_gap = 4.5            # pt between the last marker centre and the bracket spine
    bracket_tick = 1.5           # pt, length of the bracket caps
    text_gap = 1.2               # pt between the bracket and its label
    delta_fontsize = 5.5 if column else 6
    edge_pad = 0.35              # x padding so the outer bracket labels fit
    x_centers = np.arange(n_groups) * arch_spacing
    n_pts = len(feature_order)
    step = spread / max(n_pts - 1, 1)

    for ax, (title, cond_neg, cond_pos, neg_label, pos_label) in zip(axes, cohorts):
        neg_mean = rmse_per_model_per_horizon(summary_dir, models, cond_neg, horizons).mean(axis=1)
        pos_mean = rmse_per_model_per_horizon(summary_dir, models, cond_pos, horizons).mean(axis=1)

        for xc in x_centers:
            ax.axvline(x=xc, color='lightgrey', linewidth=0.6, alpha=0.5, zorder=0)

        # Plot all dots and connectors.
        for i, feat in enumerate(feature_order):
            offset = (i - (n_pts - 1) / 2) * step
            color = FEATURE_COLORS[feat]
            for j, arch in enumerate(archs_present):
                m = by_arch.get(arch, {}).get(feat)
                if m is None:
                    continue
                yn = neg_mean.get(m, np.nan)
                yp = pos_mean.get(m, np.nan)
                x = x_centers[j] + offset
                if not (np.isnan(yn) or np.isnan(yp)):
                    ax.plot(
                        [x, x], [yn, yp],
                        color=color, linestyle=':', linewidth=0.8,
                        alpha=0.85, zorder=2,
                    )
                if not np.isnan(yn):
                    ax.scatter(
                        x, yn,
                        facecolors='white', edgecolors=color,
                        linewidths=1.0 if column else 1.2, s=marker_size, zorder=3,
                    )
                if not np.isnan(yp):
                    ax.scatter(
                        x, yp,
                        facecolors=color, edgecolors='white',
                        linewidths=0.4, s=marker_size + 4, zorder=4,
                    )

        # Per architecture: bracket over the spread between the best and worst
        # feature set, right of the event and of the control dots. x is the
        # last dot of the cluster, shifted right by a fixed number of points.
        def shifted(dx_pt):
            return mtransforms.offset_copy(ax.transData, fig=fig, x=dx_pt, y=0, units='points')

        spine_tr = shifted(bracket_gap)
        cap_tr = shifted(bracket_gap - bracket_tick)
        text_tr = shifted(bracket_gap + text_gap)
        kw = dict(color='0.3', linewidth=0.6, zorder=5, solid_capstyle='butt')
        for j, arch in enumerate(archs_present):
            x_last = x_centers[j] + spread / 2
            for means in (pos_mean, neg_mean):
                vals = [means.get(by_arch[arch].get(f), np.nan) for f in feature_order]
                vals = [v for v in vals if not np.isnan(v)]
                if len(vals) < 2:
                    continue
                lo, hi = min(vals), max(vals)
                ax.plot([x_last, x_last], [lo, hi], transform=spine_tr, **kw)
                for yy in (lo, hi):
                    # cap: short horizontal segment from cap_tr to spine_tr
                    ax.annotate('', xy=(x_last, yy), xycoords=spine_tr,
                                xytext=(x_last, yy), textcoords=cap_tr,
                                arrowprops=dict(arrowstyle='-', color='0.3', lw=0.6,
                                                shrinkA=0, shrinkB=0))
                ax.text(x_last, (lo + hi) / 2, f'Δ {hi - lo:.2f}', transform=text_tr,
                        ha='left', va='center', fontsize=delta_fontsize, color='0.3',
                        zorder=6)

        ax.set_xticks(x_centers)
        ax.set_xticklabels([ARCH_DISPLAY_NAMES.get(a, a) for a in archs_present])
        # generic name, then the event / control definitions in small grey text
        sub_fs = 6 if column else 6.5
        ax.set_title(title, pad=19 if column else 21)
        ax.text(0.5, 1.02, f'{pos_label}\n{neg_label}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=sub_fs, color='0.35', linespacing=1.3)
        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)
        left_pad = 0.0 if column else edge_pad  # no label left of the first cluster
        ax.set_xlim(x_centers[0] - arch_spacing / 2 - left_pad,
                    x_centers[-1] + arch_spacing / 2 + edge_pad)
        if ylim is not None:
            ax.set_ylim(ylim)
        # fewer, integer y ticks: narrower tick labels, more room for the data
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        if column:
            ax.tick_params(axis='x', labelsize=7)

    if not column:
        axes[0].set_ylabel(ylabel)

    if column:
        # one y label shared by the stacked panels, in the left margin
        plt.tight_layout(h_pad=0.6, rect=(0.045, 0, 1, 1))
        fig.text(0.0, 0.5, ylabel, rotation=90,
                 ha='left', va='center', fontsize=plt.rcParams['axes.labelsize'],
                 color=plt.rcParams['axes.labelcolor'])
    else:
        plt.tight_layout()
    if show_legend:
        marker_handles = [
            Line2D([0], [0], marker='o', linestyle='', color='black',
                   markerfacecolor='white', markeredgecolor='black',
                   markersize=4, markeredgewidth=0.8, label='Control (no event)'),
            Line2D([0], [0], marker='o', linestyle='', color='black',
                   markerfacecolor='dimgray', markeredgecolor='black',
                   markersize=4, markeredgewidth=0.4, label='Event (meal or correction)'),
            Line2D([0], [0], linestyle=':', color='black', linewidth=0.8,
                   label='Event − control'),
            Line2D([0], [0], marker='$]$', linestyle='', color='0.3', markersize=6,
                   label='Δ: best − worst feature set'),
        ]
        common = dict(fontsize=legend_fontsize, title_fontsize=legend_fontsize,
                      framealpha=0.9, handletextpad=0.5)
        if column:
            # one legend below the bottom panel, no titles: feature sets in the
            # first column (colors), cohort markers in the second
            fig.legend(
                handles=get_feature_legend_handles(feature_order) + marker_handles,
                loc='upper center', bbox_to_anchor=(0.52, 0.0),
                ncol=2, columnspacing=1.0, **common,
            )
        else:
            # one legend right under the x tick labels, no titles, 2 rows:
            # feature sets (colors) in the first two columns, cohort markers after
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bottom = min(a.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
                         for a in axes)
            fig.legend(
                handles=get_feature_legend_handles(feature_order) + marker_handles,
                loc='upper center', bbox_to_anchor=(0.5, bottom - 0.01),
                ncol=4, columnspacing=1.4, **common,
            )

    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Combined meal/correction RMSE-difference figure with a shared legend"
    )
    add_summary_arg(parser)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("rmse_meal_correction_diff.png"),
        help="Output plot file",
    )
    add_model_filter_args(parser)
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=None,
        metavar=('YMIN', 'YMAX'),
        help="Shared y-limits for the diff panels (e.g. --ylim -2 18)",
    )
    parser.add_argument(
        "--ylim-meal",
        type=float,
        nargs=2,
        default=None,
        metavar=('YMIN', 'YMAX'),
        help="Y-limits for the meal absolute side-by-side plot (no meal | has meal)",
    )
    parser.add_argument(
        "--ylim-correction",
        type=float,
        nargs=2,
        default=None,
        metavar=('YMIN', 'YMAX'),
        help="Y-limits for the correction absolute side-by-side plot (no corr | with corr)",
    )
    parser.add_argument(
        "--ylim-ablation",
        type=float,
        nargs=2,
        default=None,
        metavar=('YMIN', 'YMAX'),
        help="Y-limits for the per-architecture ablation scatter",
    )
    parser.add_argument(
        "--figsize-ablation",
        type=float,
        nargs=2,
        default=[7.0, 2.3],
        metavar=('W', 'H'),
        help="Figure size (inches) for the full-width ablation scatter (default: 7.0 2.3)",
    )
    parser.add_argument(
        "--figsize-ablation-column",
        type=float,
        nargs=2,
        default=[3.35, 4.0],
        metavar=('W', 'H'),
        help="Figure size (inches) for the one-column ablation scatter (default: 3.35 4.0)",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs=2,
        default=[5, 60],
        metavar=('MIN_MIN', 'MAX_MIN'),
        help="Horizon range in minutes, multiples of 5 (default: 5 60)",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=[7.0, 2.5],
        metavar=('W', 'H'),
        help="Figure size (inches) for the side-by-side plot (default: 14 5)",
    )
    parser.add_argument(
        "--no-legend",
        action="store_true",
        help="Suppress the shared legend",
    )
    parser.add_argument(
        "--legend-fontsize",
        type=float,
        default=None,
        help="Font size for the shared legend (default: paper style, 7 pt)",
    )
    args = parser.parse_args()

    h_min_min, h_max_min = args.horizons
    if h_min_min < 5 or h_max_min > 60 or h_min_min % 5 or h_max_min % 5 or h_min_min > h_max_min:
        raise SystemExit(f"--horizons must be multiples of 5 in [5, 60] with MIN_MIN <= MAX_MIN; got {args.horizons}")

    models, color_by = apply_model_filter(model_names(args.summary), args)
    models = sort_models_for_render(models)
    print(f"  Models: {models}")

    horizons = list(range((h_min_min // 5) - 1, (h_max_min // 5)))
    horizon_minutes = [(h + 1) * 5 for h in horizons]

    def per_model(condition):
        """Mean number of predictions per model at the first horizon."""
        return condition_counts(args.summary, models, condition, horizons[0]).mean()

    for condition in ('no_meal', 'has_meal', 'hyper_no_correction', 'hyper_correction'):
        if not per_model(condition) > 0:
            raise SystemExit(f'no {condition} predictions in {args.summary}: the meal conditions '
                             'need the carb records of the test data (summarize_results.py '
                             '--test_data)')

    # ---- Meal subgroup ----
    meal_no = rmse_dict(args.summary, models, 'no_meal', horizons)
    meal_yes = rmse_dict(args.summary, models, 'has_meal', horizons)
    meal_diff = {m: [meal_yes[m][i] - meal_no[m][i] for i in range(len(horizons))] for m in models}

    # ---- Correction subgroup ----
    corr_no = rmse_dict(args.summary, models, 'hyper_no_correction', horizons)
    corr_yes = rmse_dict(args.summary, models, 'hyper_correction', horizons)
    corr_diff = {m: [corr_yes[m][i] - corr_no[m][i] for i in range(len(horizons))] for m in models}

    # ---- Plots ----
    figsize = tuple(args.figsize)
    show_legend = not args.no_legend

    # 1) Combined diff: meal-impact diff | correction-impact diff
    plot_side_by_side(
        output_path=args.output,
        figsize=figsize,
        models=models,
        horizon_minutes=horizon_minutes,
        color_by=color_by,
        left_results=meal_diff,
        right_results=corr_diff,
        left_title='Recent meal\n(meal − no meal)',
        right_title='Correction bolus during hyperglycemia\n(correction − no correction)',
        ylabel='RMSE Difference (mg/dL)',
        suptitle='',
        ylim=tuple(args.ylim) if args.ylim is not None else None,
        show_zero_line=True,
        show_legend=show_legend,
        legend_fontsize=args.legend_fontsize,
    )

    # 2) Meal absolute side-by-side: No Meal | Has Meal
    n_no_meal = round(per_model('no_meal'))
    n_has_meal = round(per_model('has_meal'))
    plot_side_by_side(
        output_path=args.output.with_stem(args.output.stem + '_meal'),
        figsize=figsize,
        models=models,
        horizon_minutes=horizon_minutes,
        color_by=color_by,
        left_results=meal_no,
        right_results=meal_yes,
        left_title=f'No meal: no carbs in past 4 h\n(n = {n_no_meal:,} per model)',
        right_title=f'Meal: carbs in past 30 min\n(n = {n_has_meal:,} per model)',
        ylabel='RMSE (mg/dL)',
        suptitle='',
        ylim=tuple(args.ylim_meal) if args.ylim_meal is not None else None,
        show_zero_line=False,
        show_legend=show_legend,
        legend_fontsize=args.legend_fontsize,
    )

    # 3) Correction absolute side-by-side: No Correction | With Correction
    n_no_corr = round(per_model('hyper_no_correction'))
    n_with_corr = round(per_model('hyper_correction'))
    plot_side_by_side(
        output_path=args.output.with_stem(args.output.stem + '_correction'),
        figsize=figsize,
        models=models,
        horizon_minutes=horizon_minutes,
        color_by=color_by,
        left_results=corr_no,
        right_results=corr_yes,
        left_title=f'CGM > 250, no bolus > 2 U in past 30 min\n(n = {n_no_corr:,} per model)',
        right_title=f'CGM > 250, bolus > 2 U in past 30 min\n(n = {n_with_corr:,} per model)',
        ylabel='RMSE (mg/dL)',
        suptitle='',
        ylim=tuple(args.ylim_correction) if args.ylim_correction is not None else None,
        show_zero_line=False,
        show_legend=show_legend,
        legend_fontsize=args.legend_fontsize,
    )

    # 4) Paired ablation scatter: open marker = control, filled marker = event,
    #    dotted connector = difference, color = feature set, group = architecture.
    meal_count = round(per_model('has_meal'))
    no_meal_count = round(per_model('no_meal'))
    hyper_count = round(per_model('hyper_no_correction'))
    correction_count = round(per_model('hyper_correction'))
    ablation_cohorts = [
        ('Meal',
         'no_meal',
         'has_meal',
         f'Control: no carbs in past 4 h (n = {no_meal_count:,})',
         f'Event: carbs in past 30 min (n = {meal_count:,})'),
        ('Correction bolus',
         'hyper_no_correction',
         'hyper_correction',
         f'Control: CGM > 250, no such bolus (n = {hyper_count:,})',
         f'Event: CGM > 250, bolus > 2 U in past 30 min (n = {correction_count:,})'),
    ]
    ablation_ylabel = (f'RMSE at {horizon_minutes[0]} min (mg/dL)' if len(horizons) == 1
                       else 'RMSE, mean over horizons (mg/dL)')
    # Full page width: panels side by side.
    plot_ablation_scatter(
        output_path=args.output.with_stem(args.output.stem + '_ablation'),
        cohorts=ablation_cohorts,
        summary_dir=args.summary,
        models=models,
        horizons=horizons,
        figsize=tuple(args.figsize_ablation),
        ylim=tuple(args.ylim_ablation) if args.ylim_ablation is not None else None,
        show_legend=show_legend,
        legend_fontsize=args.legend_fontsize,
        layout='row',
        ylabel=ablation_ylabel,
    )
    # Same figure for one text column: panels stacked.
    plot_ablation_scatter(
        output_path=args.output.with_stem(args.output.stem + '_ablation_column'),
        cohorts=ablation_cohorts,
        summary_dir=args.summary,
        models=models,
        horizons=horizons,
        figsize=tuple(args.figsize_ablation_column),
        ylim=tuple(args.ylim_ablation) if args.ylim_ablation is not None else None,
        show_legend=show_legend,
        legend_fontsize=args.legend_fontsize,
        layout='column',
        ylabel=ablation_ylabel,
    )

    return 0


if __name__ == "__main__":
    exit(main())
