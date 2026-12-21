"""Forecast accuracy: the paper's performance tables (30 and 60 min, every horizon on the
full, novel- and known-participant test sets), RMSE and signed error by horizon and by
reference CGM, and the DTS error grid of the best model.

    python paper/accuracy.py [element ...]
"""
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import common as C
from summary_io import aggregate, load


def performance_table(name: str, horizon: int, split: str = 'overall', caption: str | None = None):
    m = C.metrics_ci()
    m = m[(m['split_type'] == split) & (m['horizon_minutes'] == str(horizon))].set_index('model')
    d = C.dts_ci(horizon)
    d = d[d['split_type'] == split].set_index('model')
    pr = C.paired()
    src = {'m': m, 'd': d}
    rows = [(k, C.MAIN_NAME[k]) for k, _, _ in C.MODELS]
    bolds = {}
    for _, s, col, _, _, lower, metric in C.PERF_COLS:
        if lower is None:
            continue
        vals = {n: src[s].loc[n, col] for _, n in rows}
        bolds[col] = C.bold_set(vals, lower, lambda a, b: C.pair_p(pr, a, b, metric, split, horizon))
    body = []
    for i, (k, n) in enumerate(rows):
        if k in C.BASELINES and not rows[i - 1][0] in C.BASELINES:
            body.append(r'\midrule')
        cells = []
        for _, s, col, lo, hi, lower, _ in C.PERF_COLS:
            r = src[s].loc[n]
            cells.append(C.bold(C.fmt_ci(r[col], r[lo], r[hi]), n in bolds.get(col, ())))
        body.append(f'{C.LABEL[k]} & ' + ' & '.join(cells) + r' \\')
    caption = caption or (
        f'Forecast accuracy of every model at the {horizon}-min horizon on the {C.SPLITS[split]} '
        f'({C.sample_text(m)}), with {C.BOOT_TXT}. Learned models use CGM, insulin and carbohydrates '
        '(Gluformer: CGM only); ZOH (zero-order hold) and LE (linear extrapolation) are baselines. '
        'DTS A--E: share of predictions in each zone of the Diabetes Technology Society error grid. '
        + C.BOLD_TXT.replace('Bold:', 'Bold (RMSE, MARD, DTS A, DTS C--E):'))
    header = ['Model & ' + ' & '.join(h for h, *_ in C.PERF_COLS) + r' \\']
    C.write_table_float(name, caption, 'l' + 'c' * len(C.PERF_COLS), header, body,
                        wide=True, size=r'\footnotesize', tabcolsep='4pt')


def all_horizons_table(name: str, split: str):
    """RMSE, MARD and DTS A per model and horizon, point values, bold = best + ties."""
    m = C.metrics_ci()
    m = m[m['split_type'] == split]
    pr = C.paired()
    prs = pr[pr['split_type'] == split]
    # DTS A point values per model and horizon from the paired file
    dts = {}
    for _, r in prs.iterrows():
        dts[r['model_a'], r['horizon_minutes']] = r['dts_a_a']
        dts[r['model_b'], r['horizon_minutes']] = r['dts_a_b']
    names = [(k, C.MAIN_NAME[k]) for k, _, _ in C.MODELS]
    blocks = [('RMSE (mg/dL)', 'rmse', True), (r'MARD (\%)', 'mard', True),
              (r'DTS A (\%)', 'dts_a', False)]
    nh = len(C.HORIZONS)
    header = [r' & \multicolumn{%d}{c}{Prediction horizon (min)} \\' % nh,
              r'\cmidrule(lr){2-%d}' % (nh + 1),
              'Model & ' + ' & '.join(str(h) for h in C.HORIZONS) + r' \\']
    body = []
    for bi, (title, metric, lower) in enumerate(blocks):
        if bi:
            body.append(r'\midrule')
        body += [rf'\multicolumn{{{nh + 1}}}{{l}}{{\textit{{{title}}}}} \\']
        table = {}
        for h in C.HORIZONS:
            for k, n in names:
                if metric == 'dts_a':
                    table[k, h] = dts.get((n, str(h)))
                else:
                    r = m[(m['model'] == n) & (m['horizon_minutes'] == str(h))]
                    table[k, h] = float(r[metric].iloc[0]) if len(r) else None
        bold_h = {h: C.bold_set({n: table[k, h] for k, n in names}, lower,
                                lambda a, b, h=h: C.pair_p(pr, a, b, metric, split, h),
                                decimals=1)
                  for h in C.HORIZONS}
        for k, n in names:
            d = 1
            cells = [C.bold(C.fmt(table[k, h], d), n in bold_h[h]) for h in C.HORIZONS]
            body.append(f'{C.LABEL[k]} & ' + ' & '.join(cells) + r' \\')
    m30 = m[m['horizon_minutes'] == '30']
    caption = (
        f'RMSE, MARD and DTS zone A share of every model at every prediction horizon on the '
        f'{C.SPLITS[split]} ({C.sample_text(m30)}; point estimates). Learned models use CGM, insulin '
        'and carbohydrates (Gluformer: CGM only); ZOH and LE are baselines. Bold: best value of '
        'each horizon and every value not significantly different from it (paired participant '
        r'bootstrap, 10{,}000 resamples, Holm-adjusted $p \geq 0.05$).')
    C.write_table_float(name, caption, 'l' + 'r' * nh, header, body, wide=True,
                        size=r'\footnotesize', tabcolsep='4pt')


# ---- supp_fig_signed_error_vs_reference_cgm_30_60min
REF_HORIZONS = [30, 60]
BG_MIN, BG_MAX, N_BINS, MIN_COUNT = 39.0, 350.0, 31, 10
HYPO, HYPER = 70.0, 180.0


def binned(d):
    """Bin centers, mean signed error, its SE and counts, for one model and horizon."""
    bins = np.linspace(BG_MIN, BG_MAX, N_BINS + 1)
    lab = d['label_bin'].to_numpy(float) + 0.5
    d = d[(lab >= BG_MIN) & (lab < BG_MAX)]          # references outside 39-350 mg/dL left out
    b = np.clip(np.digitize(d['label_bin'].to_numpy(float) + 0.5, bins) - 1, 0, N_BINS - 1)
    a = d.assign(bin=b).groupby('bin')[['n', 'sum_err', 'sum_se']].sum()
    a = a.reindex(range(N_BINS), fill_value=0)
    n = a['n'].to_numpy(float)
    ok = n >= MIN_COUNT
    mean = np.where(ok, a['sum_err'] / np.maximum(n, 1), np.nan)
    var = np.clip(a['sum_se'] / np.maximum(n, 1) - mean ** 2, 0, None)
    se = np.sqrt(var / np.maximum(n, 1))
    centers = (bins[:-1] + bins[1:]) / 2
    return centers[ok], mean[ok], se[ok], n, bins


# ---- supp_tab_rmse_by_reference_cgm_horizon
RANGES = [(r'$<$ 54 mg/dL (level 2 hypoglycemia)', 0, 54),
          (r'54--69 mg/dL (level 1 hypoglycemia)', 54, 70),
          (r'70--180 mg/dL (in range)', 70, 181),
          (r'181--250 mg/dL (level 1 hyperglycemia)', 181, 251),
          (r'$>$ 250 mg/dL (level 2 hyperglycemia)', 251, 10_000)]


def main_tab_performance_30min():
    """Main table: forecast accuracy of every model at the 30-min horizon, full test set."""
    performance_table(
        'main_tab_performance_30min', 30,
        caption=r'Forecast accuracy at 30 min (mean [95\% CI]). DTS A--E: share of predictions per '
                r'DTS error-grid zone. Bold: best value and values not significantly different '
                r'from it.')


def supp_tab_performance_60min():
    """Supplementary table: same layout as main_tab_performance_30min, at 60 min."""
    performance_table('supp_tab_performance_60min', 60)


def supp_tab_performance_all_horizons():
    """Supplementary table: full test set, every model and horizon, RMSE, MARD, DTS A."""
    all_horizons_table('supp_tab_performance_all_horizons', 'overall')


def supp_tab_performance_all_horizons_known():
    """Supplementary table: known-participant test set, every model and horizon."""
    all_horizons_table('supp_tab_performance_all_horizons_known', 'known_patients')


def supp_tab_performance_all_horizons_novel():
    """Supplementary table: novel-participant test set, every model and horizon."""
    all_horizons_table('supp_tab_performance_all_horizons_novel', 'new_patients')


def main_fig_dts_grid_best_30min():
    """Main figure: DTS error grid of the best model at 30 min (2,000 random test
    predictions), with the share of all test predictions in each zone A to E.
    Drawn by figures/plot_dts_rmse_column.py (best = lowest 30-min RMSE)."""
    C.run_figure_script('plot_dts_rmse_column.py',
                        ['--output', 'unused.png', '--grid-output', 'grid.png', '--ablation', 'exclude',
                         '--grid-figsize', str(C.COLUMN_WIDTH), '2.4'],
                        {'grid.png': 'main_fig_dts_grid_best_30min'})
    C.write_figure_float('main_fig_dts_grid_best_30min', (
        'DTS error grid of the best model (LSTM, all inputs) at 30 min. Points: 2{,}000 random '
        'predictions; right: share of all predictions per zone.'))


def main_fig_rmse_vs_reference_cgm_30min():
    """Main figure: RMSE as a function of the reference CGM at 30 min, every model,
    with the distribution of reference CGM values underneath
    (figures/plot_rmse_by_bg.py)."""
    C.run_figure_script('plot_rmse_by_bg.py',
                        ['--panel', '30', '--output', 'out.png', '--bg-max', '350', '--n-bins', '31',
                         '--figsize', str(C.COLUMN_WIDTH), '2.9', '--legend', 'below', '--compact',
                         '--ablation', 'exclude'],
                        {'out.png': 'main_fig_rmse_vs_reference_cgm_30min'})
    C.write_figure_float('main_fig_rmse_vs_reference_cgm_30min', (
        'RMSE at 30 min by reference CGM (10 mg/dL bins), with 95\\% CIs. Shaded: hypo- and '
        'hyperglycemic ranges. Bottom: predictions per bin.'))


def supp_fig_rmse_vs_reference_cgm_30_60min():
    """Supplementary figure: RMSE as a function of the reference CGM at 30 and
    60 min side by side, with the distribution of reference CGM values underneath
    (figures/plot_rmse_by_bg.py)."""
    C.run_figure_script('plot_rmse_by_bg.py',
                        ['--panel', '30', '60', '--output', 'out.png', '--bg-max', '350',
                         '--n-bins', '31', '--figsize', str(C.TEXT_WIDTH), '3.0',
                         '--ablation', 'exclude'],
                        {'out.png': 'supp_fig_rmse_vs_reference_cgm_30_60min'})
    C.write_figure_float('supp_fig_rmse_vs_reference_cgm_30_60min', (
        'RMSE as a function of the reference CGM value at the 30-min (left) and 60-min (right) '
        'horizons (10 mg/dL bins, 39--350 mg/dL), full test set (217 participants, about 737{,}600 '
        'predictions per model and horizon). Bands: 95\\% confidence interval of each bin. Shaded: '
        'hypoglycemia ($<$ 70 mg/dL) and hyperglycemia ($>$ 180 mg/dL). Bottom: number of test '
        'predictions per bin. Learned models use CGM, insulin and carbohydrates (Gluformer: CGM '
        'only); ZOH and LE are baselines.'), wide=True)


def main_fig_rmse_by_horizon():
    """Main figure: RMSE of every model at every horizon, 5 to 60 min.

    Full test set, learned models with every input they support. The inset
    magnifies the 45-60 min range where the learned models are close."""
    m = C.metrics_ci()
    m = m[(m['split_type'] == 'overall') & (m['horizon_minutes'] != 'overall')].copy()
    m['h'] = m['horizon_minutes'].astype(int)
    fig, ax = plt.subplots(figsize=(C.COLUMN_WIDTH, 2.2))
    ins = inset_axes(ax, width='38%', height='42%', loc='upper left',
                     bbox_to_anchor=(0.09, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0.3)
    for k, lab, n in C.MODELS:
        d = m[m['model'] == n].sort_values('h')
        kw = dict(color=C.color(k), marker=C.marker(k), markersize=3.2, lw=1.0,
                  markeredgecolor='white', markeredgewidth=0.3)
        if k in C.BASELINES:
            # baselines are labelled at the end of their line, outside the legend
            ax.plot(d['h'], d['rmse'], **kw)
            ax.annotate(lab, (d['h'].iloc[-1], d['rmse'].iloc[-1]), xytext=(4, 0),
                        textcoords='offset points', va='center', color=C.color(k), fontsize=7)
        else:
            ax.plot(d['h'], d['rmse'], label=lab, **kw)
            ins.plot(d['h'], d['rmse'], **kw)
    ax.set_xticks(C.HORIZONS[1::2])
    ax.set_xlim(2.5, 67)
    ax.set_ylim(0, None)
    ax.set_xlabel('Prediction horizon (min)')
    ax.set_ylabel('RMSE (mg/dL)')
    # legend in the empty lower-right corner (the errors rise with the horizon)
    ax.legend(loc='lower right', ncol=2, handlelength=1.4, columnspacing=0.6, labelspacing=0.2,
              borderaxespad=0.1, handletextpad=0.4, frameon=False, fontsize=7)
    ins.set_xlim(43, 62)
    ins.set_ylim(26.5, 36)
    ins.set_xticks([45, 50, 55, 60])
    ins.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ins.spines[s].set_visible(True)
    C.save_figure(fig, 'main_fig_rmse_by_horizon')
    C.write_figure_float('main_fig_rmse_by_horizon', (
        'RMSE by prediction horizon. Inset: learned models at 45--60 min. Values: '
        'Table~\\ref{tab:supp_performance_all_horizons}.'))


def supp_fig_signed_error_by_horizon():
    """Supplementary figure: signed error (prediction - reference) per model and
    horizon, replacing the former ridge plot.

    Mean signed error (bias), exact from the per-participant sums, with a 95%
    participant-level bootstrap CI (1,000 resamples). (The median panel was dropped:
    on a 1 mg/dL histogram it moved in steps and was not readable.)"""
    names = [n for _, _, n in C.MODELS]
    bp = load(C.FIG_SUMMARY, 'by_participant', names)
    bp = bp[bp['horizon'] > 0]
    rng = np.random.default_rng(0)
    parts = bp[['dataset', 'user_id']].drop_duplicates()
    n_p = len(parts)
    w = rng.multinomial(n_p, np.full(n_p, 1 / n_p), size=1000).astype(float)
    pid = {p: i for i, p in enumerate(map(tuple, parts.to_numpy()))}

    fig, ax1 = plt.subplots(figsize=(C.COLUMN_WIDTH, 2.4))
    ax1.axhline(0, color='0.6', lw=0.6, zorder=0)
    for k, lab, name in C.MODELS:
        kw = dict(color=C.color(k), marker=C.marker(k), ms=3, lw=1.0,
                  markeredgecolor='white', markeredgewidth=0.3)
        means, lo, hi = [], [], []
        for h in C.HORIZONS:
            d = bp[(bp['model'] == name) & (bp['horizon'] == h)]
            idx = np.array([pid[t] for t in zip(d['dataset'], d['user_id'])])
            s_err = np.zeros(n_p)
            s_n = np.zeros(n_p)
            s_err[idx] = d['sum_err'].to_numpy()
            s_n[idx] = d['n'].to_numpy()
            means.append(s_err.sum() / s_n.sum())
            b = (w @ s_err) / (w @ s_n)
            lo.append(np.percentile(b, 2.5))
            hi.append(np.percentile(b, 97.5))
        ax1.fill_between(C.HORIZONS, lo, hi, color=C.color(k), alpha=0.12, lw=0)
        ax1.plot(C.HORIZONS, means, label=lab, **kw)
    ax1.set_ylabel('Mean signed error\n(bias, mg/dL)')
    ax1.set_xlabel('Prediction horizon (min)')
    ax1.set_xticks(C.HORIZONS)
    fig.legend(*ax1.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.55, 0.0),
               ncol=4, handlelength=1.8)
    C.save_figure(fig, 'supp_fig_signed_error_by_horizon')
    C.write_figure_float('supp_fig_signed_error_by_horizon', (
        'Signed error (prediction minus reference CGM) of every model at every horizon on the full '
        'test set (217 participants, about 737{,}600 predictions per model and horizon); negative '
        'values: under-prediction on average. Bands: 95\\% participant-level bootstrap confidence '
        'intervals (1{,}000 resamples). Learned models use CGM, insulin and '
        'carbohydrates (Gluformer: CGM only).'))


def supp_fig_signed_error_vs_reference_cgm_30_60min():
    """Supplementary figure: mean signed error (prediction - reference CGM) as a function of the
    reference CGM at 30 and 60 min, with the distribution of reference CGM values underneath.

    Same bins, horizons and layout as supp_fig_rmse_vs_reference_cgm_30_60min (figures/
    plot_rmse_by_bg.py: 31 bins from 39 to 350 mg/dL, each 1 mg/dL label bin assigned by its
    midpoint, bins with fewer than 10 predictions left out; references outside 39-350 mg/dL
    are left out instead of going to the edge bins). Mean and its 95% CI per bin from the
    sums of the figure summary (by_glucose: n, sum_err, sum_se): SE = SD / sqrt(n), with
    SD^2 = sum_se / n - mean^2."""
    names = [n for _, _, n in C.MODELS]
    g = load(C.FIG_SUMMARY, 'by_glucose', names)
    assert 'sum_err' in g.columns, 'rerun figures/summarize_results.py (by_glucose sum_err)'
    fig, axes = plt.subplots(2, len(REF_HORIZONS), figsize=(C.TEXT_WIDTH, 3.2), sharex=True,
                             sharey='row', gridspec_kw={'height_ratios': [3.2, 1],
                                                        'hspace': 0.08, 'wspace': 0.08})
    for j, h in enumerate(REF_HORIZONS):
        ax, ax_n = axes[0, j], axes[1, j]
        gh = aggregate(g[g['horizon'] == h], ['model', 'label_bin'])
        for k, lab, name in C.MODELS:
            x, m, se, _, _ = binned(gh[gh['model'] == name])
            ax.plot(x, m, color=C.color(k), marker=C.marker(k), markevery=(0, 5), ms=3, lw=1.0,
                    markeredgecolor='white', markeredgewidth=0.3, label=lab)
            ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=C.color(k), alpha=0.15, lw=0)
        _, _, _, n, bins = binned(gh[gh['model'] == names[0]])
        ax.axhline(0, color='0.35', lw=0.6, zorder=1)
        for a in (ax, ax_n):
            a.axvspan(BG_MIN, HYPO, color='0.9', zorder=0, lw=0)
            a.axvspan(HYPER, BG_MAX, color='0.95', zorder=0, lw=0)
        ax.grid(True, axis='y', color='0.8', lw=0.4)
        ax.text(0.97, 0.95, f'{h}-min horizon', transform=ax.transAxes, ha='right', va='top')
        ax.text(0.02, 1.02, 'ab'[j], transform=ax.transAxes, fontweight='bold', va='bottom')
        if j == 0:
            ax.set_ylabel('Mean signed error (mg/dL)\nprediction $-$ reference')
            ax.text((BG_MIN + HYPO) / 2, 0.03, 'hypo', transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', color='0.45', fontsize=7)
            ax.text(HYPER + 4, 0.03, 'hyper', transform=ax.get_xaxis_transform(),
                    ha='left', va='bottom', color='0.45', fontsize=7)
        ax_n.bar((bins[:-1] + bins[1:]) / 2, n / 1e3, width=np.diff(bins) * 0.9, color='0.6', lw=0)
        ax_n.set_xlabel('Reference CGM (mg/dL)')
        ax_n.set_xlim(BG_MIN, BG_MAX)
        ax_n.set_xticks([50, 100, 150, 200, 250, 300, 350])
        if j == 0:
            ax_n.set_ylabel('Windows\n(×1000)')
    fig.align_ylabels(axes[:, 0])
    fig.subplots_adjust(right=0.84)
    axes[0, -1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), handlelength=1.8,
                       frameon=False)
    C.save_figure(fig, 'supp_fig_signed_error_vs_reference_cgm_30_60min')
    C.write_figure_float('supp_fig_signed_error_vs_reference_cgm_30_60min', (
        'Mean signed error (prediction minus reference CGM) as a function of the reference CGM '
        'value at the (a) 30-min and (b) 60-min horizons (10 mg/dL bins, 39--350 mg/dL), full '
        'test set (217 participants, about 737{,}600 predictions per model and horizon); same bins '
        'as Figure~\\ref{fig:supp_rmse_vs_reference_cgm_30_60min}. Positive: the forecast is above '
        'the reference. Bands: 95\\% confidence interval of each bin. Shaded: hypoglycemia ($<$ 70 '
        'mg/dL) and hyperglycemia ($>$ 180 mg/dL). Bottom: number of test predictions per bin. '
        'Learned models use CGM, insulin and carbohydrates (Gluformer: CGM only); ZOH and LE are '
        'baselines.'), wide=True)


def supp_tab_rmse_by_reference_cgm_horizon():
    """Supplementary table (replaces the former RMSE heatmap): RMSE per model by
    reference-glucose range and horizon, full test set, from the figure summary
    (exact: sums of squared errors per 1 mg/dL reference bin)."""
    element = 'supp_tab_rmse_by_reference_cgm_horizon'
    names = [n for _, _, n in C.MODELS]
    g = load(C.FIG_SUMMARY, 'by_glucose', names)
    g = g.groupby(['model', 'horizon', 'label_bin'], observed=True)[['n', 'sum_se']].sum().reset_index()
    nh = len(C.HORIZONS)
    body, shares = [], []
    total = g[(g['model'] == names[0]) & (g['horizon'] == 30)]['n'].sum()
    for bi, (lab, lo, hi) in enumerate(RANGES):
        r = g[(g['label_bin'] >= lo) & (g['label_bin'] < hi)]
        agg = r.groupby(['model', 'horizon'])[['n', 'sum_se']].sum()
        n30 = agg.loc[(names[0], 30), 'n']
        shares.append(100 * n30 / total)
        if bi:
            body.append(r'\midrule')
        body.append(rf'\multicolumn{{{nh + 1}}}{{l}}{{\textit{{{lab}; '
                    rf'{shares[-1]:.1f}\% of predictions}}}} \\')
        for k, label, n in C.MODELS:
            vals = [np.sqrt(agg.loc[(n, h), 'sum_se'] / agg.loc[(n, h), 'n']) for h in C.HORIZONS]
            body.append(f'{label} & ' + ' & '.join(f'{v:.1f}' for v in vals) + r' \\')
    header = [r' & \multicolumn{%d}{c}{Prediction horizon (min)} \\' % nh,
              r'\cmidrule(lr){2-%d}' % (nh + 1),
              'Model & ' + ' & '.join(str(h) for h in C.HORIZONS) + r' \\']
    caption = (
        'RMSE (mg/dL) of every model by range of the reference (measured) CGM value and prediction '
        'horizon, full test set (217 participants, about 737{,}600 predictions per model and '
        'horizon; share of the 30-min predictions in each range given in the block titles). Point '
        'estimates. Learned models use CGM, insulin and carbohydrates (Gluformer: CGM only); ZOH '
        'and LE are baselines.')
    C.write_table_float(element, caption, 'l' + 'r' * nh, header, body, wide=True,
                        size=r'\footnotesize', tabcolsep='4pt')


ELEMENTS = [main_tab_performance_30min,
            supp_tab_performance_60min,
            supp_tab_performance_all_horizons,
            supp_tab_performance_all_horizons_known,
            supp_tab_performance_all_horizons_novel,
            main_fig_dts_grid_best_30min,
            main_fig_rmse_vs_reference_cgm_30min,
            supp_fig_rmse_vs_reference_cgm_30_60min,
            main_fig_rmse_by_horizon,
            supp_fig_signed_error_by_horizon,
            supp_fig_signed_error_vs_reference_cgm_30_60min,
            supp_tab_rmse_by_reference_cgm_horizon]


if __name__ == '__main__':
    C.run(ELEMENTS)
