"""Input ablation: RMSE by input configuration (main and all-metrics tables), event vs
control RMSE for meals and correction boluses, the RMSE reduction from added inputs by
horizon, and the gain against the number of parameters (needs model_complexity.csv from
paper/compute.py).

    python paper/ablation.py [element ...]
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
from summary_io import add_metrics, aggregate, condition_counts, condition_rmse, load


def ablation_rmse_table(name: str, horizon: int = 30, split: str = 'overall',
                        caption: str | None = None):
    """Column-width table: RMSE per model and input configuration (point values;
    CIs in the supplementary table), plus the relative gain from CGM to all inputs."""
    m = C.metrics_ci()
    m = m[(m['split_type'] == split) & (m['horizon_minutes'] == str(horizon))].set_index('model')
    pr = C.paired()
    body = []
    for fam in C.ABLATION_FAMILIES:
        names = {c: C.model_name(fam, c) for c, _ in C.CONFIGS}
        vals = {n: m.loc[n, 'rmse'] for n in names.values()}
        b = C.bold_set(vals, True, lambda a, bb: C.pair_p(pr, a, bb, 'rmse', split, horizon))
        cells = [C.bold(C.fmt(m.loc[names[c], 'rmse']), names[c] in b) for c, _ in C.CONFIGS]
        r0, r1 = m.loc[names['cgm'], 'rmse'], m.loc[names['insulin-carbs'], 'rmse']
        p = C.pair_p(pr, names['cgm'], names['insulin-carbs'], 'rmse', split, horizon)
        gain = rf'{100 * (r0 - r1) / r0:.1f}\%' + ('' if p < 0.05 else r'$^\dagger$')
        body.append(f'{C.LABEL[fam]} & ' + ' & '.join(cells) + f' & {gain} \\\\')
    caption = caption or (
        f'Input feature ablation at the {horizon}-min horizon on the {C.SPLITS[split]} '
        f'({C.sample_text(m.reset_index())}). Values: RMSE (mg/dL). Gain: relative RMSE reduction from '
        r'CGM only to CGM + insulin + carbs ($^\dagger$: not significant). Bold: lowest RMSE of each '
        'model and every configuration not significantly different from it (paired participant '
        r'bootstrap, Holm-adjusted $p \geq 0.05$). 95\% confidence intervals and the other metrics: '
        r'Table~\ref{tab:supp_ablation_all_metrics_30min}.')
    header = [r'Model & CGM & \shortstack{CGM\\+ carbs} & \shortstack{CGM\\+ insulin} & '
              r'\shortstack{CGM\\+ insulin\\+ carbs} & Gain \\']
    C.write_table_float(name, caption, '@{}lccccc@{}', header, body, wide=False,
                        size=r'\footnotesize', tabcolsep='3pt')


def ablation_all_metrics_table(name: str, horizon: int = 30, split: str = 'overall'):
    """One row per (model, configuration), columns as the performance table."""
    m = C.metrics_ci()
    m = m[(m['split_type'] == split) & (m['horizon_minutes'] == str(horizon))].set_index('model')
    d = C.dts_ci(horizon)
    d = d[d['split_type'] == split].set_index('model')
    pr = C.paired()
    src = {'m': m, 'd': d}
    body = []
    for fi, fam in enumerate(C.ABLATION_FAMILIES):
        if fi:
            body.append(r'\midrule')
        short = {'cgm': 'CGM', 'carbs': '+ carbs', 'insulin': '+ insulin',
                 'insulin-carbs': '+ insulin + carbs'}
        names = [(c, short[c], C.model_name(fam, c)) for c, _ in C.CONFIGS]
        bolds = {}
        for _, s, col, _, _, lower, metric in C.PERF_COLS:
            if lower is not None:
                bolds[col] = C.bold_set({n: src[s].loc[n, col] for *_, n in names}, lower,
                                        lambda a, b: C.pair_p(pr, a, b, metric, split, horizon))
        for i, (c, lab, n) in enumerate(names):
            cells = []
            for _, s, col, lo, hi, lower, _ in C.PERF_COLS:
                r = src[s].loc[n]
                cells.append(C.bold(C.fmt_ci(r[col], r[lo], r[hi]), n in bolds.get(col, ())))
            first = C.LABEL[fam] if i == 0 else ''
            body.append(f'{first} & {lab} & ' + ' & '.join(cells) + r' \\')
    caption = (
        f'Input ablation with every metric at the {horizon}-min horizon on the {C.SPLITS[split]} '
        f'({C.sample_text(m.reset_index())}), with {C.BOOT_TXT}. Inputs: CGM only, or CGM plus '
        'carbohydrates, insulin, or both. '
        'Bold (RMSE, MARD, DTS A, DTS C--E): best configuration of each model and every '
        'configuration not '
        r'significantly different from it (paired participant bootstrap, Holm-adjusted $p \geq 0.05$).')
    header = ['Model & Inputs & ' + ' & '.join(h for h, *_ in C.PERF_COLS) + r' \\']
    C.write_table_float(name, caption, 'll' + 'c' * len(C.PERF_COLS), header, body, wide=True,
                        size=r'\small', tabcolsep='2pt')


# ---- RMSE reduction from added inputs, event vs control (postprandial, correction bolus)
ADDED = [c for c, _ in C.CONFIGS if c != 'cgm']


def _sums(d: pd.DataFrame, key) -> dict:
    """{(model, horizon): (n, sum_se)} as arrays aligned on the participant key."""
    out = {}
    for (m, h), g in d.groupby(['model', 'horizon']):
        g = g.set_index(['dataset', 'user_id']).reindex(key)
        out[m, h] = (g['n'].fillna(0).to_numpy(float), g['sum_se'].fillna(0).to_numpy(float))
    return out


def reductions(condition: str):
    """Point reduction per (family, config, horizon) and the bootstrap CI for all inputs."""
    models = [C.model_name(f, c) for f in C.ABLATION_FAMILIES for c, _ in C.CONFIGS]
    d = load(C.FIG_SUMMARY, 'by_condition', models)
    d = d[d['condition'] == condition]
    parts = d[['dataset', 'user_id']].drop_duplicates().reset_index(drop=True)
    sums = _sums(d, pd.MultiIndex.from_frame(parts))
    w = C.boot_weights(parts)
    point, band = {}, {}
    for fam in C.ABLATION_FAMILIES:
        base = C.model_name(fam, 'cgm')
        for c in ADDED:
            m = C.model_name(fam, c)
            for h in C.HORIZONS:
                (n0, s0), (n1, s1) = sums[base, h], sums[m, h]
                point[fam, c, h] = np.sqrt(s0.sum() / n0.sum()) - np.sqrt(s1.sum() / n1.sum())
                if c == 'insulin-carbs':
                    with np.errstate(invalid='ignore', divide='ignore'):
                        b = np.sqrt((w @ s0) / (w @ n0)) - np.sqrt((w @ s1) / (w @ n1))
                    band[fam, h] = (np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5))
    return point, band, len(parts)


def event_control_figure(name: str, event: str, control: str, event_label: str,
                         control_label: str, caption: str):
    ev, ev_band, ev_parts = reductions(event)
    ct, ct_band, ct_parts = reductions(control)
    models = [C.model_name(f, 'cgm') for f in C.ABLATION_FAMILIES]
    n_ev = condition_counts(C.FIG_SUMMARY, models, event, 5).mean()
    n_ct = condition_counts(C.FIG_SUMMARY, models, control, 5).mean()
    fig, axes = plt.subplots(1, len(C.ABLATION_FAMILIES), figsize=(C.TEXT_WIDTH, 2.1),
                             sharey=True)
    for ax, fam in zip(axes, C.ABLATION_FAMILIES):
        ax.axhline(0, color='0.6', lw=0.6, zorder=0)
        for res, band, ls, filled in ((ev, ev_band, '-', True), (ct, ct_band, '--', False)):
            lo, hi = zip(*[band[fam, h] for h in C.HORIZONS])
            ax.fill_between(C.HORIZONS, lo, hi, color=C.CONFIG_COLORS['insulin-carbs'],
                            alpha=0.13, lw=0, zorder=1)
            for c in ADDED:
                col = C.CONFIG_COLORS[c]
                ax.plot(C.HORIZONS, [res[fam, c, h] for h in C.HORIZONS], color=col, lw=1.0,
                        ls=ls, marker='o', ms=2.2, mfc=col if filled else 'white', mew=0.6,
                        zorder=2)
        ax.set_title(C.LABEL[fam])
        ax.set_xticks([5, 20, 40, 60])
    axes[0].set_ylabel('RMSE reduction vs\nCGM only (mg/dL)')
    fig.supxlabel('Prediction horizon (min)', y=-0.05, fontsize=8, color='0.4')
    labels = dict(C.CONFIGS)
    handles = [Line2D([], [], color=C.CONFIG_COLORS[c], lw=1.2, label=labels[c]) for c in ADDED]
    handles += [Line2D([], [], color='0.4', lw=1.0, marker='o', ms=2.5, label=event_label),
                Line2D([], [], color='0.4', lw=1.0, ls='--', marker='o', ms=2.5, mfc='white',
                       label=control_label),
                Patch(color=C.CONFIG_COLORS['insulin-carbs'], alpha=0.25, lw=0, label='95% CI')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=6,
               handlelength=2.0)
    fig.subplots_adjust(wspace=0.12)
    C.save_figure(fig, name)
    C.write_figure_float(name, caption.format(
        n_event=C.tex_int(n_ev), n_control=C.tex_int(n_ct), p_event=ev_parts,
        p_control=ct_parts,
        ci='Bands: 95\\% confidence interval of the CGM + insulin + carbs reduction (paired '
           'participant-level bootstrap, 1{,}000 resamples).'), wide=True)


# ---- supp_fig_ablation_gain_vs_parameters
FAMILIES = ['ridge', 'lstm', 'gluforecast', 'units']
STEPS = list(range(12))
COHORTS = [('has_meal', 'Postprandial', '#029E73', '^'),
           ('hyper_correction', 'Hyperglycemia with correction bolus', '#CA9161', 'D'),
           ('hyper_no_correction', 'Hyperglycemia without correction bolus', '#D55E00', 's'),
           (None, 'All test predictions', '0.35', 'o')]


def mean_rmse(models, condition):
    if condition is not None:
        return condition_rmse(C.FIG_SUMMARY, models, condition, STEPS).mean(axis=1)
    bp = load(C.FIG_SUMMARY, 'by_participant', models)
    m = add_metrics(aggregate(bp[bp['horizon'] > 0], ['model', 'horizon']))
    return m.groupby('model')['rmse'].mean()


def main_tab_ablation_rmse_30min():
    """Main table: RMSE per model and input configuration at the 30-min horizon, full test set."""
    ablation_rmse_table(
        'main_tab_ablation_rmse_30min',
        caption=r'RMSE (mg/dL) at 30 min by input. Gain: reduction from CGM only to all inputs '
                r'($^\dagger$: not significant). Bold: best input of each model and inputs not '
                r'significantly different from it. CIs: Table~\ref{tab:supp_ablation_all_metrics_30min}.')


def supp_tab_ablation_all_metrics_30min():
    """Supplementary table: input ablation at 30 min with RMSE, MARD, DTS A, B, C-E and 95% CI."""
    ablation_all_metrics_table('supp_tab_ablation_all_metrics_30min')


def main_fig_ablation_perturbation_gaps():
    """Main figure: RMSE gap between event and control samples (meal; correction
    bolus during hyperglycemia) for every ablation model and input configuration
    (figures/plot_meal_correction_combined.py, one-column layout). Uses the
    postprandial and correction-bolus definitions of figures/summarize_results.py."""
    C.run_figure_script('plot_meal_correction_combined.py',
                        ['--output', 'out.png', '--exclude-models', 'zoh', 'le', 'gluformer',
                         '--ablation', 'only', '--figsize-ablation-column', str(C.COLUMN_WIDTH), '4.0'],
                        {'out_ablation_column.png': 'main_fig_ablation_perturbation_gaps'})
    C.write_figure_float('main_fig_ablation_perturbation_gaps', (
        'RMSE (mean over 5--60 min) on event (filled) and control (open) samples. Top: meals; '
        'bottom: correction boluses (definitions: '
        'Figure~\\ref{fig:supp_ablation_perturbation_gaps_30min}). $\\Delta$: '
        'spread across inputs.'))


def supp_fig_ablation_perturbation_gaps_30min():
    """Supplementary figure: main_fig_ablation_perturbation_gaps at the 30-min horizon only instead
    of the mean over the 5-60 min horizons (figures/plot_meal_correction_combined.py with
    --horizons 30 30, one-column layout)."""
    C.run_figure_script('plot_meal_correction_combined.py',
                        ['--output', 'out.png', '--exclude-models', 'zoh', 'le', 'gluformer',
                         '--ablation', 'only', '--horizons', '30', '30',
                         '--figsize-ablation-column', str(C.COLUMN_WIDTH), '4.0'],
                        {'out_ablation_column.png': 'supp_fig_ablation_perturbation_gaps_30min'})
    C.write_figure_float('supp_fig_ablation_perturbation_gaps_30min', (
        'As Figure~\\ref{fig:main_ablation_perturbation_gaps}, at the 30-min horizon only instead of '
        'the mean over the 5--60 min horizons: RMSE of each ablation model and input configuration '
        'on event samples (filled) and control samples (open), full test set. Top: meal, with the '
        f'{C.POSTPRANDIAL_DEF}. Bottom: {C.CORRECTION_DEF}. Dotted lines: event minus control gap; '
        '$\\Delta$: spread between the best and worst input configuration. $n$: predictions per '
        'model at the 30-min horizon.'))


def supp_fig_postprandial_rmse_by_horizon():
    """Supplementary figure: RMSE reduction from adding carbohydrates, insulin or both to CGM,
    on postprandial vs control samples, per ablation model and horizon."""
    event_control_figure(
        'supp_fig_postprandial_rmse_by_horizon', 'has_meal', 'no_meal',
        'Meal in past 30 min', 'No meal in past 4 h',
        'RMSE reduction from adding carbohydrates, insulin or both to CGM (RMSE of the CGM-only '
        'version minus RMSE of the version with more inputs; positive: the inputs help) for each '
        'ablation model at every horizon, on postprandial samples (solid) and control samples '
        '(dashed), full test set. Definitions: ' + C.POSTPRANDIAL_DEF + '. About {n_event} '
        'postprandial predictions ({p_event} participants) and {n_control} control predictions '
        '({p_control} participants) per model at the 30-min horizon. {ci}')


def supp_fig_correction_bolus_rmse_by_horizon():
    """Supplementary figure: RMSE reduction from adding carbohydrates, insulin or both to CGM,
    on hyperglycemic samples with vs without a recent correction bolus, per ablation model and
    horizon."""
    event_control_figure(
        'supp_fig_correction_bolus_rmse_by_horizon', 'hyper_correction', 'hyper_no_correction',
        'Correction bolus', 'No correction bolus',
        'RMSE reduction from adding carbohydrates, insulin or both to CGM (RMSE of the CGM-only '
        'version minus RMSE of the version with more inputs; positive: the inputs help) for each '
        'ablation model at every horizon, on hyperglycemic samples with a recent correction bolus '
        '(solid) and without one (dashed), full test set. Definitions: ' + C.CORRECTION_DEF
        + '. About {n_event} samples with ({p_event} participants) and {n_control} without '
        '({p_control} participants) a correction bolus per model at the 30-min horizon. {ci}')


def supp_fig_ablation_gain_vs_parameters():
    """Supplementary figure: RMSE gain from adding insulin and carbohydrates as a
    function of the number of parameters of each model.

    Gain = RMSE(CGM only) - RMSE(CGM + insulin + carbs), RMSE averaged over the
    5-60 min horizons as in main_fig_ablation_perturbation_gaps, for every test
    prediction and for the event cohorts of that figure. Parameter counts from
    paper/output/model_complexity.csv (paper/compute.py supp_tab_model_complexity, versions
    with every input). LightGBM has no parameter count and is left out. Lines:
    least-squares fit of the gain on log10(parameters), R^2 in the legend."""
    cx = pd.read_csv(C.OUTPUT / 'model_complexity.csv').set_index('model')
    params = np.array([cx.loc[f, 'params'] for f in FAMILIES], float)
    models = [C.model_name(f, c) for f in FAMILIES for c in ('cgm', 'insulin-carbs')]
    fig, ax = plt.subplots(figsize=(C.COLUMN_WIDTH, 2.7))
    xs = np.log10(params)
    rows = []
    for cond, lab, col, mk in COHORTS:
        r = mean_rmse(models, cond)
        gain = np.array([r[C.model_name(f, 'cgm')] - r[C.model_name(f, 'insulin-carbs')]
                         for f in FAMILIES])
        b, a = np.polyfit(xs, gain, 1)
        pred = a + b * xs
        r2 = 1 - ((gain - pred) ** 2).sum() / ((gain - gain.mean()) ** 2).sum()
        xx = np.linspace(xs.min() - 0.2, xs.max() + 0.2, 50)
        ax.plot(10 ** xx, a + b * xx, color=col, lw=0.8, ls='--')
        ax.scatter(params, gain, color=col, marker=mk, s=16, zorder=3, lw=0,
                   label=f'{lab} ($R^2$ = {r2:.2f})')
        rows += [{'cohort': lab, 'model': f, 'params': p, 'gain': g, 'r2': r2}
                 for f, p, g in zip(FAMILIES, params, gain)]
    pd.DataFrame(rows).to_csv(C.OUTPUT / 'ablation_gain_vs_parameters.csv', index=False)
    top = pd.DataFrame(rows).groupby('model')['gain'].max()
    for f, p in zip(FAMILIES, params):
        ax.annotate(C.LABEL[f], (p, top[f]), textcoords='offset points', xytext=(0, 5),
                    ha='center', fontsize=7, color='0.25')
    ax.set_xscale('log')
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    ax.set_xlabel('Parameters (log scale)')
    ax.set_ylabel('RMSE gain with insulin\nand carbohydrates (mg/dL)')
    ax.axhline(0, color='0.7', lw=0.5, zorder=0)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.55, 0.0),
               ncol=1)
    C.save_figure(fig, 'supp_fig_ablation_gain_vs_parameters')
    C.write_figure_float('supp_fig_ablation_gain_vs_parameters', (
        'RMSE gain from adding insulin and carbohydrates (RMSE with CGM only minus RMSE with CGM, '
        'insulin and carbohydrates; RMSE averaged over the 5--60 min horizons) against the number of '
        'parameters of each model (Table~\\ref{tab:supp_model_complexity}), full test set. Cohorts as '
        f'in Figure~\\ref{{fig:main_ablation_perturbation_gaps}}: {C.POSTPRANDIAL_DEF}; '
        f'{C.CORRECTION_DEF}. Dashed lines: least-squares fit on log$_{{10}}$(parameters) over the '
        'four models, so $R^2$ is only indicative. LightGBM, a tree ensemble, has no parameter count '
        'and is not shown.'))


ELEMENTS = [main_tab_ablation_rmse_30min,
            supp_tab_ablation_all_metrics_30min,
            main_fig_ablation_perturbation_gaps,
            supp_fig_ablation_perturbation_gaps_30min,
            supp_fig_postprandial_rmse_by_horizon,
            supp_fig_correction_bolus_rmse_by_horizon,
            supp_fig_ablation_gain_vs_parameters]


if __name__ == '__main__':
    C.run(ELEMENTS)
