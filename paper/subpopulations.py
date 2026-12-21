"""Accuracy by participant subgroup at the 30-min horizon (age, BMI, sex, age within one
dataset) and novel vs known participants, with participant bootstrap CIs.

    python paper/subpopulations.py [element ...]
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from summary_io import load


HORIZON = 30
N_BOOT = 1000
LB_TO_KG, FT_TO_CM = 0.45359237, 30.48
# (column, axis label, bin edges, bin labels)
AGE_BINS = ('age', 'Age (years)', [0, 7, 13, 18, 26, 41, 61, 200],
            ['2–6', '7–12', '13–17', '18–25', '26–40', '41–60', '61+'])
WEIGHT_BINS = ('weight_kg', 'Weight (kg)', [0, 30, 50, 70, 90, 110, 500],
               ['<30', '30–49', '50–69', '70–89', '90–109', '110+'])
HEIGHT_BINS = ('height_cm', 'Height (cm)', [0, 120, 150, 165, 180, 300],
               ['<120', '120–149', '150–164', '165–179', '180+'])


def participant_table(horizon: int = HORIZON, models=None) -> pd.DataFrame:
    """One row per (model, participant): n and sum of squared errors at the
    horizon, with demographics (weight in kg, height in cm)."""
    models = models or [n for _, _, n in C.MODELS]
    bp = load(C.FIG_SUMMARY, 'by_participant', models)
    bp = bp[bp['horizon'] == horizon][['model', 'dataset', 'user_id', 'n', 'sum_se']]
    p = load(C.FIG_SUMMARY, 'participants')
    p = p.assign(weight_kg=p['weight'] * LB_TO_KG, height_cm=p['height'] * FT_TO_CM)
    p['bmi'] = p['weight_kg'] / (p['height_cm'] / 100) ** 2
    return bp.merge(p, on=['dataset', 'user_id'], how='left')


def known_participants() -> pd.DataFrame:
    """(dataset, user_id, known) for every test participant, from the test parquet, with
    the participant matching of results_eval.py (known = some data in training)."""
    d = pd.read_parquet(C.TEST_DATA, columns=['id', 'source_file', 'subject_split_across_traintest'])
    d = d.groupby(['source_file', 'id'], observed=True)['subject_split_across_traintest'].any()
    d = d.reset_index()

    def norm(x):
        return int(x) if isinstance(x, (int, float)) else int(re.findall(r'\d+', str(x))[-1])
    return pd.DataFrame({'dataset': d['source_file'].astype(str), 'user_id': d['id'].map(norm),
                         'known': d['subject_split_across_traintest'].astype(bool)})


def group_rmse(df: pd.DataFrame, group_col: str, seed: int = 0) -> pd.DataFrame:
    """Pooled RMSE per (model, group) with a 95% participant bootstrap CI
    (participants resampled within each group, same resamples for every model)."""
    rows = []
    rng = np.random.default_rng(seed)
    for g, gd in df.dropna(subset=[group_col]).groupby(group_col, observed=True):
        parts = gd[['dataset', 'user_id']].drop_duplicates()
        n_p = len(parts)
        w = rng.multinomial(n_p, np.full(n_p, 1 / n_p), size=N_BOOT).astype(float)
        key = pd.MultiIndex.from_frame(parts)
        est = {}
        for m, md in gd.groupby('model'):
            md = md.set_index(['dataset', 'user_id']).reindex(key)
            n, se = md['n'].fillna(0).to_numpy(float), md['sum_se'].fillna(0).to_numpy(float)
            est[m] = (np.sqrt(se.sum() / n.sum()), np.sqrt((w @ se) / (w @ n)))
        for m, (r, b) in est.items():
            rows.append({'model': m, 'group': g, 'participants': n_p, 'rmse': r,
                         'lo': np.percentile(b, 2.5), 'hi': np.percentile(b, 97.5)})
    return pd.DataFrame(rows)


def group_diff(df: pd.DataFrame, group_col: str, a: str, b: str, seed: int = 0) -> pd.DataFrame:
    """RMSE of group a minus RMSE of group b per model, in mg/dL and in % of group b, with a 95%
    bootstrap CI (participants resampled independently within each group, same resamples for
    every model) and the share of resamples above zero."""
    rng = np.random.default_rng(seed)
    boot, point = {}, {}
    for g in (a, b):
        gd = df[df[group_col] == g]
        parts = gd[['dataset', 'user_id']].drop_duplicates()
        n_p = len(parts)
        w = rng.multinomial(n_p, np.full(n_p, 1 / n_p), size=N_BOOT).astype(float)
        key = pd.MultiIndex.from_frame(parts)
        for m, md in gd.groupby('model'):
            md = md.set_index(['dataset', 'user_id']).reindex(key)
            n, se = md['n'].fillna(0).to_numpy(float), md['sum_se'].fillna(0).to_numpy(float)
            point[m, g] = np.sqrt(se.sum() / n.sum())
            boot[m, g] = np.sqrt((w @ se) / (w @ n))
    rows = []
    for m in sorted({m for m, _ in point}):
        d, db = point[m, a] - point[m, b], boot[m, a] - boot[m, b]
        r, rb = 100 * d / point[m, b], 100 * db / boot[m, b]
        rows.append({'model': m, 'diff': d, 'lo': np.percentile(db, 2.5),
                     'hi': np.percentile(db, 97.5), 'pct': r, 'pct_lo': np.percentile(rb, 2.5),
                     'pct_hi': np.percentile(rb, 97.5), 'p_above': float((db > 0).mean())})
    return pd.DataFrame(rows)


def binned(df: pd.DataFrame, spec) -> pd.DataFrame:
    col, _, edges, labels = spec
    out = df.copy()
    out['bin'] = pd.cut(out[col], edges, right=False, labels=labels)
    return out


def dot_panel(ax, res: pd.DataFrame, groups: list, keys=None, width: float = 0.7,
              two_lines: bool = False):
    """Model dots with CI bars at categorical x positions, models side by side."""
    keys = keys or [k for k, _, _ in C.MODELS]
    names = {k: C.MAIN_NAME[k] for k in keys}
    step = width / len(keys)
    for i, k in enumerate(keys):
        d = res[res['model'] == names[k]].set_index('group').reindex(groups)
        x = np.arange(len(groups)) + (i - (len(keys) - 1) / 2) * step
        ax.errorbar(x, d['rmse'], yerr=[d['rmse'] - d['lo'], d['hi'] - d['rmse']], fmt=C.marker(k),
                    color=C.color(k), ms=2.8, elinewidth=0.6, capsize=0, label=C.LABEL[k],
                    markeredgecolor='white', markeredgewidth=0.25)
    counts = res.drop_duplicates('group').set_index('group').reindex(groups)['participants']
    ax.set_xticks(np.arange(len(groups)))
    sep = '\n' if two_lines else ' '
    ax.set_xticklabels([f'{g}{sep}(n = {int(c)})' if np.isfinite(c) else g
                        for g, c in zip(groups, counts)])
    ax.set_xlim(-0.6, len(groups) - 0.4)


LINE_KEYS = ['lstm', 'gluforecast', 'units', 'gluformer', 'lightgbm', 'ridge']


def line_panel(ax, res: pd.DataFrame, groups: list, keys=None):
    """RMSE per ordered group, one line per learned model, each with a light band for
    its 95% CI. The y-axis is fitted to the lines (bands may be clipped at the ends)."""
    keys = keys or LINE_KEYS
    x = np.arange(len(groups))
    ys = []
    for k in keys:
        d = res[res['model'] == C.MAIN_NAME[k]].set_index('group').reindex(groups)
        ax.fill_between(x, d['lo'], d['hi'], color=C.color(k), alpha=0.06, lw=0, zorder=1)
        ax.plot(x, d['rmse'], color=C.color(k), marker=C.marker(k), ms=3, lw=1.0,
                markeredgecolor='white', markeredgewidth=0.3, label=C.LABEL[k], zorder=2)
        ys.append(d['rmse'].to_numpy(float))
    ys = np.concatenate(ys)
    pad = 0.08 * (np.nanmax(ys) - np.nanmin(ys))
    ax.set_ylim(np.nanmin(ys) - pad, np.nanmax(ys) + pad)
    counts = res.drop_duplicates('group').set_index('group').reindex(groups)['participants']
    ax.set_xticks(x)
    ax.set_xticklabels([f'{g}\n({int(c)})' for g, c in zip(groups, counts)])
    ax.set_xlim(-0.3, len(groups) - 0.7)


# ---- supp_fig_subpopulations_age_bmi
BMI_BINS = ('bmi', 'BMI (kg/m$^2$), adults', [0, 22, 25, 28, 31, 100],
            ['<22', '22–24.9', '25–27.9', '28–30.9', '31+'])
ADULT_AGE = 20


# ---- supp_fig_subpopulations_sex
GROUPS = ['Female', 'Male']
KEYS = LINE_KEYS + ['zoh']


# ---- supp_fig_age_effect_within_dataset
DATASET = 'Loop'
REF = 'lstm-cgm-insulin-carbs'


def fit_child_effect(d: pd.DataFrame, dataset_fe: bool, extra: list) -> float:
    y = np.log(np.sqrt(d['sum_se'] / d['n']).to_numpy())
    X = [np.ones(len(d)), (d['age'] < 18).to_numpy(float)]
    X += [d[c].to_numpy(float) for c in extra]
    if dataset_fe:
        for ds in sorted(d['dataset'].unique())[1:]:
            X.append((d['dataset'] == ds).to_numpy(float))
    beta, *_ = np.linalg.lstsq(np.column_stack(X), y, rcond=None)
    return 100 * (np.exp(beta[1]) - 1)


def child_effects(df: pd.DataFrame) -> pd.DataFrame:
    d0 = df[(df['model'] == REF) & df['age'].notna()].reset_index(drop=True)
    specs = [('All test participants, unadjusted', d0, False, []),
             ('All test participants, dataset fixed effects', d0, True, []),
             (f'{DATASET} only', d0[d0['dataset'] == DATASET].reset_index(drop=True), False, []),
             ('All, dataset fixed effects + CGM SD', d0.dropna(subset=['cgm_std']).reset_index(drop=True),
              True, ['cgm_std'])]
    rng = np.random.default_rng(0)
    rows = []
    for label, d, fe, extra in specs:
        est = fit_child_effect(d, fe, extra)
        boots = []
        for _ in range(1000):
            s = d.iloc[rng.integers(0, len(d), len(d))]
            if s['age'].lt(18).nunique() < 2:
                continue
            boots.append(fit_child_effect(s, fe, extra))
        rows.append({'analysis': label, 'participants': len(d),
                     'under_18': int((d['age'] < 18).sum()),
                     'rmse_change_pct_under_18': est,
                     'ci_lower': np.percentile(boots, 2.5), 'ci_upper': np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


# ---- supp_fig_novel_vs_known_rmse_diff
def boot_rmse():
    """Point RMSE and bootstrap RMSE draws per (subset, model, horizon)."""
    names = [n for _, _, n in C.MODELS]
    bp = load(C.FIG_SUMMARY, 'by_participant', names)
    bp = bp[bp['horizon'] > 0].merge(known_participants(), on=['dataset', 'user_id'],
                                     how='left', validate='many_to_one')
    assert bp['known'].notna().all(), 'participants missing from the test data'
    out = {}
    for known, g in bp.groupby('known'):
        parts = g[['dataset', 'user_id']].drop_duplicates().reset_index(drop=True)
        key = pd.MultiIndex.from_frame(parts)
        w = C.boot_weights(parts, seed=int(known))
        for (m, h), d in g.groupby(['model', 'horizon']):
            d = d.set_index(['dataset', 'user_id']).reindex(key)
            n, se = d['n'].fillna(0).to_numpy(float), d['sum_se'].fillna(0).to_numpy(float)
            out[known, m, h] = (np.sqrt(se.sum() / n.sum()), np.sqrt((w @ se) / (w @ n)))
        out[known, 'n'] = len(parts)
    return out


def supp_fig_subpopulations_age_bmi():
    """Supplementary figure: RMSE at 30 min by age group and by BMI range (adults), learned models,
    each with a light 95% participant bootstrap CI band.

    BMI replaces weight and height, which mostly repeated the age effect (children are light and
    short). Only adults (20 years and over) are shown, because BMI rises with age during childhood."""
    df = participant_table()
    fig, axes = plt.subplots(1, 2, figsize=(C.TEXT_WIDTH, 2.7),
                             gridspec_kw={'width_ratios': [7, 5], 'wspace': 0.1})
    line_panel(axes[0], group_rmse(binned(df, AGE_BINS), 'bin'), AGE_BINS[3])
    axes[0].set_xlabel(AGE_BINS[1])
    adults = df[df['age'] >= ADULT_AGE]
    line_panel(axes[1], group_rmse(binned(adults, BMI_BINS), 'bin'), BMI_BINS[3])
    axes[1].set_xlabel(BMI_BINS[1])
    # same y-axis in both panels, so that the size of the two effects can be compared
    lo = min(ax.get_ylim()[0] for ax in axes)
    hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(lo, hi)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel('RMSE at 30 min (mg/dL)')
    for ax, t, x in zip(axes, 'ab', (-0.11, -0.08)):
        ax.text(x, 1.02, t, transform=ax.transAxes, fontweight='bold', va='bottom')
    fig.subplots_adjust(bottom=0.30)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(0.5, 0.0), ncol=6, handlelength=1.8)
    C.save_figure(fig, 'supp_fig_subpopulations_age_bmi')

    u = df.drop_duplicates(['dataset', 'user_id'])
    n_total = len(u)
    n_age = int(u['age'].notna().sum())
    ua = u[u['age'] >= ADULT_AGE]
    n_adults, n_bmi = len(ua), int(ua['bmi'].notna().sum())
    C.write_figure_float('supp_fig_subpopulations_age_bmi', (
        'RMSE at the 30-min horizon by (a) age group and (b) body-mass index (BMI) range of the '
        'adult participants, full test set; numbers under the groups: participants. (a) '
        f'{n_age} of {n_total} participants with a reported age. (b) {n_bmi} of the {n_adults} '
        'participants aged 20 years or more with a reported weight and height; children and '
        'adolescents are left out because BMI rises with age during childhood, and weight and '
        'height alone mostly follow age. '
        'Bands: 95\\% confidence intervals (participant-level bootstrap, 1{,}000 resamples within '
        'each group). All learned models follow the same pattern; both panels share the y-axis. '
        'Baselines are not shown (ZOH '
        'about 22 to 34 mg/dL, LE higher; Table~\\ref{tab:supp_performance_all_horizons}). Groups '
        'differ in dataset mix; see Figure~\\ref{fig:supp_age_effect_within_dataset} for the age '
        'effect within one dataset. Learned models use CGM, insulin and carbohydrates (Gluformer: '
        'CGM only).'), wide=True)


def supp_fig_subpopulations_sex():
    """Supplementary figure: RMSE at 30 min by reported gender, learned models and ZOH, with 95%
    participant bootstrap CIs (a), and the female minus male difference of each model (b)."""
    df = participant_table()
    df = df[df['gender'].isin(GROUPS)]
    res = group_rmse(df, 'gender')
    diff = group_diff(df, 'gender', *GROUPS).set_index('model')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(C.TEXT_WIDTH, 2.4),
                                 gridspec_kw={'wspace': 0.3})
    dot_panel(ax, res, GROUPS, keys=KEYS)
    ax.set_ylabel('RMSE at 30 min (mg/dL)')

    # (b): one point per model, same markers and colors as (a) and the shared legend
    x = np.arange(len(KEYS))
    for i, k in enumerate(KEYS):
        r = diff.loc[C.MAIN_NAME[k]]
        bx.errorbar(i, r['diff'], yerr=[[r['diff'] - r['lo']], [r['hi'] - r['diff']]],
                    fmt=C.marker(k), color=C.color(k), ms=2.8, elinewidth=0.6, capsize=0,
                    markeredgecolor='white', markeredgewidth=0.25)
        bx.annotate(f'{r["diff"]:+.2f}', (i, r['hi']), xytext=(0, 2),
                    textcoords='offset points', ha='center', va='bottom', fontsize=7)
    bx.axhline(0, color='0.5', lw=0.6, zorder=0)
    bx.set_xticks(x)
    bx.set_xticklabels([])
    bx.tick_params(axis='x', bottom=False)
    bx.set_xlim(-0.6, len(KEYS) - 0.4)
    bx.set_ylim(diff['lo'].min() - 0.3, diff['hi'].max() + 0.6)
    bx.set_xlabel('Model')
    ax.set_xlabel('Reported gender')
    bx.set_ylabel('RMSE female $-$ male (mg/dL)')
    for a, t in ((ax, 'a'), (bx, 'b')):
        a.text(-0.17, 1.02, t, transform=a.transAxes, fontweight='bold', va='bottom')
    fig.subplots_adjust(bottom=0.27)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, -0.02),
               ncol=len(KEYS), handlelength=1.2)
    C.save_figure(fig, 'supp_fig_subpopulations_sex')

    n_other = 217 - int(res.drop_duplicates('group')['participants'].sum())
    learned = diff.loc[[C.MAIN_NAME[k] for k in LINE_KEYS]]
    C.write_figure_float('supp_fig_subpopulations_sex', (
        '(a) RMSE at the 30-min horizon by reported gender, full test set; n: participants per '
        f'group ({n_other} participants with another or no reported gender are left out). (b) RMSE '
        'of female minus male participants for each model (mg/dL, value above each bar; models in '
        'the order of the legend); positive: higher error for female participants. Error bars: 95\\% '
        'participant-level bootstrap confidence intervals (1{,}000 resamples within each group, '
        'the same resamples for every model). The learned models have a difference of '
        f'{learned["diff"].min():+.2f} to {learned["diff"].max():+.2f} mg/dL '
        f'({learned["pct"].min():+.1f} to {learned["pct"].max():+.1f}\\%), close to that of the ZOH '
        f'({diff.loc["zoh", "diff"]:+.2f} mg/dL), and no interval excludes zero. LE is not shown '
        '(worse than ZOH beyond 15 min). Learned models use CGM, insulin and carbohydrates '
        '(Gluformer: CGM only).'), wide=True)


def supp_fig_age_effect_within_dataset():
    """Supplementary figure: is the age effect on RMSE a dataset effect?

    The test set mixes datasets with very different ages (PEDAP: 2-5 years,
    ReplaceBG and CTR3: adults). Loop is the only test dataset that covers every
    age (159 participants, 2-73 years), so the age analysis is repeated within it.
    In addition, the per-participant log RMSE of the LSTM at 30 min is regressed on
    an age group (under 18 vs 18 or older) without adjustment, with dataset fixed
    effects, within Loop, and with dataset fixed effects plus the participant's
    CGM standard deviation (glycemic variability). Coefficients are reported as %
    change of RMSE for participants under 18, with 95% participant bootstrap CIs
    (1,000 resamples). Results go to paper/output/age_effect_within_dataset.csv.

    (a) RMSE by age group within Loop, every model. (b) Per-participant RMSE of
    the LSTM against age, every test participant, colored by dataset."""
    df = participant_table()
    eff = child_effects(df)
    eff.to_csv(C.OUTPUT / 'age_effect_within_dataset.csv', index=False)
    print(eff.round(2).to_string(index=False))

    loop = binned(df[df['dataset'] == DATASET], AGE_BINS)
    res = group_rmse(loop, 'bin')
    groups = [g for g in AGE_BINS[3] if g in set(res['group'])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(C.TEXT_WIDTH, 2.5),
                                   gridspec_kw={'width_ratios': [1.5, 1]})
    dot_panel(ax1, res, groups, two_lines=True)
    ax1.set_xlabel(f'Age (years), {DATASET} participants only')
    ax1.set_ylabel('RMSE at 30 min (mg/dL)')
    d = df[(df['model'] == REF) & df['age'].notna()]
    palette = ['#0173B2', '#DE8F05', '#029E73', '#D55E00', '#CC78BC', '#949494', '#56B4E9']
    for i, (ds, g) in enumerate(d.groupby('dataset')):
        ax2.scatter(g['age'], np.sqrt(g['sum_se'] / g['n']), s=7, color=palette[i % 7],
                    label=f'{ds} ({len(g)})', alpha=0.85, lw=0)
    ax2.set_xlabel('Age (years)')
    ax2.set_ylabel('LSTM RMSE at 30 min (mg/dL)')
    ax2.set_ylim(0, None)
    ax2.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=7, handletextpad=0.1,
               markerscale=1.5, title='Dataset (n)')
    for ax, t in ((ax1, 'a'), (ax2, 'b')):
        ax.text(-0.13, 1.0, t, transform=ax.transAxes, fontweight='bold', va='top')
    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=8, handlelength=1.2)
    fig.subplots_adjust(wspace=0.28)
    C.save_figure(fig, 'supp_fig_age_effect_within_dataset')

    r = eff.set_index('analysis')

    def pct(label):
        x = r.loc[label]
        return (f'{x.rmse_change_pct_under_18:+.0f}\\% [{x.ci_lower:+.0f}, {x.ci_upper:+.0f}]')

    C.write_figure_float('supp_fig_age_effect_within_dataset', (
        'Age effect within one dataset. (a) RMSE at the 30-min horizon by age group among the '
        f'{int(r.iloc[2].participants)} {DATASET} test participants, the only test dataset covering '
        'all ages (2--73 years); error bars: 95\\% participant-level bootstrap confidence intervals '
        '(1{,}000 resamples). (b) Per-participant RMSE of the LSTM against age, every test '
        'participant with a reported age, by dataset (participants in brackets). Change of the '
        'LSTM RMSE for participants under 18 (log-linear model of participant RMSE, 95\\% bootstrap '
        f'CI): {pct("All test participants, unadjusted")} unadjusted, '
        f'{pct("All test participants, dataset fixed effects")} with dataset fixed effects, '
        f'{pct(f"{DATASET} only")} within {DATASET}, and '
        f'{pct("All, dataset fixed effects + CGM SD")} when the participant\'s CGM standard '
        'deviation is added. Learned models use CGM, insulin and carbohydrates (Gluformer: CGM '
        'only).'), wide=True)


def supp_fig_novel_vs_known_rmse_diff():
    """Supplementary figure: novel vs known participants, per model and horizon.

    (a) RMSE on novel minus RMSE on known participants (mg/dL).
    (b) The same comparison adjusted for how predictable each subset is: the
        model's RMSE is divided by the ZOH RMSE of the same subset (ZOH learns
        nothing, so its own gap measures the difference in glucose dynamics between
        the two groups of participants), and the panel shows
        100 * (relative RMSE novel / relative RMSE known - 1), in %. Positive: the
        model does relatively worse on participants it has not seen.

    CIs: 95% participant bootstrap, 1,000 resamples drawn independently in each
    subset, the same resamples for every model (so the ZOH ratio is paired)."""
    r = boot_rmse()
    zoh = C.MAIN_NAME['zoh']
    fig, axes = plt.subplots(2, 1, figsize=(C.COLUMN_WIDTH, 4.3), sharex=True)
    signif = {'a': [], 'b': []}
    for k, lab, name in C.MODELS:
        for panel, ax in zip('ab', axes):
            if panel == 'b' and k == 'zoh':
                continue
            pt, lo, hi = [], [], []
            for h in C.HORIZONS:
                (nv, nb), (kv, kb) = r[False, name, h], r[True, name, h]
                if panel == 'a':
                    p, b = nv - kv, nb - kb
                else:
                    (zn, znb), (zk, zkb) = r[False, zoh, h], r[True, zoh, h]
                    p = 100 * ((nv / zn) / (kv / zk) - 1)
                    b = 100 * ((nb / znb) / (kb / zkb) - 1)
                pt.append(p)
                lo.append(np.percentile(b, 2.5))
                hi.append(np.percentile(b, 97.5))
                if lo[-1] > 0 or hi[-1] < 0:
                    signif[panel].append((lab, h))
            if k == 'lstm':
                ax.fill_between(C.HORIZONS, lo, hi, color=C.color(k), alpha=0.12, lw=0, zorder=0)
            ax.plot(C.HORIZONS, pt, color=C.color(k), marker=C.marker(k), ms=3, lw=1.0,
                    markeredgecolor='white', markeredgewidth=0.3, label=lab,
                    zorder=4 if k == 'lstm' else 2)
    print('CI excludes 0:', signif)
    for ax, t in zip(axes, 'ab'):
        ax.axhline(0, color='0.6', lw=0.6, zorder=0)
        ax.text(-0.2, 1.0, t, transform=ax.transAxes, fontweight='bold', va='top')
    axes[0].set_ylabel('RMSE novel $-$ known\n(mg/dL)')
    axes[1].set_ylabel('RMSE relative to ZOH,\nnovel vs known (%)')
    axes[1].set_xticks(C.HORIZONS)
    axes[1].set_xlabel('Prediction horizon (min)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(0.55, 0.0), ncol=4, handlelength=1.8)
    fig.align_ylabels(axes)
    C.save_figure(fig, 'supp_fig_novel_vs_known_rmse_diff')

    def sig_txt(panel):
        if not signif[panel]:
            return 'no interval excludes zero'
        models = sorted({m for m, _ in signif[panel]})
        return 'the interval excludes zero for ' + ', '.join(models) + ' at some horizons'
    C.write_figure_float('supp_fig_novel_vs_known_rmse_diff', (
        f'Novel participants ({r[False, "n"]}, no data in training) vs known participants '
        f'({r[True, "n"]}, earlier data in training), every model and horizon. '
        '(a) RMSE on novel minus RMSE on known participants; positive: higher error on novel '
        f'participants ({sig_txt("a")}). The ZOH, which learns nothing, shows a gap of the same '
        'size: the novel participants are harder to predict. (b) Gap adjusted for this difference: '
        'each model\'s RMSE is divided by the ZOH RMSE of the same subset, and the panel shows '
        r'$100\,(r_\mathrm{novel} / r_\mathrm{known} - 1)$ with $r = \mathrm{RMSE}/\mathrm{RMSE}_'
        r'\mathrm{ZOH}$; positive: the model does relatively worse on participants it has not seen '
        f'({sig_txt("b")}). Band: 95\\% confidence interval of LSTM (participant-level bootstrap, '
        '1{,}000 resamples in each subset, the same resamples for every model). The subsets also '
        'differ in age and dataset mix (Table~\\ref{tab:main_data_splits}). Learned models use CGM, '
        'insulin and carbohydrates (Gluformer: CGM only).'))


ELEMENTS = [supp_fig_subpopulations_age_bmi,
            supp_fig_subpopulations_sex,
            supp_fig_age_effect_within_dataset,
            supp_fig_novel_vs_known_rmse_diff]


if __name__ == '__main__':
    C.run(ELEMENTS)
