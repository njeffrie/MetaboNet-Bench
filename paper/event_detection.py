"""Hypo- and hyperglycemia event detection: event rates, detection tables (lead 15 and 30 min,
level 1 and 2, CGM-only models, coverage sensitivity), alarm episodes and F1 figures.

Point values and 95% CIs come from events/run_events.py (operating_points_<model>.csv,
nominal operating point: the alarm threshold is the event threshold itself, group 'all',
test cohort, 1,000 participant resamples). Bold uses a paired participant bootstrap computed
here from the per-participant counts (per_participant_<model>.csv.gz): every model is
evaluated on the same resampled participants, the difference to the best model gets a
normal-approximation p-value, Holm-adjusted over all model pairs of the table (per event and
metric). The coverage table also reads <events dir>_cov80 and <events dir>_cov100
(run_events.py --min_coverage 0.8 / 1.0).

    python paper/event_detection.py [element ...]
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import common as C


EVENTS = [('hypo70', r'Hypoglycemia ($<$ 70 mg/dL)', 70.0),
          ('hyper180', r'Hyperglycemia ($>$ 180 mg/dL)', 180.0)]
EVENTS_LEVEL2 = [('hypo54', r'Level 2 hypoglycemia ($<$ 54 mg/dL)', 54.0),
                 ('hyper250', r'Level 2 hyperglycemia ($>$ 250 mg/dL)', 250.0)]
LEAD = 15
N_BOOT = 10_000
# metric -> (column header, lower is better)
METRICS = {'f1': ('F1', False), 'fa_per_day': ('FA/day', True),
           'sensitivity': ('Recall', False), 'ppv': ('Precision', False)}


def def_txt(lead: int) -> str:
    return (
        'An alarm is raised whenever the forecast over the next 60 min holds three consecutive '
        'values past the event threshold (no threshold tuning); an event is detected when an alarm '
        f'falls 60 to {lead} min before its onset. Recall: share of the evaluable events that are '
        'detected; precision: share of alarm episodes followed by an event; F1: their harmonic '
        'mean; FA/day: false-alarm episodes per day of evaluable monitoring (events included). '
        'Alarms whose following CGM cannot confirm or rule out an event are not counted as false '
        '(Appendix~\\ref{app:event_detection}).')


def _name(key: str, cgm_only: bool) -> str:
    return C.CGM_NAME[key] if cgm_only else C.MAIN_NAME[key]


def operating_point(name: str, event: str, lead: int = LEAD) -> pd.Series:
    o = pd.read_csv(C.EVENTS_DIR / f'operating_points_{name}.csv')
    o = o[(o['group'] == 'all') & (o['operating_point'] == 'nominal')
          & (o['min_lead'] == lead) & (o['event'] == event)]
    return o.iloc[0]


def participant_counts(name: str, event: str, thr: float, lead: int = LEAD) -> pd.DataFrame:
    p = pd.read_csv(C.EVENTS_DIR / f'per_participant_{name}.csv.gz')
    p = p[(p['cohort'] == 'test') & (p['event'] == event) & (p['min_lead'] == lead)
          & np.isclose(p['alarm_threshold'], thr)]
    return p.set_index(['DatasetName', 'PtID'])[['tp', 'fn', 'ep_true', 'ep_fp', 'eval_times']]


def _metric(s: dict, metric: str):
    with np.errstate(invalid='ignore', divide='ignore'):
        sens = s['tp'] / (s['tp'] + s['fn'])
        ppv = s['ep_true'] / (s['ep_true'] + s['ep_fp'])
        return {'sensitivity': sens, 'ppv': ppv, 'f1': 2 * sens * ppv / (sens + ppv),
                'fa_per_day': s['ep_fp'] / (s['eval_times'] * 5 / 1440)}[metric]


def paired_holm(names: list[str], event: str, thr: float, metrics, lead: int = LEAD) -> dict:
    """(metric, a, b) -> Holm-adjusted p (order-free keys stored both ways)."""
    counts = {n: participant_counts(n, event, thr, lead) for n in names}
    idx = sorted(set.intersection(*(set(c.index) for c in counts.values())))
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=N_BOOT).astype(float)
    point, boot = {}, {}
    for n, c in counts.items():
        c = c.loc[idx].to_numpy(float)
        cols = ['tp', 'fn', 'ep_true', 'ep_fp', 'eval_times']
        point[n] = {k: c[:, i].sum() for i, k in enumerate(cols)}
        f1_op = operating_point(n, event, lead)['f1']
        assert abs(_metric(point[n], 'f1') - f1_op) < 1e-6, (n, event, _metric(point[n], 'f1'), f1_op)
        boot[n] = {k: w @ c[:, i] for i, k in enumerate(cols)}
    out = {}
    for metric in metrics:
        pairs = list(combinations(names, 2))
        ps = []
        for a, b in pairs:
            d = _metric(boot[a], metric) - _metric(boot[b], metric)
            diff = _metric(point[a], metric) - _metric(point[b], metric)
            sd = np.nanstd(d, ddof=1)
            ps.append(2 * norm.sf(abs(diff / sd)) if sd > 0 else 0.0)
        order = np.argsort(ps)
        adj, run = np.empty(len(ps)), 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
            adj[i] = run
        for (a, b), p in zip(pairs, adj):
            out[metric, a, b] = out[metric, b, a] = p
    return out


def event_table(name: str, metrics: list[str], cgm_only: bool = False, extra_caption: str = '',
                ci: bool = True, wide: bool = True, see_also: str = '', events=None,
                lead: int = LEAD, caption: str | None = None):
    events = events or EVENTS
    keys = [k for k, _, _ in C.MODELS]
    body_vals = {}
    bolds = {}
    for ev, _, thr in events:
        names = [_name(k, cgm_only) for k in keys]
        ops = {n: operating_point(n, ev, lead) for n in names}
        p = paired_holm(names, ev, thr, metrics, lead)
        for met in metrics:
            vals = {n: ops[n][met] for n in names}
            bolds[ev, met] = C.bold_set(vals, METRICS[met][1], lambda a, b: p[met, a, b])
        body_vals[ev] = ops
    n_part = int(body_vals[events[0][0]][_name('lstm', cgm_only)]['participants'])
    n_ev = [int(body_vals[ev][_name('lstm', cgm_only)]['events']) for ev, _, _ in events]
    n_evb = [int(body_vals[ev][_name('lstm', cgm_only)]['evaluable']) for ev, _, _ in events]
    level = 'level 2 ' if events[0][2] < 70 else ''
    nm = len(metrics)
    stacked = nm > 2  # one block of rows per event, so the CI columns fit the page

    def model_rows(evs):
        rows = []
        for i, k in enumerate(keys):
            if k in C.BASELINES and keys[i - 1] not in C.BASELINES:
                rows.append(r'\midrule')
            cells = []
            for ev in evs:
                r = body_vals[ev][_name(k, cgm_only)]
                for met in metrics:
                    s = (C.fmt_ci(r[met], r[f'{met}_lo'], r[f'{met}_hi']) if ci
                         else C.fmt(r[met]))
                    cells.append(C.bold(s, _name(k, cgm_only) in bolds[ev, met]))
            rows.append(f'{C.LABEL[k]} & ' + ' & '.join(cells) + r' \\')
        return rows

    if stacked:
        body = []
        for j, (ev, title, _) in enumerate(events):
            if j:
                body.append(r'\midrule')
            body += [rf'\multicolumn{{{nm + 1}}}{{l}}{{\textit{{{title}}}}} \\', *model_rows([ev])]
        header = ['Model & ' + ' & '.join(METRICS[m][0] for m in metrics) + r' \\']
        colspec = 'l' + 'c' * nm
    else:
        body = model_rows([ev for ev, _, _ in events])
        top = [t.split(' (')[0] for _, t, _ in events]
        thr = ['(' + t.split(' (')[1] for _, t, _ in events]
        header = [' & ' + ' & '.join(rf'\multicolumn{{{nm}}}{{c}}{{{t}}}' for t in top) + r' \\',
                  ' & ' + ' & '.join(rf'\multicolumn{{{nm}}}{{c}}{{{t}}}' for t in thr) + r' \\',
                  ' '.join(rf'\cmidrule(lr){{{2 + j * nm}-{1 + (j + 1) * nm}}}'
                           for j in range(len(events))),
                  'Model & ' + ' & '.join(METRICS[m][0] for _ in events for m in metrics) + r' \\']
        colspec = 'l' + 'c' * (nm * len(events))
    inputs = ('every model in its CGM-only version' if cgm_only else
              'learned models use CGM, insulin and carbohydrates (Gluformer: CGM only)')
    caption = caption or (
        f'{level.capitalize() or ""}{"h" if level else "H"}ypo- and hyperglycemia event detection '
        f'({events[0][1].split("(")[1].rstrip(")")} and {events[1][1].split("(")[1].rstrip(")")}) '
        f'with a lead time of {lead} to 60 min on the full test set ({C.tex_int(n_part)} '
        f'participants, forecasts every 5 min; {C.tex_int(n_evb[0])} of {C.tex_int(n_ev[0])} '
        f'hypoglycemic and {C.tex_int(n_evb[1])} of {C.tex_int(n_ev[1])} hyperglycemic events are '
        f'evaluable, the same at every lead time). {inputs[0].upper() + inputs[1:]}. '
        f'{def_txt(lead)} {extra_caption}'
        + (f'{C.BOOT_TXT[0].upper() + C.BOOT_TXT[1:]} in brackets. ' if ci else '')
        + 
        'Bold: best value and every value not significantly different from it (paired participant '
        r'bootstrap, 10{,}000 resamples, Holm-adjusted $p \geq 0.05$ over the model pairs).'
        + (f' {see_also}' if see_also else ''))
    C.write_table_float(name, caption, colspec, header, body, wide=wide,
                        size=r'\small' if wide else r'\footnotesize',
                        tabcolsep=None if wide else '3pt')


# ---- supp_tab_event_rates
RATE_EVENTS = [('hypo70', r'Level 1 hypoglycemia ($<$ 70 mg/dL)'),
               ('hypo54', r'Level 2 hypoglycemia ($<$ 54 mg/dL)'),
               ('hyper180', r'Level 1 hyperglycemia ($>$ 180 mg/dL)'),
               ('hyper250', r'Level 2 hyperglycemia ($>$ 250 mg/dL)')]
COHORTS = [('validation', 'Validation'), ('test', 'Test')]
SOURCE = 'per_participant_lstm-cgm-insulin-carbs.csv.gz'
KEY = ['DatasetName', 'PtID']


def participants(cohort: str) -> pd.DataFrame:
    p = pd.read_csv(C.EVENTS_DIR / SOURCE, usecols=['cohort', *KEY])
    p = p[p['cohort'] == cohort][KEY].drop_duplicates()
    p['PtID'] = p['PtID'].astype(str)
    return p


def rates(cohort: str) -> dict:
    pts = participants(cohort)
    cgm = pd.read_parquet(C.EVENTS_DATA / f'{cohort}_cgm.parquet', columns=[*KEY, 'CGM'])
    cgm['PtID'] = cgm['PtID'].astype(str)
    days = (cgm[cgm['CGM'].notna()].groupby(KEY).size() * 5 / 1440).rename('days').reset_index()
    pts = pts.merge(days, on=KEY, how='left', validate='one_to_one')
    assert pts['days'].notna().all()
    out = {'participants': len(pts), 'days': pts['days'].sum()}
    for ev, _ in RATE_EVENTS:
        e = pd.read_parquet(C.EVENTS_DIR / f'events_{cohort}_{ev}.parquet')
        e['PtID'] = e['PtID'].astype(str)
        e = e.merge(pts[KEY], on=KEY)
        n = e.groupby(KEY).size().rename('n').reset_index()
        x = pts.merge(n, on=KEY, how='left').fillna({'n': 0})
        r = x['n'] / x['days']
        out[ev] = {'events': int(x['n'].sum()), 'mean': r.mean(), 'sd': r.std(ddof=1),
                   'median': r.median(), 'q1': r.quantile(0.25), 'q3': r.quantile(0.75),
                   'any': 100 * (x['n'] > 0).mean(),
                   'dur': e['duration_min'].median(), 'dur_q1': e['duration_min'].quantile(0.25),
                   'dur_q3': e['duration_min'].quantile(0.75)}
    return out


# ---- supp_tab_event_detection_coverage
COVERAGES = [(50, C.EVENTS_DIR), (80, Path(f'{C.EVENTS_DIR}_cov80')),
             (100, Path(f'{C.EVENTS_DIR}_cov100'))]


def op(d: Path, name: str, event: str) -> pd.Series:
    o = pd.read_csv(d / f'operating_points_{name}.csv')
    o = o[(o['group'] == 'all') & (o['operating_point'] == 'nominal')
          & (o['min_lead'] == LEAD) & (o['event'] == event)]
    return o.iloc[0]


# ---- supp_tab_event_alarm_episodes
COLS = [('late_pct', r'Late (\%)', 1), ('noneval_pct', r'Not eval. (\%)', 1),
        ('fa_per_day', 'FA/day', 2), ('fa_per_day_nonevent', 'FA/24 h non-event', 2)]


# ---- supp_fig_event_detection_f1_by_lead
F1_LEADS = [0, 5, 10, 15, 20, 30]


def f1_by_lead(name: str, event: str) -> pd.DataFrame:
    o = pd.read_csv(C.EVENTS_DIR / f'operating_points_{name}.csv')
    o = o[(o['group'] == 'all') & (o['operating_point'] == 'nominal') & (o['event'] == event)
          & o['min_lead'].isin(F1_LEADS)]
    return o.set_index('min_lead').sort_index()[['f1', 'f1_lo', 'f1_hi', 'events', 'participants']]


# ---- supp_fig_event_detection_f1_hypo_vs_hyper
SCATTER_LEADS = [15, 30]


def main_tab_event_detection():
    """Main table: hypo/hyper event detection (lead 15-60 min), F1 and false alarms per day,
    every model, point values (column width; CIs in supp_tab_event_detection_recall_precision)."""
    event_table(
        'main_tab_event_detection', ['f1', 'fa_per_day'], ci=False, wide=False,
        caption=r'Event detection with a 15-min lead time. FA/day: false alarms per day. Bold: best '
                r'value and values not significantly different from it. Definitions: '
                r'Appendix~\ref{app:event_detection}; CIs: '
                r'Table~\ref{tab:supp_event_detection_recall_precision}.')


def supp_tab_event_rates():
    """Supplementary table: level 1 and level 2 hypo- and hyperglycemia events per participant and
    day, validation and test participants of the event evaluation.

    Events (events/run_events.py, events_<cohort>_<event>.parquet) start with 3 consecutive
    measured readings past the threshold and end with 3 back within it; they do not depend on the
    model. Participants are those of the event evaluation (the benchmark participants, from the
    per-participant counts of any model); time is each participant's measured CGM time
    (events/data/<cohort>_cgm.parquet, readings x 5 min), the series the events are found in."""
    res = {c: rates(c) for c, _ in COHORTS}
    nc = len(COHORTS)
    header = [' & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{lab} ($n = {res[c]["participants"]}$)}}'
                                 for c, lab in COHORTS) + r' \\',
              ' '.join(rf'\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}' for j in range(nc)),
              'Event & ' + ' & '.join([r'Events', r'Per day, mean (SD)',
                                       r'Median [IQR]'] * nc) + r' \\']
    body = []
    for i, (ev, lab) in enumerate(RATE_EVENTS):
        if i == 2:
            body.append(r'\midrule')
        cells = []
        for c, _ in COHORTS:
            r = res[c][ev]
            cells += [C.tex_int(r['events']), f'{r["mean"]:.2f} ({r["sd"]:.2f})',
                      f'{r["median"]:.2f} [{r["q1"]:.2f}--{r["q3"]:.2f}]']
        body.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    t = res['test']
    caption = (
        'Hypo- and hyperglycemic events per participant and day, for the validation and test '
        'participants of the event evaluation (Appendix~\\ref{app:event_detection}). An event '
        'starts with 15 minutes (three consecutive measured CGM readings) past the threshold and '
        'ends with 15 minutes back within it. Per day: events of each participant divided by '
        'their measured CGM time, then mean (SD) and median [IQR] across participants. On the '
        f'test set, {C.tex_int(round(t["days"]))} days of CGM; '
        f'{t["hypo54"]["any"]:.0f}\\% of the participants have at least one level 2 '
        'hypoglycemia; the median event lasts '
        f'{t["hypo70"]["dur"]:.0f} min (level 1 hypoglycemia) and {t["hyper180"]["dur"]:.0f} '
        'min (level 1 hyperglycemia).')
    C.write_table_float('supp_tab_event_rates', caption, 'l' + 'rrr' * nc, header, body, wide=True,
                        size=r'\footnotesize', tabcolsep='4pt')
    for c, _ in COHORTS:
        print(c, {ev: round(res[c][ev]['mean'], 3) for ev, _ in RATE_EVENTS})


def supp_tab_event_detection_recall_precision():
    """Supplementary table: F1, false alarms per day, recall and precision of hypo/hyper event
    detection with 95% CIs, every model (full version of main_tab_event_detection)."""
    event_table('supp_tab_event_detection_recall_precision',
                       ['f1', 'fa_per_day', 'sensitivity', 'ppv'])


def supp_tab_event_detection_cgm_only():
    """Supplementary table: event detection metrics with every model in its CGM-only version."""
    element = 'supp_tab_event_detection_cgm_only'
    event_table(element, ['f1', 'fa_per_day', 'sensitivity', 'ppv'], cgm_only=True)


def supp_tab_event_detection_lead30():
    """Supplementary table: hypo (< 70) / hyper (> 180 mg/dL) event detection with a lead time of
    30 to 60 min, F1, false alarms per day, recall and precision with 95% CIs, every model."""
    event_table('supp_tab_event_detection_lead30', ['f1', 'fa_per_day', 'sensitivity', 'ppv'],
                       lead=30)


def supp_tab_event_detection_level2_lead15():
    """Supplementary table: level 2 hypo (< 54) / hyper (> 250 mg/dL) event detection with a lead
    time of 15 to 60 min, F1, false alarms per day, recall and precision with 95% CIs, every model."""
    event_table('supp_tab_event_detection_level2_lead15',
                       ['f1', 'fa_per_day', 'sensitivity', 'ppv'], events=EVENTS_LEVEL2, lead=15)


def supp_tab_event_detection_level2_lead30():
    """Supplementary table: level 2 hypo (< 54) / hyper (> 250 mg/dL) event detection with a lead
    time of 30 to 60 min, F1, false alarms per day, recall and precision with 95% CIs, every model."""
    event_table('supp_tab_event_detection_level2_lead30',
                       ['f1', 'fa_per_day', 'sensitivity', 'ppv'], events=EVENTS_LEVEL2, lead=30)


def supp_tab_event_detection_coverage():
    """Supplementary table: sensitivity of the event detection to the minimum coverage of the useful
    windows (50% main, 80%, 100%), lead time 15 min, nominal operating point, test set.

    Reads the operating points of events/run_events.py in PAPER_EVENTS_DIR (50%) and in the
    sibling folders <events dir>_cov80 and _cov100 (run with --min_coverage 0.8 / 1.0). The coverage
    only decides which events are evaluable: alarm episodes are judged against every event, so
    precision and false alarms per day do not change with it, and only recall (hence F1) does."""
    element = 'supp_tab_event_detection_coverage'
    keys = [k for k, _, _ in C.MODELS]
    names = [_name(k, False) for k in keys]
    header = ['Coverage & Evaluable events & & ' + ' & '.join(C.LABEL[k] for k in keys) + r' \\']
    body = []
    for j, (ev, title, _) in enumerate(EVENTS):
        if j:
            body.append(r'\midrule')
        body.append(rf'\multicolumn{{{len(keys) + 3}}}{{l}}{{\textit{{{title}}}}} \\')
        for i, (cov, d) in enumerate(COVERAGES):
            r = {n: op(d, n, ev) for n in names}
            ref = r[names[0]]
            n_ev = f'{C.tex_int(int(ref["evaluable"]))} ({100 * ref["evaluable"] / ref["events"]:.0f}\\%)'
            for met, lab in (('sensitivity', 'Recall'), ('f1', 'F1')):
                cells = [C.fmt(r[n][met]) for n in names]
                lead_cells = (f'{cov}\\% & {n_ev}' if met == 'sensitivity' else ' & ')
                body.append(f'{lead_cells} & {lab} & ' + ' & '.join(cells) + r' \\')
            if i < len(COVERAGES) - 1:
                body.append(r'\addlinespace[2pt]')
    prec = {ev: [C.fmt(op(COVERAGES[0][1], n, ev)['ppv']) for n in names] for ev, _, _ in EVENTS}
    caption = (
        'Sensitivity of the event detection to the minimum coverage of the useful window: an event '
        'is evaluable when prediction times cover at least this share of its window, for every '
        f'lead time; lead time {LEAD} min, nominal operating point, full test set. 50\\% is the '
        'value of the main analysis. Coverage only selects the events used for recall: alarm '
        'episodes are judged against every event, so precision and false alarms per day are the '
        'same at every coverage (precision for hypoglycemia: ' + ', '.join(prec['hypo70'])
        + '; for hyperglycemia: ' + ', '.join(prec['hyper180']) + ', in the column order).')
    C.write_table_float(element, caption, 'llc' + 'c' * len(keys), header, body, wide=True,
                        size=r'\footnotesize', tabcolsep='4pt')


def supp_tab_event_alarm_episodes():
    """Supplementary table: what becomes of the alarm episodes (true, late, not evaluable, false) and
    false alarms with the two time denominators, every model, lead time 15 min, nominal operating
    point, full test set (operating points of events/run_events.py)."""
    element = 'supp_tab_event_alarm_episodes'
    keys = [k for k, _, _ in C.MODELS]
    nc = len(COLS)
    header = [' & ' + ' & '.join(rf'\multicolumn{{{nc}}}{{c}}{{{t.split(" (")[0]}}}'
                                 for _, t, _ in EVENTS) + r' \\',
              ' & ' + ' & '.join(rf'\multicolumn{{{nc}}}{{c}}{{({t.split(" (")[1]}}}'
                                 for _, t, _ in EVENTS) + r' \\',
              ' '.join(rf'\cmidrule(lr){{{2 + j * nc}-{1 + (j + 1) * nc}}}'
                       for j in range(len(EVENTS))),
              'Model & ' + ' & '.join(h for _ in EVENTS for _, h, _ in COLS) + r' \\']
    body = []
    for i, k in enumerate(keys):
        if k in C.BASELINES and keys[i - 1] not in C.BASELINES:
            body.append(r'\midrule')
        cells = []
        for ev, _, _ in EVENTS:
            r = operating_point(_name(k, False), ev, LEAD)
            cells += [f'{r[c]:.{d}f}' for c, _, d in COLS]
        body.append(f'{C.LABEL[k]} & ' + ' & '.join(cells) + r' \\')
    caption = (
        'Alarm episodes and false alarms of every model, lead time 15 to 60 min, nominal operating '
        'point, full test set. Late: share of alarm episodes that only precede an event by less '
        'than the lead time (neither true nor false). Not eval.: share of alarm episodes whose '
        'following CGM cannot confirm or rule out an event (no alarm time with every reading of '
        'the next 70 min measured), left out of precision and false alarms. FA/day: false-alarm '
        'episodes per day of evaluable monitoring, events included (as in the main tables); '
        'FA/24 h non-event: per 24 h of evaluable monitoring outside events. Learned models use '
        'CGM, insulin and carbohydrates (Gluformer: CGM only); ZOH and LE are baselines.')
    C.write_table_float(element, caption, 'l' + 'r' * (nc * len(EVENTS)), header, body, wide=True,
                        size=r'\footnotesize', tabcolsep='4pt')


def supp_fig_event_detection_f1_by_lead():
    """Supplementary figure: F1 score of hypoglycemia (< 70 mg/dL) and hyperglycemia (> 180 mg/dL)
    event detection against the minimum lead time, every model, with 95% participant bootstrap CIs
    (nominal operating point, events/run_events.py outputs)."""
    keys = [k for k, _, _ in C.MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(C.TEXT_WIDTH, 2.4), sharey=True,
                             gridspec_kw={'wspace': 0.12})
    n_ev = {}
    for ax, (ev, title, _), t in zip(axes, EVENTS, 'ab'):
        for k in keys:
            d = f1_by_lead(_name(k, False), ev)
            ax.fill_between(d.index, d['f1_lo'], d['f1_hi'], color=C.color(k), alpha=0.12, lw=0)
            ax.plot(d.index, d['f1'], color=C.color(k), marker=C.marker(k), ls=C.linestyle(k),
                    ms=3, lw=1.0, markeredgecolor='white', markeredgewidth=0.3, label=C.LABEL[k])
            n_ev[ev] = int(d['events'].iloc[0])
            n_part = int(d['participants'].iloc[0])
        ax.set_xticks(F1_LEADS)
        ax.set_xlabel('Minimum lead time (min)')
        ax.text(0.97, 0.95, title.replace('$<$', '<').replace('$>$', '>'), transform=ax.transAxes,
                ha='right', va='top')
        ax.text(-0.12 if t == 'a' else -0.05, 1.02, t, transform=ax.transAxes,
                fontweight='bold', va='bottom')
    axes[0].set_ylabel('F1 score')
    axes[0].set_ylim(bottom=0)
    fig.subplots_adjust(bottom=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(0.5, -0.02), ncol=len(keys), handlelength=1.8)
    C.save_figure(fig, 'supp_fig_event_detection_f1_by_lead')
    C.write_figure_float('supp_fig_event_detection_f1_by_lead', (
        'F1 score of (a) hypoglycemia ($<$ 70 mg/dL) and (b) hyperglycemia ($>$ 180 mg/dL) event '
        'detection against the minimum lead time: an event counts as detected when an alarm falls '
        'between 60 min and this lead time before its onset (0: up to the onset). Full test set '
        f'({C.tex_int(n_part)} participants; {C.tex_int(n_ev["hypo70"])} hypoglycemic and '
        f'{C.tex_int(n_ev["hyper180"])} hyperglycemic events). An alarm is raised whenever the '
        'forecast over the next 60 min holds three consecutive values past the event threshold '
        '(no threshold tuning). Bands: 95\\% participant-level bootstrap confidence intervals '
        '(1{,}000 resamples). Learned models use CGM, insulin and carbohydrates (Gluformer: CGM '
        'only); ZOH and LE are baselines. Values at 15 and 30 min are those of '
        'Tables~\\ref{tab:supp_event_detection_recall_precision} and '
        '\\ref{tab:supp_event_detection_lead30}.'), wide=True)


def supp_fig_event_detection_f1_hypo_vs_hyper():
    """Supplementary figure: position of every model by its F1 score of hyperglycemia (> 180 mg/dL,
    x) and hypoglycemia (< 70 mg/dL, y) event detection, with a minimum lead time of 15 min (a) and
    30 min (b); 95% participant bootstrap CIs on both axes (nominal operating point,
    events/run_events.py outputs)."""
    keys = [k for k, _, _ in C.MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(C.TEXT_WIDTH, 2.9), gridspec_kw={'wspace': 0.25})
    n_part = None
    for ax, lead, t in zip(axes, SCATTER_LEADS, 'ab'):
        for k in keys:
            n = _name(k, False)
            hypo = operating_point(n, 'hypo70', lead)
            hyper = operating_point(n, 'hyper180', lead)
            n_part = int(hypo['participants'])
            ax.errorbar(hyper['f1'], hypo['f1'],
                        xerr=[[hyper['f1'] - hyper['f1_lo']], [hyper['f1_hi'] - hyper['f1']]],
                        yerr=[[hypo['f1'] - hypo['f1_lo']], [hypo['f1_hi'] - hypo['f1']]],
                        fmt=C.marker(k), color=C.color(k), ms=4, elinewidth=0.6, capsize=0,
                        markeredgecolor='white', markeredgewidth=0.3, label=C.LABEL[k])
        ax.set_xlabel('F1 hyperglycemia ($>$ 180 mg/dL)')
        ax.set_ylabel('F1 hypoglycemia ($<$ 70 mg/dL)')
        ax.text(0.03, 0.95, f'Lead time {lead} to 60 min', transform=ax.transAxes,
                ha='left', va='top')
        ax.text(-0.15, 1.02, t, transform=ax.transAxes, fontweight='bold', va='bottom')
    # same scale in both panels, so that the drop from 15 to 30 min is visible
    lim = (0, max(max(a.get_xlim()[1], a.get_ylim()[1]) for a in axes))
    for ax in axes:
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect('equal', adjustable='box')
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.grid(True, color='0.88', lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=0.22)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(0.5, -0.02), ncol=len(keys), handlelength=1.2)
    C.save_figure(fig, 'supp_fig_event_detection_f1_hypo_vs_hyper')
    C.write_figure_float('supp_fig_event_detection_f1_hypo_vs_hyper', (
        'F1 score of hyperglycemia ($>$ 180 mg/dL, x-axis) and hypoglycemia ($<$ 70 mg/dL, y-axis) '
        'event detection of every model, with a lead time of (a) 15 to 60 min and (b) 30 to 60 min '
        f'before the event onset; full test set ({C.tex_int(n_part)} participants). Up and right is '
        'better; both panels share the same scale. An alarm is raised whenever the forecast over '
        'the next 60 min holds three consecutive values past the event threshold (no threshold '
        'tuning). Error bars: 95\\% participant-level bootstrap confidence intervals (1{,}000 '
        'resamples). Learned models use CGM, insulin and carbohydrates (Gluformer: CGM only); ZOH '
        'and LE are baselines. Values: Tables~\\ref{tab:supp_event_detection_recall_precision} and '
        '\\ref{tab:supp_event_detection_lead30}.'), wide=True)


ELEMENTS = [main_tab_event_detection,
            supp_tab_event_rates,
            supp_tab_event_detection_recall_precision,
            supp_tab_event_detection_cgm_only,
            supp_tab_event_detection_lead30,
            supp_tab_event_detection_level2_lead15,
            supp_tab_event_detection_level2_lead30,
            supp_tab_event_detection_coverage,
            supp_tab_event_alarm_episodes,
            supp_fig_event_detection_f1_by_lead,
            supp_fig_event_detection_f1_hypo_vs_hyper]


if __name__ == '__main__':
    C.run(ELEMENTS)
