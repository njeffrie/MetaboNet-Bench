"""Shared conventions of every paper figure and table (paper/*.py).

- Model order, labels, colors and markers (the same in every element).
- Input paths, set by environment variables:
    PAPER_SUMMARY_DIR  outputs of calculate_metrics_with_ci.py and paired_bootstrap.py
                       (metrics_with_ci_participant.csv, dts_zone_ci_participant.csv,
                       dts_zone_ci_participant_h60.csv, paired_differences.csv) and
                       figure_summary/ (figures/summarize_results.py). Default: results_summary/
    PAPER_EVENTS_DIR   events/run_events.py outputs. Default: events/results/
    PAPER_EVENTS_DATA  events/predict.py outputs. Default: events/data/
    PAPER_DATA_DIR     data description tables (paper/data_description.py describe_data).
                       Default: paper/output/data/
    PAPER_HPARAMS_DIR  train/optuna_search.py output folder (best_* and meta_* per feature set).
                       Default: train/optuna/
    PAPER_TABULAR_HPARAMS  train/tune_tabular.py output. Default: train/hparams/tabular.json
    PAPER_TEST_DATA    MetaboNet test parquet. Default: data/metabonet_public_test.parquet
- Writers of figures (PDF + 300 dpi PNG, in paper/output/figures/) and of LaTeX floats
  (booktabs, one figure or table environment per file, in paper/output/floats/).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'paper' / 'output'
FIG_DIR = OUTPUT / 'figures'
FLOAT_DIR = OUTPUT / 'floats'
SUMMARY_DIR = Path(os.environ.get('PAPER_SUMMARY_DIR', ROOT / 'results_summary'))
FIG_SUMMARY = Path(os.environ.get('PAPER_FIGURE_SUMMARY', SUMMARY_DIR / 'figure_summary'))
EVENTS_DIR = Path(os.environ.get('PAPER_EVENTS_DIR', ROOT / 'events' / 'results'))
EVENTS_DATA = Path(os.environ.get('PAPER_EVENTS_DATA', ROOT / 'events' / 'data'))
DATA_DIR = Path(os.environ.get('PAPER_DATA_DIR', OUTPUT / 'data'))
HPARAMS_DIR = Path(os.environ.get('PAPER_HPARAMS_DIR', ROOT / 'train' / 'optuna'))
TABULAR_HPARAMS = Path(os.environ.get('PAPER_TABULAR_HPARAMS',
                                      ROOT / 'train' / 'hparams' / 'tabular.json'))
TEST_DATA = Path(os.environ.get('PAPER_TEST_DATA', ROOT / 'data' / 'metabonet_public_test.parquet'))
# the repository packages (data, events, models), then figures/, which holds the paper
# style and the figure-summary readers
sys.path.insert(1, str(ROOT))
sys.path.insert(0, str(ROOT / 'figures'))
import matplotlib  # noqa: E402


matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from model_styles import ARCH_COLORS, ARCH_STYLES  # noqa: E402,F401  (loads paper.mplstyle)


# ICML two-column template
COLUMN_WIDTH = 3.25  # in
TEXT_WIDTH = 6.75    # in
PNG_DPI = 300


# ---------------------------------------------------------------- models
# (key, label, benchmark name of the version shown in the main comparison)
# Learned models use every input they support (Gluformer: CGM only).
MODELS = [
    ('lstm', 'LSTM', 'lstm-cgm-insulin-carbs'),
    ('gluforecast', 'GluForecast', 'gluforecast-cgm-insulin-carbs'),
    ('units', 'UniTS', 'units-cgm-insulin-carbs'),
    ('gluformer', 'Gluformer', 'gluformer'),
    ('lightgbm', 'LightGBM', 'lightgbm-insulin-carbs'),
    ('ridge', 'Ridge', 'ridge-insulin-carbs'),
    ('zoh', 'ZOH', 'zoh'),
    ('le', 'LE', 'le'),
]
BASELINES = {'zoh', 'le'}
LABEL = {k: lab for k, lab, _ in MODELS}
MAIN_NAME = {k: n for k, _, n in MODELS}
# CGM-only version of every model
CGM_NAME = {'lstm': 'lstm-cgm', 'gluforecast': 'gluforecast-cgm', 'units': 'units-cgm',
            'gluformer': 'gluformer', 'lightgbm': 'lightgbm-cgm', 'ridge': 'ridge-cgm',
            'zoh': 'zoh', 'le': 'le'}
ABLATION_FAMILIES = ['lstm', 'gluforecast', 'units', 'lightgbm', 'ridge']
# (key, column label)
CONFIGS = [('cgm', 'CGM'), ('carbs', 'CGM + carbs'), ('insulin', 'CGM + insulin'),
           ('insulin-carbs', 'CGM + insulin + carbs')]
CONFIG_COLORS = {'cgm': '#949494', 'carbs': '#DE8F05', 'insulin': '#0173B2',
                 'insulin-carbs': '#79216F'}
HORIZONS = list(range(5, 65, 5))
HYPO, HYPER = 70, 180
SPLITS = {'overall': 'full test set', 'new_patients': 'novel-participant test set',
          'known_patients': 'known-participant test set'}
# Definitions used by the meal and correction analyses (figures/summarize_results.py)
POSTPRANDIAL_DEF = ('postprandial: carbohydrates $>$ 0 logged in the 30 min before the '
                    'prediction time; control: no carbohydrates in the 4 h before it '
                    '(at least 4 h of history), both restricted to participants who log '
                    'carbohydrates')
CORRECTION_DEF = ('correction bolus: CGM $>$ 250 mg/dL at the prediction time and an insulin '
                  'dose $>$ 2 U in the 5 to 25 min before it; control: CGM $>$ 250 mg/dL '
                  'without such a dose')
BOOT_TXT = '95\\% participant-level bootstrap confidence intervals (1{,}000 resamples)'
BOLD_TXT = ('Bold: best value and every value not significantly different from it '
            '(paired participant bootstrap, Holm-adjusted $p \\geq 0.05$).')


def model_name(family: str, config: str) -> str:
    """Benchmark name of an ablation model; tabular models drop 'cgm-'."""
    if config == 'cgm':
        return f'{family}-cgm'
    return f'{family}-{config}' if family in ('lightgbm', 'ridge') else f'{family}-cgm-{config}'


def color(key: str) -> str:
    return ARCH_COLORS[key]


def marker(key: str) -> str:
    return ARCH_STYLES[key]['marker']


def linestyle(key: str):
    return ARCH_STYLES[key]['linestyle']


# ---------------------------------------------------------------- results
def metrics_ci() -> pd.DataFrame:
    return pd.read_csv(SUMMARY_DIR / 'metrics_with_ci_participant.csv', dtype={'horizon_minutes': str})


def dts_ci(horizon: int = 30) -> pd.DataFrame:
    f = SUMMARY_DIR / ('dts_zone_ci_participant.csv' if horizon == 30
                       else f'dts_zone_ci_participant_h{horizon}.csv')
    d = pd.read_csv(f)
    return d[d['horizon_minutes'] == horizon]


def paired() -> pd.DataFrame:
    return pd.read_csv(SUMMARY_DIR / 'paired_differences.csv', dtype={'horizon_minutes': str})


def pair_p(pr: pd.DataFrame, a: str, b: str, metric: str, split: str, horizon) -> float:
    """Holm-adjusted p of the paired difference a vs b (order-free)."""
    r = pr[(pr['split_type'] == split) & (pr['horizon_minutes'] == str(horizon))
           & (((pr['model_a'] == a) & (pr['model_b'] == b))
              | ((pr['model_a'] == b) & (pr['model_b'] == a)))]
    return float(r[f'{metric}_p_holm'].iloc[0]) if len(r) else float('nan')


def bold_set(values: dict, lower_better: bool, p_of=None, alpha: float = 0.05,
             decimals: int = 2) -> set:
    """Keys to bold: the best (on the rounded value) and every key whose
    paired p against the best is >= alpha. p_of(a, b) -> p-value."""
    vals = {k: v for k, v in values.items() if v is not None and np.isfinite(v)}
    if not vals:
        return set()
    pick = min if lower_better else max
    best_key = pick(vals, key=vals.get)
    best_r = round(vals[best_key], decimals)
    out = {k for k, v in vals.items() if round(v, decimals) == best_r}
    if p_of is not None:
        for k in vals:
            if k != best_key and not p_of(k, best_key) < alpha:
                out.add(k)
    return out


def fmt(v: float, d: int = 2) -> str:
    return '--' if v is None or not np.isfinite(v) else f'{v:.{d}f}'


def fmt_ci(v, lo, hi, d: int = 2) -> str:
    return f'{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


def bold(s: str, on: bool) -> str:
    return rf'\textbf{{{s}}}' if on else s


def tex_int(n) -> str:
    return f'{int(round(n)):,}'.replace(',', '{,}')


def boot_weights(parts: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Multinomial participant resampling weights, shape (n_boot, participants)."""
    rng = np.random.default_rng(seed)
    n_p = len(parts)
    return rng.multinomial(n_p, np.full(n_p, 1 / n_p), size=n_boot).astype(float)


# ---------------------------------------------------------------- tables
# (header, source, value, lower, upper, lower is better or None = no bold, paired metric)
PERF_COLS = [
    ('RMSE (mg/dL)', 'm', 'rmse', 'rmse_ci_lower', 'rmse_ci_upper', True, 'rmse'),
    (r'MARD (\%)', 'm', 'mard', 'mard_ci_lower', 'mard_ci_upper', True, 'mard'),
    (r'DTS A (\%)', 'd', 'zone_A_pct', 'zone_A_ci_lower', 'zone_A_ci_upper', False, 'dts_a'),
    (r'DTS B (\%)', 'd', 'zone_B_pct', 'zone_B_ci_lower', 'zone_B_ci_upper', None, None),
    (r'DTS C--E (\%)', 'd', 'zone_CDE_pct', 'zone_CDE_ci_lower', 'zone_CDE_ci_upper', True,
     'dts_cde'),
]


def sample_text(m) -> str:
    """'N participants, M predictions' from metrics rows of one split/horizon."""
    return (f'{tex_int(m["n_participants"].iloc[0])} participants, '
            f'{tex_int(m["n_predictions"].max())} predictions per model')


# ---------------------------------------------------------------- writers
def script_name() -> str:
    """File name of the paper/ script being run (named in every float)."""
    return Path(sys.modules['__main__'].__file__).name


def run(elements, argv=None):
    """Command line of a theme script: build every element, or those named."""
    names = {f.__name__: f for f in elements}
    wanted = (argv if argv is not None else sys.argv[1:]) or list(names)
    unknown = [w for w in wanted if w not in names]
    if unknown:
        raise SystemExit(f'unknown element(s) {unknown}; elements: {", ".join(names)}')
    for w in wanted:
        print(f'=== {w}', flush=True)
        names[w]()


def save_figure(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f'{name}.pdf')
    fig.savefig(FIG_DIR / f'{name}.png', dpi=PNG_DPI)
    plt.close(fig)
    print('written', FIG_DIR / f'{name}.pdf', '+ .png')


def label_of(name: str) -> str:
    """main_fig_x -> fig:main_x ; supp_tab_y -> tab:supp_y."""
    part, kind, rest = name.split('_', 2)
    return f'{kind}:{part}_{rest}'


def write_figure_float(name: str, caption: str, wide: bool = False,
                       graphic: str | None = None, width: str | None = None):
    env = 'figure*' if wide else 'figure'
    width = width or (r'\textwidth' if wide else r'\columnwidth')
    graphic = graphic or f'figures/{name}.pdf'
    tex = '\n'.join([
        f'% {name}: generated by paper/{script_name()}',
        rf'\begin{{{env}}}[t]',
        r'\centering',
        rf'\includegraphics[width={width}]{{{graphic}}}',
        rf'\caption{{{caption}}}',
        rf'\label{{{label_of(name)}}}',
        rf'\end{{{env}}}', ''])
    _write_float(name, tex)


def write_table_float(name: str, caption: str, colspec: str, header: list[str],
                      body: list[str], wide: bool = False, size: str = r'\footnotesize',
                      resize: bool = False, tabcolsep: str | None = None,
                      fill: bool | None = None):
    """booktabs table; caption above the table (ICML style). fill (default: main-text
    column tables): tabular* stretched to the column width (\\linewidth), tabcolsep is then
    the minimum gap between columns."""
    env = 'table*' if wide else 'table'
    if fill is None:
        fill = not wide and not resize and name.startswith('main_')
    if fill:
        colspec = r'@{\extracolsep{\fill}}' + colspec.removeprefix('@{}')
    lines = [f'% {name}: generated by paper/{script_name()}',
             rf'\begin{{{env}}}[t]', r'\centering', rf'\caption{{{caption}}}',
             rf'\label{{{label_of(name)}}}', size]
    if tabcolsep:
        lines.append(rf'\setlength{{\tabcolsep}}{{{tabcolsep}}}')
    if resize:
        lines.append(r'\resizebox{\textwidth}{!}{%' if wide else r'\resizebox{\columnwidth}{!}{%')
    tab = r'\begin{tabular*}{\linewidth}' if fill else r'\begin{tabular}'
    lines += [rf'{tab}{{{colspec}}}', r'\toprule', *header, r'\midrule', *body,
              r'\bottomrule', (r'\end{tabular*}' if fill else r'\end{tabular}')
              + ('%' if resize else '')]
    if resize:
        lines.append('}')
    lines += [rf'\end{{{env}}}', '']
    _write_float(name, '\n'.join(lines))


def _write_float(name: str, tex: str):
    FLOAT_DIR.mkdir(parents=True, exist_ok=True)
    (FLOAT_DIR / f'{name}.tex').write_text(tex)
    print('written', FLOAT_DIR / f'{name}.tex')


# ---------------------------------------------------------------- figures/ scripts
def run_figure_script(script: str, args: list[str], outputs: dict[str, str]):
    """Run a figures/<script> plotting script in this process, with the
    figure summary as input, and save each figure it writes to `outputs`
    (basename the script is given -> paper element name) as PDF + 300 dpi PNG.
    Figures it writes under other names are dropped."""
    import runpy
    from matplotlib.figure import Figure

    original = Figure.savefig

    def savefig(fig, fname, *a, **kw):
        base = Path(str(fname)).name
        if base in outputs:
            FIG_DIR.mkdir(parents=True, exist_ok=True)
            name = outputs[base]
            kw.pop('dpi', None)
            original(fig, FIG_DIR / f'{name}.pdf', *a, **kw)
            original(fig, FIG_DIR / f'{name}.png', *a, dpi=PNG_DPI, **kw)
            print('written', FIG_DIR / f'{name}.pdf', '+ .png')

    tmp = OUTPUT / '.tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    argv = [str(ROOT / 'figures' / script), '--summary', str(FIG_SUMMARY)]
    argv += [str(tmp / a) if a in outputs else a for a in args]
    old_argv = sys.argv
    Figure.savefig = savefig
    try:
        sys.argv = argv
        try:
            runpy.run_path(argv[0], run_name='__main__')
        except SystemExit as e:  # the figures/ scripts end with exit(main())
            if e.code not in (None, 0):
                raise
    finally:
        sys.argv = old_argv
        Figure.savefig = original
        plt.close('all')
