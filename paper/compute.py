"""Models and compute: selected hyperparameters (neural and tabular models), model size and
FLOPs, training and inference time.

- Hyperparameters: PAPER_HPARAMS_DIR/<feature_set>/best_<model>.json and meta_<model>.json
  (train/optuna_search.py --out_dir; default train/optuna) and PAPER_TABULAR_HPARAMS
  (train/tune_tabular.py; default train/hparams/tabular.json).
- Model complexity: counted on the trained models (METABONET_CKPT_DIR, METABONET_TABULAR_DIR);
  also writes paper/output/model_complexity.csv, read by paper/ablation.py.
- Compute time: training times from the SLURM logs of the final training runs
  (PAPER_LOGS_DIR, default logs/), inference times from paper/output/inference_time_{cpu,cuda}.csv
  written by measure_inference_time.

    python paper/compute.py [element ...]
    python paper/compute.py measure_inference_time --device cpu --threads 8
    python paper/compute.py measure_inference_time --device cuda
"""
import argparse
import json
import os
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import common as C


# ---- supp_tab_hyperparameters_neural
FAMILIES = [('lstm', 'LSTM'), ('units', 'UniTS'), ('gluforecast', 'GluForecast')]
FEATURE_SETS = [('cgm', 'CGM'), ('cgm_carbs', '+ carbs'), ('cgm_insulin', '+ insulin'),
                ('cgm_insulin_carbs', '+ insulin + carbs')]


def sci(v: float) -> str:
    m, e = f'{v:.1e}'.split('e')
    return rf'${m}{{\times}}10^{{{int(e)}}}$'


# ---- supp_tab_hyperparameters_tabular
VARIANTS = [('cgm', 'CGM'), ('carbs', '+ carbs'), ('insulin', '+ insulin'),
            ('all', '+ insulin + carbs')]
ROWS = [('learning_rate', 'Learning rate', '{:.3f}'), ('num_leaves', 'Leaves per tree', '{:d}'),
        ('max_depth', 'Maximum depth', '{:d}'), ('min_data_in_leaf', 'Min.\\ samples per leaf', '{:d}'),
        ('feature_fraction', 'Feature fraction', '{:.2f}'),
        ('bagging_fraction', 'Bagging fraction', '{:.2f}'),
        ('lambda_l1', r'$\lambda_1$', '{:.3f}'), ('lambda_l2', r'$\lambda_2$', '{:.3f}')]


# ---- supp_tab_model_complexity and measure_inference_time
SEQ = 180  # input steps of one window


def human(n: float) -> str:
    for unit, div in (('G', 1e9), ('M', 1e6), ('K', 1e3)):
        if n >= div:
            return f'{n / div:.3g}{unit}'
    return f'{n:.0f}'


def dummy():
    """One 15-h window (timestamps, CGM, insulin, carbs), batch 1."""
    t0 = np.datetime64('2024-01-01T00:00').astype('datetime64[ns]').astype(np.int64)
    ts = (t0 + np.arange(SEQ) * 300_000_000_000)[None, :]
    return ts, np.full((1, SEQ), 120.0), np.zeros((1, SEQ)), np.zeros((1, SEQ))


def lstm_flops(lstm) -> float:
    """FLOPs of a torch.nn.LSTM over SEQ steps (2 per MAC + gate element-wise ops)."""
    h = lstm.hidden_size
    total = 0.0
    for layer in range(lstm.num_layers):
        inp = lstm.input_size if layer == 0 else h
        macs = 4 * h * (inp + h)
        elementwise = 4 * h + 3 * h + 5 * h  # biases, gate products, activations (approx.)
        total += SEQ * (2 * macs + elementwise)
    return total


def flop_counter():
    """Dispatch-level FLOP counter with the formulas of
    torch.utils.flop_counter (its FlopCounterMode also tracks modules, which
    fails under torch.no_grad in some models)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import flop_registry

    class Counter(TorchDispatchMode):
        total = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            f = flop_registry.get(func._overloadpacket)
            if f is not None:
                Counter.total += f(*args, **kwargs, out_val=out)
            return out

    Counter.total = 0
    return Counter()


def torch_counts(name: str):
    import torch
    from models.models import get_model

    wrapper = get_model(name)
    module = wrapper if isinstance(wrapper, torch.nn.Module) else wrapper.model
    params = sum(p.numel() for p in module.parameters())
    counter = flop_counter()
    with counter:
        wrapper.predict(*dummy())
    flops = float(counter.total)
    lstms = [m for m in module.modules() if isinstance(m, torch.nn.LSTM)]
    flops += sum(lstm_flops(m) for m in lstms)
    return params, flops


def ridge_counts():
    from models.models import get_model
    pipe = get_model('ridge-insulin-carbs').model   # StandardScaler + one Ridge per horizon
    ests = pipe[-1].estimators_
    n_in = ests[0].coef_.size
    params = sum(e.coef_.size + np.size(e.intercept_) for e in ests)
    flops = 2.0 * n_in + sum(2.0 * e.coef_.size for e in ests)  # scaling + dot products
    return params, flops


def lightgbm_size():
    from models.models import get_model
    b = get_model('lightgbm-insulin-carbs').boosters
    trees = sum(x.num_trees() for x in b)
    leaves = sum(int(t['num_leaves']) for x in b for t in x.dump_model()['tree_info'])
    return trees, leaves


# ---- supp_tab_compute_time
LOGS = Path(os.environ.get('PAPER_LOGS_DIR', C.ROOT / 'logs'))
RUNS = {'lstm': 'lstm_cgm_insulin_carbs', 'gluforecast': 'gluforecast_cgm_insulin_carbs',
        'units': 'units_cgm_insulin_carbs', 'gluformer': 'gluformer_cgm'}
TABULAR = {'lightgbm': ('tune_lgb_all_*.out', 'train_tabular.py lightgbm'),
           'ridge': ('tune_ridge_*.out', 'train_tabular.py ridge')}


def job_id(path) -> int:
    return int(re.search(r'_(\d+)\.out$', path.name).group(1))


def gpu_of(text: str) -> str:
    return 'NVIDIA H200' if 'H200' in text else 'GPU'


def neural_times() -> dict:
    out = {}
    for path in sorted(LOGS.glob('train_*.out'), key=job_id):
        if 'tiny' in path.name:
            continue
        text = path.read_text(errors='ignore')
        for run, body in re.findall(r'Training (\S+)\s+\(features=.*?\n(.*?)(?=\nTraining |\Z)',
                                    text, flags=re.S):
            m = re.search(r'Best val_loss=([-\d.]+|inf|nan)\s+Total time=([\d.]+)s', body)
            if not m or m.group(1) in ('inf', 'nan'):
                continue
            epochs = re.findall(r'Epoch\s+(\d+)/', body)
            out[run] = {'train_s': float(m.group(2)), 'epochs': int(epochs[-1]) if epochs else None,
                        'hardware': f'1 x {gpu_of(text)}', 'log': path.name}
    return out


def tabular_time(pattern: str, step: str) -> dict:
    path = sorted(LOGS.glob(pattern), key=job_id)[-1]
    text = path.read_text(errors='ignore')
    start = re.search(r'### (\d\d:\d\d:\d\d) python \S*' + re.escape(step), text).group(1)
    end = re.search(r'=== done \w+ \w+ +\d+ (\d\d:\d\d:\d\d)', text).group(1)
    cpus = re.search(r'cpus=(\d+)', text).group(1)
    fmt = '%H:%M:%S'
    s = (datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds() % 86400
    return {'train_s': s, 'epochs': None, 'hardware': f'{cpus} CPU cores', 'log': path.name}


def training_times() -> pd.DataFrame:
    cache = C.OUTPUT / 'training_time.csv'
    if not LOGS.exists():
        return pd.read_csv(cache).set_index('model')
    nt = neural_times()
    rows = {k: nt[r] for k, r in RUNS.items()}
    rows.update({k: tabular_time(*v) for k, v in TABULAR.items()})
    df = pd.DataFrame(rows).T
    df.index.name = 'model'
    df.to_csv(cache)
    return df


def hms(s: float) -> str:
    s = int(round(s))
    h, m = divmod(s // 60, 60)
    return f'{h} h {m:02d} min' if h else f'{m} min {s % 60:02d} s'


# ---- measure_inference_time
NEURAL = {'lstm', 'gluforecast', 'units', 'gluformer'}
N_WINDOWS, BATCH, WARMUP, REPEATS = 10_000, 1024, 2, 10


def cpu_model() -> str:
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return ' '.join(line.split(':', 1)[1].split())
    except OSError:
        pass
    return platform.processor() or platform.machine()


def windows(seed=0):
    rng = np.random.default_rng(seed)
    t0 = np.datetime64('2024-01-01T00:00').astype('datetime64[ns]').astype(np.int64)
    start = t0 + rng.integers(0, 365 * 288, N_WINDOWS) * 300_000_000_000
    ts = start[:, None] + np.arange(SEQ)[None, :] * 300_000_000_000
    cgm = np.clip(140 + np.cumsum(rng.normal(0, 3, (N_WINDOWS, SEQ)), axis=1), 40, 400)
    insulin = rng.exponential(0.05, (N_WINDOWS, SEQ))
    carbs = np.where(rng.random((N_WINDOWS, SEQ)) < 0.01, rng.uniform(10, 80, (N_WINDOWS, SEQ)), 0)
    return ts, cgm, insulin, carbs


def supp_tab_hyperparameters_neural():
    """Supplementary table: hyperparameters selected by Optuna for LSTM, UniTS and GluForecast,
    per input configuration, with the validation RMSE of the best trial.

    Reads <PAPER_HPARAMS_DIR>/<feature_set>/best_<model>.json and meta_<model>.json written by
    train/optuna_search.py (default train/optuna)."""
    element = 'supp_tab_hyperparameters_neural'
    body, trials = [], set()
    for i, (fam, lab) in enumerate(FAMILIES):
        if i:
            body.append(r'\midrule')
        for j, (fs, fs_lab) in enumerate(FEATURE_SETS):
            best = json.loads((C.HPARAMS_DIR / fs / f'best_{fam}.json').read_text())
            meta = json.loads((C.HPARAMS_DIR / fs / f'meta_{fam}.json').read_text())
            trials.add(meta['n_trials'])
            t = best['train']
            body.append(f'{lab if j == 0 else ""} & {fs_lab} & {sci(t["lr"])} & '
                        f'{sci(t["weight_decay"])} & {meta["best_rmse"]:.2f} \\\\')
    assert len(trials) == 1
    caption = (
        f'Learning rate and weight decay selected by Optuna for each neural model and input '
        f'configuration ({trials.pop()} trials per model and configuration, TPE sampler; search '
        r'space: learning rate and weight decay in $[10^{-5}, 10^{-3}]$, log scale; batch size '
        '256). Inputs: CGM, then CGM plus carbohydrates, insulin, or both. Val.\\ RMSE: RMSE '
        '(mg/dL) of the best trial on the validation participants, '
        'over all 12 horizons. Fixed architecture: LSTM 2 layers of 128 units, dropout 0.1; UniTS '
        'model dimension 128, 8 heads, 2 layers, patches of 16, 10 prompt tokens, dropout 0.1; '
        'GluForecast model dimension 128, 4 heads, 4 layers, dropout 0.1, time inputs.')
    header = [r'Model & Inputs & \shortstack{Learning\\rate} & \shortstack{Weight\\decay} & '
              r'\shortstack{Val.\\RMSE} \\']
    C.write_table_float(element, caption, 'llccc', header, body, wide=False, size=r'\footnotesize',
                        tabcolsep='3pt')


def supp_tab_hyperparameters_tabular():
    """Supplementary table: LightGBM parameters selected by Optuna and the Ridge penalty, per input
    configuration.

    Reads PAPER_TABULAR_HPARAMS, written by train/tune_tabular.py (default
    train/hparams/tabular.json)."""
    element = 'supp_tab_hyperparameters_tabular'
    d = json.loads(C.TABULAR_HPARAMS.read_text())
    lgb = {v: d['lightgbm'][v] for v, _ in VARIANTS}
    tune = {v: d['tuning'][f'lightgbm_{v}'] for v, _ in VARIANTS}
    ridge = d['ridge']
    body = [r'\multicolumn{5}{l}{\textit{LightGBM}} \\']
    for key, lab, f in ROWS:
        body.append(f'\\quad {lab} & ' + ' & '.join(f.format(lgb[v][key]) for v, _ in VARIANTS)
                    + r' \\')
    body.append(r'\quad Val.\ RMSE (mg/dL) & ' + ' & '.join(
        f'{tune[v]["best_validation_rmse"]:.2f}' for v, _ in VARIANTS) + r' \\')
    body += [r'\midrule', r'\textit{Ridge} $\alpha$ & ' + ' & '.join(
        f'{ridge[v]:.1f}' for v, _ in VARIANTS) + r' \\']
    t = tune['all']
    caption = (
        'Parameters of the tabular models for each input configuration (CGM, then CGM plus '
        'carbohydrates, insulin, or both). LightGBM: best of '
        f'{t["n_trials"]} Optuna trials (TPE, seed 42) fitted on a random 10\\% of the training '
        f'sequences ({C.tex_int(t["train_windows"])} windows); each trial fits the 15-, 30- and '
        '60-min horizons with early stopping (50 rounds) on the validation windows and is scored by '
        'their mean squared error (Val.\\ RMSE: its square root). Bagging frequency fixed to 1. '
        'Ridge: penalty chosen on a log grid of 15 values from $10^{-3}$ to $10^{4}$, on the full '
        'training windows, by validation error.')
    header = [' & CGM & + carbs & + insulin & \\shortstack{+ insulin\\\\+ carbs} \\\\']
    C.write_table_float(element, caption, '@{}lcccc@{}', header, body, wide=False,
                        size=r'\footnotesize', tabcolsep='3pt')


def supp_tab_model_complexity():
    """Supplementary table: number of parameters, FLOPs and MACs per forecast
    window, counted on the trained models used in the paper.

    Neural models: parameters of the torch module; FLOPs with
    torch.utils.flop_counter.FlopCounterMode on one 15-h window (batch 1). That
    counter does not see the fused LSTM kernel, so the LSTM layers are counted
    analytically (per step and layer: 4 gates x (input + hidden) x hidden MACs,
    plus the element-wise gate operations), and added to the counted FLOPs of the
    rest of the model. MACs = FLOPs / 2 for the matrix products (the counter counts
    2 FLOPs per multiply-accumulate). Ridge: coefficients and intercepts.
    LightGBM: tree ensemble, no parameter count; its size is given as trees and
    leaves.

    Checkpoints come from METABONET_CKPT_DIR (neural models) and METABONET_TABULAR_DIR
    (Ridge, LightGBM). Also writes paper/output/model_complexity.csv (read by
    paper/ablation.py supp_fig_ablation_gain_vs_parameters)."""
    rows = []
    for key, label, name in C.MODELS:
        if key in C.BASELINES:
            continue
        if key == 'ridge':
            p, f = ridge_counts()
        elif key == 'lightgbm':
            trees, leaves = lightgbm_size()
            rows.append({'model': key, 'label': label, 'params': np.nan, 'flops': np.nan,
                         'macs': np.nan, 'trees': trees, 'leaves': leaves})
            continue
        else:
            p, f = torch_counts(name)
        rows.append({'model': key, 'label': label, 'params': p, 'flops': f, 'macs': f / 2})
        print(label, p, f, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUTPUT / 'model_complexity.csv', index=False)
    body = []
    for r in df.itertuples():
        if r.model == 'lightgbm':
            body.append(f'{r.label} & -- & -- & -- \\\\')
        else:
            body.append(f'{r.label} & {human(r.params)} & {human(r.flops)} & {human(r.macs)} \\\\')
    lg = df[df['model'] == 'lightgbm'].iloc[0]
    caption = (
        'Model size and computational cost of one forecast (one 15-h input window, 12 horizons), '
        'for the versions used in the main comparison (CGM, insulin and carbohydrates; Gluformer: '
        'CGM only). Params: trainable parameters. FLOPs: floating-point operations per window '
        '(formulas of the PyTorch FLOP counter; LSTM layers counted analytically); MACs: '
        'multiply-accumulate '
        f'operations (FLOPs / 2). LightGBM is a tree ensemble ({C.tex_int(lg.trees)} trees with '
        f'{C.tex_int(lg.leaves)} leaves over the 12 horizon models) and has no parameter count. '
        'ZOH and LE have no learned parameters.')
    C.write_table_float('supp_tab_model_complexity', caption, 'lrrr',
                        [r'Model & Params & FLOPs & MACs \\'], body, size=r'\small')


def supp_tab_compute_time():
    """Supplementary table: training and inference time of every model, with the
    hardware used.

    Training time: read from the SLURM logs of the final training runs (PAPER_LOGS_DIR):
    - neural models: `Training <run>` ... `Total time=<s>` printed by train.train
      (training loop incl. validation, data loading excluded); for each run the
      latest log (highest job id) whose run finished with a finite validation loss;
      Gluformer-tiny logs are ignored (the paper uses the base Gluformer).
    - Ridge and LightGBM: wall time of the `train_tabular.py` step of their
      tuning job (from its start line to the end of the job; Ridge fits its four
      input sets in that step).
    The values found are cached in paper/output/training_time.csv, which is used
    when the logs are not available.
    Inference time: paper/output/inference_time_{cpu,cuda}.csv written by
    measure_inference_time."""
    tr = training_times()
    inf = {d: pd.read_csv(C.OUTPUT / f'inference_time_{d}.csv').set_index('model')
           for d in ('cpu', 'cuda') if (C.OUTPUT / f'inference_time_{d}.csv').exists()}
    body = []
    for i, (k, lab, name) in enumerate(C.MODELS):
        if k in C.BASELINES and C.MODELS[i - 1][0] not in C.BASELINES:
            body.append(r'\midrule')
        if k in tr.index:
            r = tr.loc[k]
            ep = f'{int(r.epochs)}' if pd.notna(r.epochs) else '--'
            cells = [hms(float(r.train_s)), ep, str(r.hardware).replace(' x ', r' $\times$ ')]
        else:
            cells = ['--', '--', '--']
        for d in ('cpu', 'cuda'):
            if d in inf and name in inf[d].index:
                q = inf[d].loc[name]
                v = q.s_per_1000_median
                cells.append(r'$<$0.001' if v < 0.001 else f'{v:.3g}')
            else:
                cells.append('--')
        body.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    cpu_hw = inf['cpu']['hardware'].iloc[0] if 'cpu' in inf else 'CPU'
    gpu_hw = inf['cuda']['hardware'].iloc[0] if 'cuda' in inf else 'GPU'
    header = [r' & \multicolumn{3}{c}{Training} & \multicolumn{2}{c}{Inference (s / 1{,}000 windows)} \\',
              r'\cmidrule(lr){2-4} \cmidrule(lr){5-6}',
              r'Model & Time & Epochs & Hardware & CPU & GPU \\']
    caption = (
        'Training and inference time of the versions used in the main comparison (CGM, insulin and '
        'carbohydrates; Gluformer: CGM only). Training: one run on the full training set (3{,}446{,}500 '
        'windows), early stopping on the validation loss (patience 5 epochs); time of the training '
        'loop including validation, without data loading and without hyperparameter search. Ridge '
        'and LightGBM: wall time of the final fit (Ridge: its four input configurations together). '
        f'Inference: median of 10 timed passes (after 2 warm-up passes) over 10{{,}}000 windows in '
        f'batches of 1{{,}}024, model call and feature building included; CPU: {cpu_hw}; GPU: '
        f'{gpu_hw} (neural models only). ZOH and LE need no training.')
    C.write_table_float('supp_tab_compute_time', caption, 'lrrlrr', header, body, wide=True,
                        size=r'\small')


def measure_inference_time(argv):
    """Inference time of every model, input to supp_tab_compute_time.

    Protocol: 10,000 synthetic 15-h windows (CGM, insulin and carbohydrates with
    realistic ranges; run time does not depend on the values), the wrapper's
    predict() as in the benchmark (model call + feature building, no data
    loading), batches of 1,024 windows. 2 warm-up passes, then 10 timed passes
    over the 10,000 windows; torch.cuda.synchronize() before each clock read on
    GPU; a fixed number of CPU threads. Writes one row per (model, device) with the
    median and interquartile range of the time per 1,000 windows, to
    paper/output/inference_time_<device>.csv.

    Checkpoints: METABONET_CKPT_DIR (neural models), METABONET_TABULAR_DIR (Ridge, LightGBM).
    """
    ap = argparse.ArgumentParser(prog='paper/compute.py measure_inference_time')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None,
                    help='default: paper/output/inference_time_<device>.csv')
    args = ap.parse_args(argv)
    args.out = args.out or C.OUTPUT / f'inference_time_{args.device}.csv'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(args.threads)
    from models.models import get_model

    data = windows()
    rows = []
    hw = (torch.cuda.get_device_name(0) if args.device == 'cuda'
          else f'{cpu_model()}, {args.threads} threads')
    for key, _, name in C.MODELS:
        if args.device == 'cuda' and key not in NEURAL:
            continue
        m = get_model(name, device=args.device)

        def one_pass():
            for i in range(0, N_WINDOWS, BATCH):
                m.predict(*(x[i:i + BATCH] for x in data))
            if args.device == 'cuda':
                torch.cuda.synchronize()

        for _ in range(WARMUP):
            one_pass()
        times = []
        for _ in range(REPEATS):
            t = time.perf_counter()
            one_pass()
            times.append(time.perf_counter() - t)
        per_k = np.array(times) / N_WINDOWS * 1000
        rows.append({'model': name, 'device': args.device, 'hardware': hw,
                     'threads': args.threads, 'batch': BATCH, 'windows': N_WINDOWS,
                     'repeats': REPEATS, 's_per_1000_median': np.median(per_k),
                     's_per_1000_q1': np.percentile(per_k, 25),
                     's_per_1000_q3': np.percentile(per_k, 75)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print('written', args.out)


ELEMENTS = [supp_tab_hyperparameters_neural,
            supp_tab_hyperparameters_tabular,
            supp_tab_model_complexity,
            supp_tab_compute_time]


if __name__ == '__main__':
    if sys.argv[1:2] == ['measure_inference_time']:
        os.environ.setdefault('OMP_NUM_THREADS', '8')
        measure_inference_time(sys.argv[2:])
    else:
        C.run(ELEMENTS)
