from pathlib import Path

import numpy as np
import pandas as pd
import torch


METADATA_COLS = {
    'dataset',
    'DatasetName',
    'Dataset',
    'source_file',
    'patient_id',
    'timestamp',
    'label',
    'horizon',
    'subject_split_across_traintest',
}


def prediction_columns(df):
    return [c for c in df.columns if c not in METADATA_COLS and c not in {'model', 'prediction'}]


def rmse(pred, label):
    return np.sqrt(np.mean((pred - label) ** 2))


def mard(pred, label):
    return np.mean(np.abs(pred - label) / np.abs(label)) * 100


def model_result_files(results_dir):
    """The <model>_results.parquet files written by benchmark.py in results_dir.

    combined_results*.parquet files written in the same folder are skipped.
    """
    return [path for path in sorted(Path(results_dir).glob('*_results.parquet'))
            if not path.name.startswith('combined_results')]


def load_results(input_path):
    input_path = Path(input_path)
    if input_path.is_dir():
        frames = []
        for path in model_result_files(input_path):
            df = pd.read_parquet(path)
            if 'model' not in df.columns:
                df['model'] = path.stem.replace('_results', '')
            frames.append(df)
        if not frames:
            raise ValueError(f'No *_results.parquet files found in {input_path}')
        return pd.concat(frames, ignore_index=True)
    return pd.read_parquet(input_path)


def iter_model_frames(df):
    if {'model', 'prediction'} <= set(df.columns):
        for model, model_df in df.groupby('model', sort=True):
            yield model, model_df, 'prediction'
    else:
        cols = prediction_columns(df)
        if not cols:
            raise ValueError('Expected long-form model/prediction columns or wide model columns.')
        for model in sorted(cols):
            yield model, df, model


def resolve_device(device):
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA was requested, but torch.cuda.is_available() is false')
    return device


def bootstrap_mean_ci(values, n_bootstrap, ci, rng, seed, device, batch_size,
                      transform=lambda x: x):
    values = np.asarray(values, dtype=np.float64)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    if device.startswith('cuda'):
        values_t = torch.as_tensor(values, dtype=torch.float32, device=device)
        gen = torch.Generator(device=device).manual_seed(seed)
        for start in range(0, n_bootstrap, batch_size):
            end = min(start + batch_size, n_bootstrap)
            idx = torch.randint(0, len(values), (end - start, len(values)),
                                device=device, generator=gen)
            samples[start:end] = values_t[idx].mean(dim=1).detach().cpu().numpy()
    else:
        for start in range(0, n_bootstrap, batch_size):
            end = min(start + batch_size, n_bootstrap)
            idx = rng.integers(0, len(values), size=(end - start, len(values)))
            samples[start:end] = values[idx].mean(axis=1)
    alpha = (100 - ci) / 2
    estimate = transform(values.mean())
    lower, upper = transform(np.percentile(samples, [alpha, 100 - alpha]))
    return float(estimate), float(lower), float(upper)


# Diabetes Technology Society error grid, zone boundaries from Klonoff et al. 2024,
# J Diabetes Sci Technol 18(6):1346-1361, Supplemental Appendix 2, Table A1.
# Upper boundary k (prediction above reference): pred = flat for ref <= 50,
# else slope * (ref - 50) + flat.
DTS_UPPER = [(60.0, 540 / 450), (86.5, 513.5 / 297), (124.0, 476 / 191), (179.0, 421 / 117)]
# Lower boundary k (prediction below reference): none for ref <= ref0,
# else slope * (ref - ref0) + 50.
DTS_LOWER = [(62.5, 430 / 537.5), (97.5, 257 / 502.5), (153.0, 147 / 447), (238.0, 76 / 362)]


def dts_zones(labels, predictions):
    """DTS error grid zone (A..E) of every (reference, prediction) pair.

    Each boundary crossed, above or below the reference, moves the pair one
    zone away from A.
    """
    r, p = (np.asarray(x, dtype=np.float64).ravel() for x in (labels, predictions))
    k = np.zeros(r.shape, dtype=int)
    for (flat, up), (ref0, low) in zip(DTS_UPPER, DTS_LOWER):
        upper = np.where(r <= 50, flat, up * (r - 50) + flat)
        lower = np.where(r <= ref0, 0.0, low * (r - ref0) + 50)
        k += (p > upper) | (p < lower)
    return np.array(list('ABCDE'))[k]


def cluster_ids(df):
    """Participant code per row: (dataset, patient_id), as patient ids repeat across datasets."""
    if 'dataset' in df.columns:
        keys = df['dataset'].astype(str) + '/' + df['patient_id'].astype(str)
    else:
        keys = df['patient_id'].astype(str)
    return pd.factorize(keys)[0]


def participant_weights(n_groups, n_bootstrap, seed):
    """How many times each participant is drawn in each resample, (n_bootstrap, n_groups)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups),
                           size=n_bootstrap).astype(np.float64)


def cluster_bootstrap_mean_ci(values, clusters, n_bootstrap, ci, seed,
                              transform=lambda x: x):
    """Bootstrap CI of the pooled mean of values, resampling whole participants.

    Each resample draws as many participants as there are, with replacement,
    and recomputes sum(values) / count over their rows. The estimate is the
    same pooled mean as bootstrap_mean_ci; only the CI differs, because the
    predictions of one participant are not independent.
    """
    values = np.asarray(values, dtype=np.float64)
    codes = pd.factorize(np.asarray(clusters))[0]
    n_groups = int(codes.max()) + 1
    sums = np.bincount(codes, weights=values, minlength=n_groups)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    weights = participant_weights(n_groups, n_bootstrap, seed)
    samples = (weights @ sums) / (weights @ counts)
    alpha = (100 - ci) / 2
    estimate = transform(values.mean())
    lower, upper = transform(np.percentile(samples, [alpha, 100 - alpha]))
    return float(estimate), float(lower), float(upper)
