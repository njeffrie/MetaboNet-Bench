"""Preprocess a MetaboNet parquet: stages 1 and 2 of data/preprocessing.yaml.

Stage 1, datasets and participants (dataset_processors/metabonet.py).
Stage 2, continuous series (here), per participant:

- one row every 5 min from the first to the last record;
- CGM gaps up to cgm_max_interpolation_minutes are linearly interpolated;
  longer gaps stay missing and split the series into sequences
  (SequenceID), so a window cut from one sequence has no missing CGM
  (rule 1 of window selection, data/windowing.py);
- missing insulin and carbs are set to 0, carbs are clipped to
  [0, carbs_max_grams].

Sequences shorter than one window are dropped. Two columns are added for
window selection and scoring:

    CGMObserved       True for a real CGM reading, False if interpolated
    MinutesSinceMeal  minutes since the participant's latest carbs > 0
                      (infinite before the first one)

The configuration is stored in the parquet's metadata (data/config.py) and
the counts after each step are written next to it, as <output>.json.
"""
import json
import sys
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.config import METADATA_KEY, load_config  # noqa: E402
from data.dataset_processors import metabonet  # noqa: E402
from data.windowing import STEP, WINDOW_LEN  # noqa: E402

OUTPUT_COLUMNS = ['PtID', 'DataDtTm', 'CGM', 'CGMObserved', 'Insulin', 'Carbs',
                  'MinutesSinceMeal', 'SequenceID', 'DatasetName']


def grid_participant(rows: pd.DataFrame, max_missing: int, carbs_max: float) -> pd.DataFrame:
    """Stage 2 for one participant; SequenceID numbers its sequences from 0."""
    grid = pd.DataFrame({'DataDtTm': pd.date_range(rows['DataDtTm'].min(),
                                                   rows['DataDtTm'].max(), freq='5min')})
    p = grid.merge(rows, on='DataDtTm', how='left')
    p['PtID'] = rows['PtID'].iloc[0]
    p['DatasetName'] = rows['DatasetName'].iloc[0]

    p['Insulin'] = p['Insulin'].fillna(0.0)
    p['Carbs'] = p['Carbs'].fillna(0.0).clip(0.0, carbs_max)
    last_meal = p['DataDtTm'].where(p['Carbs'] > 0).ffill()
    p['MinutesSinceMeal'] = ((p['DataDtTm'] - last_meal).dt.total_seconds() / 60
                             ).fillna(np.inf).to_numpy(np.float32)

    # Interpolate CGM only inside gaps of at most max_missing readings
    # bookended by real readings; longer gaps stay empty and split the series.
    nan = p['CGM'].isna()
    p['CGMObserved'] = ~nan
    long_gap = nan & (nan.groupby((~nan).cumsum()).transform('sum') > max_missing)
    if max_missing:
        p['CGM'] = p['CGM'].interpolate(method='linear', limit_direction='forward',
                                        limit=max_missing, limit_area='inside').mask(long_gap)
    has_cgm = p['CGM'].notna()
    p['SequenceID'] = (has_cgm & ~has_cgm.shift(1, fill_value=False)).cumsum() - 1
    return p[has_cgm]


def write_preprocessed(df: pd.DataFrame, path, config: dict) -> None:
    """Write preprocessed rows with their configuration in the parquet metadata."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           METADATA_KEY: json.dumps(config)})
    pq.write_table(table, path, compression='zstd')


class DatsetPreprocessor:
    """Preprocess one MetaboNet parquet (raw columns) into model-ready rows."""

    def __init__(self, ds_path: str, config: dict):
        self.dataset_path = ds_path
        self.config = config
        self.dataset, self.attrition = self.load_data()

    def load_data(self):
        """Stage 1: datasets and participants."""
        return metabonet.preprocess(self.dataset_path, self.config)

    def interpolate_data(self):
        """Stage 2: continuous series (see the module docstring)."""
        series = self.config['continuous_series']
        gap = series['cgm_max_interpolation_minutes']
        if gap % 5 or gap < 5:
            raise ValueError('cgm_max_interpolation_minutes must be a multiple of 5, at least 5')
        max_missing = gap // 5 - 1  # 5 min: readings 5 min apart, nothing to fill
        parts, next_id, grid_windows = [], 0, 0
        for _, rows in tqdm(self.dataset.groupby(['DatasetName', 'PtID'], sort=True)):
            # Hourly windows on the participant's whole grid, before any rule.
            n_grid = (rows['DataDtTm'].max() - rows['DataDtTm'].min()) // pd.Timedelta('5min') + 1
            grid_windows += max(0, (n_grid - WINDOW_LEN) // STEP + 1)
            p = grid_participant(rows, max_missing, series['carbs_max_grams'])
            if p.empty:  # no CGM reading at all
                continue
            p['SequenceID'] += next_id
            next_id = int(p['SequenceID'].max()) + 1
            parts.append(p[OUTPUT_COLUMNS])
        ds = pd.concat(parts, ignore_index=True)
        self.attrition.append({'step': f'5-min grid, CGM gaps <= {gap} min interpolated',
                               **metabonet.counts(ds),
                               'sequences': int(ds['SequenceID'].nunique()),
                               'grid_windows': int(grid_windows)})
        length = ds.groupby('SequenceID')['SequenceID'].transform('size')
        self.dataset = ds[length >= WINDOW_LEN].reset_index(drop=True)
        self.attrition.append({'step': f'sequences of at least {WINDOW_LEN} steps',
                               **metabonet.counts(self.dataset),
                               'sequences': int(self.dataset['SequenceID'].nunique())})

    def save_data(self, output_path=None):
        if output_path is None:
            split = 'test' if 'test' in str(self.dataset_path) else 'train'
            output_path = Path(self.dataset_path).parent / f'metabonet_{split}.parquet'
        write_preprocessed(self.dataset, output_path, self.config)
        Path(f'{output_path}.json').write_text(json.dumps(
            {'config': self.config, 'attrition': self.attrition}, indent=2))
        return output_path


@click.command()
@click.option('--force',
              is_flag=True,
              help='Unused; kept for compatibility')
@click.option('--path_to_dataset',
              type=str,
              default='metabonet_public_test.parquet',
              help='Path to the dataset to preprocess')
@click.option('--output_path',
              type=str,
              default=None,
              help='Where to write the preprocessed parquet (default: '
                   'metabonet_test.parquet or metabonet_train.parquet next to the input)')
@click.option('--config',
              type=str,
              default=None,
              help='Preprocessing configuration (default: data/preprocessing.yaml)')
def main(force: bool = False, path_to_dataset: str = 'metabonet_public_test.parquet',
         output_path: str = None, config: str = None):
    cgm_dataset = DatsetPreprocessor(path_to_dataset, load_config(config))
    cgm_dataset.interpolate_data()
    output_path = cgm_dataset.save_data(output_path)
    print(f"Preprocessed {path_to_dataset} into {output_path}")


if __name__ == "__main__":
    main()
