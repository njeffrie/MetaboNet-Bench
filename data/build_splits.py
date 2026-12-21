"""Build the participant splits of the benchmark.

The test set is MetaboNet's global test split (every row with is_test, i.e.
data/metabonet_public_test.parquet), scored as published. This script only
splits the remaining participants into training and validation.

Groups (a participant is always the pair (source_file, id)):

- test: every participant with at least one MetaboNet test row (is_test).
  Their test rows are never used for training or validation.
- validation: `val_frac` of the non-test participants of each dataset
  (early stopping and hyperparameter choice).
- train: every other non-test participant.

MetaboNet splits some test participants in time: their earlier rows are in
MetaboNet's train split (is_test False). --use_train_rows_of decides whether
those earlier rows go to our training set: 'all' (default, MetaboNet's own
train/test split) or 'none' (exclude every row of every test participant).
Validation participants are never drawn from test participants.

Outputs in --out_dir:
  participant_split.csv   source_file, id, group, n_rows, first/last date, ...
  split_summary.csv       participants and raw rows per group and dataset
  train_raw.parquet       raw MetaboNet rows of train (+ earlier train rows of
                          test participants, see above)
  validation_raw.parquet  raw rows of the validation participants

--metabonet can be given several times (MetaboNet's train and test files);
the files must share one schema. The raw parquets keep MetaboNet's columns,
so data/preprocess.py runs on them unchanged. The files are streamed in
record batches to keep memory low. The training scripts read the
preprocessed train and validation files with load_train_val.

Example:
  python data/build_splits.py \\
      --metabonet data/metabonet_public_train.parquet \\
      --metabonet data/metabonet_public_test.parquet \\
      --out_dir data/splits
"""
import sys
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.config import file_config  # noqa: E402
from data.windowing import load_preprocessed  # noqa: E402

KEYS = ['source_file', 'id']
GROUPS = ['train', 'validation', 'test']


def participant_table(paths: list[Path]) -> pd.DataFrame:
    """One row per participant: is_test, n_rows, first/last date."""
    tab = pa.concat_tables([pq.read_table(p, columns=KEYS + ['date', 'is_test']) for p in paths])
    tab = tab.set_column(tab.schema.get_field_index('id'), 'id', pc.cast(tab['id'], pa.string()))
    agg = tab.group_by(KEYS).aggregate([
        ('is_test', 'min'), ('is_test', 'max'), ('date', 'count'),
        ('date', 'min'), ('date', 'max')]).to_pandas()
    agg = agg.rename(columns={'date_count': 'n_rows', 'date_min': 'first_date',
                              'date_max': 'last_date'})
    # MetaboNet splits some participants in time (rows in both train and test).
    # Any participant with a test row counts as a test participant and is
    # never used for training.
    agg['is_test'] = agg.pop('is_test_max').astype(bool)
    agg['mixed_split'] = agg['is_test'] & ~agg.pop('is_test_min').astype(bool)
    first_test = (tab.filter(pc.equal(tab['is_test'], True)).group_by(KEYS)
                  .aggregate([('date', 'min')]).to_pandas()
                  .rename(columns={'date_min': 'first_test_date'}))
    agg = agg.merge(first_test, on=KEYS, how='left')
    return agg.sort_values(KEYS).reset_index(drop=True)


def pick_per_dataset(df: pd.DataFrame, frac: float, rng: np.random.Generator) -> pd.Index:
    """Index of round(frac * n) participants drawn at random in each dataset."""
    picked = []
    for _, g in df.groupby('source_file', sort=True):
        k = int(round(frac * len(g)))
        if k:
            picked.extend(rng.choice(g.index.to_numpy(), size=k, replace=False))
    return pd.Index(sorted(picked))


def assign_groups(pt: pd.DataFrame, val_frac: float, seed: int) -> pd.DataFrame:
    pt = pt.copy()
    pt['group'] = np.where(pt['is_test'], 'test', 'train')
    rng = np.random.default_rng(seed)
    pt.loc[pick_per_dataset(pt[pt['group'] == 'train'], val_frac, rng), 'group'] = 'validation'
    return pt


def write_subsets(paths: list[Path], pt: pd.DataFrame, out_dir: Path, batch_size: int = 2_000_000):
    """Stream the MetaboNet files once and write the raw rows of train and validation."""
    key = lambda df: (df['source_file'] + '\x1f' + df['id']).tolist()  # noqa: E731
    train_keys = pa.array(key(pt[pt['group'] == 'train']), type=pa.string())
    prefix_keys = pa.array(key(pt[pt['train_rows_used']]), type=pa.string())
    val_keys = pa.array(key(pt[pt['group'] == 'validation']), type=pa.string())
    writers, rows = {}, {'train': 0, 'validation': 0}
    batches = (b for p in paths for b in pq.ParquetFile(p).iter_batches(batch_size=batch_size))
    for batch in batches:
        tab = pa.Table.from_batches([batch])
        k = _keys(tab)
        masks = {
            'train': pc.or_(pc.is_in(k, value_set=train_keys),
                            pc.and_(pc.is_in(k, value_set=prefix_keys),
                                    pc.equal(tab['is_test'], False))),
            'validation': pc.is_in(k, value_set=val_keys),
        }
        for name, m in masks.items():
            sub = tab.filter(m)
            if sub.num_rows == 0:
                continue
            if name not in writers:
                writers[name] = pq.ParquetWriter(out_dir / f'{name}_raw.parquet', tab.schema,
                                                 compression='zstd')
            writers[name].write_table(sub)
            rows[name] += sub.num_rows
    for w in writers.values():
        w.close()
    return rows


def _keys(tab: pa.Table) -> pa.Array:
    return pc.binary_join_element_wise(pc.cast(tab['source_file'], pa.string()),
                                       pc.cast(tab['id'], pa.string()), '\x1f')


def check_outputs(pt: pd.DataFrame, out_dir: Path):
    """Leakage assertions, read back from the written files."""
    def participants(name):
        tab = pq.read_table(out_dir / f'{name}_raw.parquet', columns=KEYS)
        return set(pc.unique(_keys(tab)).to_pylist())

    key = lambda df: set(df['source_file'] + '\x1f' + df['id'])  # noqa: E731
    test_pt = pt[pt['is_test']]
    test = key(test_pt)
    excluded = key(test_pt[~test_pt['train_rows_used']])
    train, val = participants('train'), participants('validation')
    assert not train & excluded, f'{len(train & excluded)} excluded test participants in train'
    assert not val & test, f'{len(val & test)} MetaboNet test participants in validation'
    assert not train & val, 'validation shares participants with train'
    for name in ('train', 'validation'):
        n_test_rows = pc.sum(pq.read_table(out_dir / f'{name}_raw.parquet', columns=['is_test'])['is_test']).as_py()
        assert not n_test_rows, f'{n_test_rows} MetaboNet test rows in {name}'
    # MetaboNet train rows of test participants must all precede their test rows.
    prefix = test_pt[test_pt['train_rows_used']]
    if len(prefix):
        tab = pq.read_table(out_dir / 'train_raw.parquet', columns=KEYS + ['date'])
        k = _keys(tab)
        pk = pa.array((prefix['source_file'] + '\x1f' + prefix['id']).tolist())
        firsts = pa.array(prefix['first_test_date'].astype('datetime64[ns]')).cast(tab['date'].type)
        row_first = pc.take(firsts, pc.index_in(k, value_set=pk))
        late = pc.fill_null(pc.greater_equal(tab['date'], row_first), False)
        assert not pc.sum(late).as_py(), 'train rows of a test participant at/after its first test row'
    print('Assertions passed: no MetaboNet test row in train or validation; '
          f'{len(train & test)} test participants contribute their earlier MetaboNet train rows '
          f'(all before their first test row); no test participant in validation ({len(val)}); '
          f'validation disjoint from train ({len(train)}).')


def load_train_val(train_path, val_path):
    """Read the preprocessed train and validation parquets (data/windowing.py).

    Fails if they share a participant (DatasetName, PtID) or were preprocessed
    with different configurations.
    """
    if file_config(train_path) != file_config(val_path):
        raise ValueError(f'{train_path} and {val_path} were preprocessed with different '
                         'configurations')
    train, val = load_preprocessed(train_path), load_preprocessed(val_path)
    shared = _participants(train) & _participants(val)
    if shared:
        raise ValueError(f'{len(shared)} participants are in both {train_path} and {val_path}')
    return train, val


def sample_sequences(df, fraction, seed):
    """A random fraction of whole sequences (SequenceID), never single rows."""
    if not 0 < fraction <= 1:
        raise ValueError(f'fraction must be in (0, 1], got {fraction}')
    if fraction == 1:
        return df
    ids = df['SequenceID'].unique()
    keep = np.random.default_rng(seed).choice(
        ids, size=max(1, int(round(fraction * len(ids)))), replace=False)
    return df[df['SequenceID'].isin(keep)]


def _participants(df):
    pairs = df[['DatasetName', 'PtID']].astype(str).drop_duplicates()
    return set(zip(pairs['DatasetName'], pairs['PtID']))


@click.command()
@click.option('--metabonet', type=click.Path(exists=True, path_type=Path), required=True, multiple=True,
              help='MetaboNet parquet file(s) with is_test; repeat for the train and test files.')
@click.option('--out_dir', type=click.Path(path_type=Path), default=Path('data/splits'), show_default=True)
@click.option('--val_frac', default=0.15, show_default=True)
@click.option('--seed', default=42, show_default=True)
@click.option('--use_train_rows_of', type=click.Choice(['all', 'none']), default='all',
              show_default=True, help="Whether the MetaboNet train rows (is_test False) of MetaboNet "
              "test participants go to training.")
@click.option('--participants_only', is_flag=True, help='Write the CSV files only, not the raw parquets.')
def main(metabonet, out_dir, val_frac, seed, use_train_rows_of, participants_only):
    out_dir.mkdir(parents=True, exist_ok=True)
    metabonet = list(metabonet)
    schemas = [pq.read_schema(p) for p in metabonet]
    if any(not s_.equals(schemas[0], check_metadata=False) for s_ in schemas):
        raise ValueError('the --metabonet files do not share one schema')
    pt = assign_groups(participant_table(metabonet), val_frac, seed)
    pt['train_rows_used'] = pt['mixed_split'] & (use_train_rows_of == 'all')
    print(f"MetaboNet test participants: {pt['is_test'].sum()}; {pt['mixed_split'].sum()} also have "
          f"MetaboNet train rows; those of {pt['train_rows_used'].sum()} go to training "
          f"(--use_train_rows_of {use_train_rows_of})")
    cols = KEYS + ['group', 'n_rows', 'first_date', 'last_date', 'is_test',
                   'mixed_split', 'first_test_date', 'train_rows_used']
    pt[cols].to_csv(out_dir / 'participant_split.csv', index=False)

    summary = (pt.groupby(['source_file', 'group'])
               .agg(participants=('id', 'size'), raw_rows=('n_rows', 'sum'))
               .unstack('group', fill_value=0).reindex(columns=GROUPS, level=1, fill_value=0))
    summary.loc['total'] = summary.sum()
    summary.to_csv(out_dir / 'split_summary.csv')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary['participants'])

    if participants_only:
        return
    rows = write_subsets(metabonet, pt, out_dir)
    print('Raw rows written:', rows)
    check_outputs(pt, out_dir)


if __name__ == '__main__':
    main()
