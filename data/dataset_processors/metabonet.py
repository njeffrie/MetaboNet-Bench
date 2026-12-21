"""Stage 1 of preprocessing: datasets and participants.

Loads a MetaboNet parquet and removes whole datasets and whole participants
(data/preprocessing.yaml, datasets_and_participants). No other row is removed
here: missing insulin and carbs stay NaN for stage 2 (data/preprocess.py).
"""
import pandas as pd

RAW_COLUMNS = ['CGM', 'insulin', 'carbs', 'id', 'date', 'source_file',
               'insulin_delivery_device', 'insulin_delivery_modality']


def counts(df: pd.DataFrame) -> dict:
    """Datasets, participants and rows of a frame, for the attrition table."""
    return {'datasets': int(df['DatasetName'].nunique()),
            'participants': int(df.groupby(['DatasetName', 'PtID']).ngroups),
            'rows': int(len(df))}


def preprocess(ds_path: str, config: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Load a MetaboNet parquet and apply the exclusions of stage 1.

    - exclude_datasets_without_carbs: drop every dataset with no carbs > 0 on
      any row (a dataset holding only zeros has no carbohydrate entry).
    - exclude_mdi_participants: drop every participant with a row flagged MDI
      (device "Multiple Daily Injections" or modality "MDI"). An unknown
      delivery method is not MDI.

    Returns (rows, attrition): rows has columns PtID, DataDtTm (floored to
    5 min), CGM, Insulin, Carbs, DatasetName; attrition lists the counts after
    loading and after each exclusion.
    """
    rules = config['datasets_and_participants']
    df = pd.read_parquet(ds_path, columns=RAW_COLUMNS)
    df = df.rename(columns={'id': 'PtID', 'date': 'DataDtTm', 'insulin': 'Insulin',
                            'carbs': 'Carbs', 'source_file': 'DatasetName'})
    df = df[df['DataDtTm'].notna() & df['PtID'].notna()].copy()
    df['PtID'] = df['PtID'].astype(str)
    df['DatasetName'] = df['DatasetName'].astype(str)
    df['DataDtTm'] = pd.to_datetime(df['DataDtTm']).dt.floor('5min')
    for c in ('CGM', 'Insulin', 'Carbs'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values(['DatasetName', 'PtID', 'DataDtTm'])
    dup = df.duplicated(['DatasetName', 'PtID', 'DataDtTm'])
    if dup.any():
        raise ValueError(f'{int(dup.sum())} rows share a 5-min slot with another row of the same '
                         'participant; the 5-min grid assumes one row per slot.')
    attrition = [{'step': 'loaded', **counts(df)}]

    if rules['exclude_datasets_without_carbs']:
        df = df[(df['Carbs'] > 0).groupby(df['DatasetName']).transform('any')]
        attrition.append({'step': 'datasets without carbs excluded', **counts(df)})

    if rules['exclude_mdi_participants']:
        is_mdi = ((df['insulin_delivery_device'] == 'Multiple Daily Injections')
                  | (df['insulin_delivery_modality'] == 'MDI')).fillna(False)
        df = df[~is_mdi.groupby([df['DatasetName'], df['PtID']]).transform('any')]
        attrition.append({'step': 'MDI participants excluded', **counts(df)})

    df = df.reset_index(drop=True)
    return df[['PtID', 'DataDtTm', 'CGM', 'Insulin', 'Carbs', 'DatasetName']], attrition
