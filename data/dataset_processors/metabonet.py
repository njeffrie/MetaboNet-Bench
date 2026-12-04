import pandas as pd
import numpy as np
import os

GROUP_COLS = ['DatasetName', 'PtID']


def fill_nan_with_zero_within_horizon(df, time_col, target_col, horizon):
    """Zero-fill NaNs within `horizon` after a real value of the same patient.

    `df` must be sorted by time within each patient. The last real value is
    tracked per patient so one patient's records never license another's fill.
    """
    t = df[time_col]
    s = df[target_col]
    groups = [df[c] for c in GROUP_COLS]
    last = t.where(s.notna()).groupby(groups, sort=False).ffill()
    out = df.copy()
    out.loc[s.isna() & (t - last <= pd.Timedelta(horizon)), target_col] = 0
    return out

def preprocess(ds_path: str):
    """
    Preprocess the MetaBonet dataset from parquet file.

    Args:
        ds_path: Path to the dataset (should contain metabonet_public_2025.parquet)

    Returns:
        DataFrame with columns: PtID, DataDtTm, CGM, Insulin
    """
    df = pd.read_parquet(ds_path, columns = ['CGM', 'insulin', 'carbs', 'id', 'date', 'source_file', 'insulin_delivery_device', 'insulin_delivery_modality'])
    df = df.rename(columns = {'id': 'PtID', 'date': 'DataDtTm', 'insulin': 'Insulin', 'carbs': 'Carbs', 'source_file': 'DatasetName'})
    df = df[df['DataDtTm'].notna()]
    df = df[df['PtID'].notna()]

    df['DataDtTm'] = pd.to_datetime(df['DataDtTm'])
    # Drop rows flagged MDI by either column. Compare positively and fill
    # missing values so unknown delivery method is kept, not silently dropped.
    is_mdi = ((df['insulin_delivery_device'] == 'Multiple Daily Injections')
              | (df['insulin_delivery_modality'] == 'MDI'))
    df = df[~is_mdi.fillna(False)]
    # Sort before filling: the fill looks back in time within each patient.
    df = df.sort_values(GROUP_COLS + ['DataDtTm']).reset_index(drop=True)

    df = fill_nan_with_zero_within_horizon(
        df, time_col='DataDtTm', target_col='Insulin', horizon='1h')
    df = fill_nan_with_zero_within_horizon(
        df, time_col='DataDtTm', target_col='Carbs', horizon='6h')
    df = df[df['Insulin'].notna() & df['Carbs'].notna()]

    df['DataDtTm'] = df['DataDtTm'].dt.floor('5min')
    for col in ['CGM', 'Insulin', 'Carbs']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['Carbs'] = df['Carbs'].clip(lower=0.0, upper=200.0)
    df = df.reset_index(drop=True)
    return df[['PtID', 'DataDtTm', 'CGM', 'Insulin', 'Carbs', 'DatasetName']]
