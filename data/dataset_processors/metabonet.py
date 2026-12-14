import pandas as pd
import numpy as np
import os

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
    df = df.sort_values(['DatasetName', 'PtID', 'DataDtTm'])

    # Drop datasets with no carbohydrate entries.
    df = df[df.groupby('DatasetName')['Carbs'].transform('count') > 0]

    df['DataDtTm'] = pd.to_datetime(df['DataDtTm'])
    df['DataDtTm'] = df['DataDtTm'].dt.floor('5min')
    df['CGM'] = pd.to_numeric(df['CGM'], errors='coerce')
    df['Insulin'] = pd.to_numeric(df['Insulin'], errors='coerce')
    df['Carbs'] = pd.to_numeric(df['Carbs'], errors='coerce')
    # Drop rows flagged MDI by either column. Compare positively and fill
    # missing values so unknown delivery method is kept, not silently dropped.
    is_mdi = ((df['insulin_delivery_device'] == 'Multiple Daily Injections')
              | (df['insulin_delivery_modality'] == 'MDI'))
    df = df[~is_mdi.fillna(False)]
    df['Carbs'] = df['Carbs'].clip(lower=0.0, upper=200.0)

    df = df.reset_index(drop=True)
    return df[['PtID', 'DataDtTm', 'CGM', 'Insulin', 'Carbs', 'DatasetName']]
