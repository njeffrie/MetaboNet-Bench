from tqdm import tqdm
import pandas as pd
import numpy as np
import click
from pathlib import Path
from dataset_processors import metabonet


class DatsetPreprocessor:
    """
    Class to preprocess datasets.

    Converts text files to prepared datasets for training and testing.
    """

    def __init__(self, ds_path: str):
        self.dataset_path = ds_path
        self.dataset = self.load_data()

    def load_data(self):
        return metabonet.preprocess(self.dataset_path)

    def interpolate_data(self, max_gap_minutes: int = 20):
        patient_ids = self.dataset['PtID'].unique()
        ds = pd.DataFrame()

        sequence_id = 0
        for ds_name, ds_data in self.dataset.groupby('DatasetName'):
            for patient_id in tqdm(ds_data['PtID'].unique()):
                # Get data for the specified patient.
                patient_data = ds_data[ds_data['PtID'] == patient_id]
                start_time = patient_data['DataDtTm'].min()
                end_time = patient_data['DataDtTm'].max()
                sequence_times = pd.date_range(start_time, end_time, freq='5min')
                patient_data = patient_data.merge(
                    pd.DataFrame({'DataDtTm': sequence_times}),
                    on='DataDtTm',
                    how='outer').sort_values('DataDtTm').reset_index(drop=True)
                patient_data['Insulin'] = patient_data['Insulin'].fillna(value=0.0)
                patient_data['Carbs'] = patient_data['Carbs'].fillna(value=0.0)
                patient_data['PtID'] = patient_data['PtID'].ffill()
                patient_data['DatasetName'] = ds_name

                # Interpolate CGM but only fill gaps of at most 20 minutes bookended by valid data.
                nan = patient_data['CGM'].isna()
                gap = nan & (nan.groupby((~nan).cumsum()).transform('sum') > 4)
                patient_data['CGM'] = patient_data['CGM'].interpolate(
                    method='linear',
                    limit_direction='forward',
                    limit=4,
                    limit_area='inside')
                patient_data['CGM'] = patient_data['CGM'].mask(gap)

                # Flag the window starts to keep: no zero-insulin run over 2 h
                # in the 180-step input, and a carb > 0 in the 24 h before
                # the prediction starts.
                dry = (patient_data['Insulin'] == 0).rolling(25).sum() == 25
                fed = patient_data['Carbs'].gt(0).rolling(288, min_periods=1)
                patient_data['Keep'] = (
                    (dry.rolling(156).max().shift(-179) == 0)
                    & (fed.max().shift(-179) > 0))

                # Find sequences of non-missing CGM data and number them.
                is_not_nan = patient_data['CGM'].notna()
                starts = is_not_nan & (~is_not_nan.shift(1, fill_value=False))
                patient_data['SequenceID'] = starts.cumsum() - 1 + sequence_id

                sequence_id = patient_data['SequenceID'].max() + 1
                patient_data = patient_data[patient_data['CGM'].notna()]

                ds = pd.concat([
                    ds, patient_data[[
                        'PtID', 'DataDtTm', 'CGM', 'Insulin', 'Carbs', 'SequenceID', 'DatasetName', 'Keep'
                    ]]
                ])
        # Filter out sequences shorter than 192 samples
        seq_counts = ds.groupby('SequenceID').size()
        valid_sequences = seq_counts[seq_counts >= 192].index
        self.dataset = ds[ds['SequenceID'].isin(valid_sequences)]


    def save_data(self):
        split = 'test' if 'test' in self.dataset_path else 'train'
        output_path = Path(self.dataset_path).parent / f'metabonet_{split}.parquet'
        self.dataset.to_parquet(
            output_path,
            engine="pyarrow",
            compression="zstd",
            index=False)


@click.command()
@click.option('--force',
              is_flag=True,
              help='Force re-download and preprocess the dataset')
@click.option('--path_to_dataset',
              type=str,
              default='metabonet_public_test.parquet',
              help='Path to the dataset to preprocess')
def main(force: bool = False, path_to_dataset: str = 'metabonet_public_test.parquet'):
    cgm_dataset = DatsetPreprocessor(path_to_dataset)
    cgm_dataset.interpolate_data()
    cgm_dataset.save_data()
    print(f"Preprocessed {path_to_dataset} dataset")


if __name__ == "__main__":
    main()
