from tqdm import tqdm
import pandas as pd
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

    def interpolate_data(self, max_gap_minutes: int = 30):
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

                # The regrid leaves DatasetName unset on inserted timestamps.
                patient_data['DatasetName'] = ds_name

                # Interpolate CGM only across gaps of at most max_gap_minutes
                # that are bookended by valid data; longer gaps stay missing.
                cgm = patient_data['CGM']
                missing = cgm.isna()
                run_length = missing.groupby(
                    (~missing).cumsum()).transform('sum')
                short_gap = missing & (run_length <= max_gap_minutes // 5)
                patient_data['CGM'] = cgm.where(
                    ~short_gap, cgm.interpolate(limit_area='inside'))

                # Number runs of non-missing CGM, continuing after the IDs
                # already handed out so no two patients share a SequenceID.
                is_not_nan = patient_data['CGM'].notna()
                starts = is_not_nan & (~is_not_nan.shift(1, fill_value=False))
                patient_data['SequenceID'] = starts.cumsum() - 1 + sequence_id
                sequence_id += int(starts.sum())
                patient_data = patient_data[patient_data['CGM'].notna()]

                ds = pd.concat([
                    ds, patient_data[[
                        'PtID', 'DataDtTm', 'CGM', 'Insulin', 'Carbs', 'SequenceID', 'DatasetName'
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
