# Training (feature ablation)

Scripts for Optuna search and training LSTM, UniTS, GluForecast, and Gluformer on MetaboNet with different input feature sets.

## Prerequisites

From the repository root, install dependencies ([requirements.txt](../requirements.txt)) and download the MetaboNet train and test splits from [metabo-net.org](https://metabo-net.org/).

## Workflow

1. Place the splits at `data/metabonet_public_train.parquet` and
   `data/metabonet_public_test.parquet`.

2. Split participants into train and validation. Every participant with a
   MetaboNet test row is kept out of both; 15 % of the other participants of
   each dataset go to validation (seed 42):

```bash
python data/build_splits.py \
  --metabonet data/metabonet_public_train.parquet \
  --metabonet data/metabonet_public_test.parquet --out_dir data/splits
```

   MetaboNet splits some test participants in time: their earlier rows are in
   its train split and go to training (`--use_train_rows_of none` leaves them
   out). `data/splits/participant_split.csv` lists the group of every
   participant; [docs/DATA.md](../docs/DATA.md) gives the checks it runs and
   the group sizes.

3. Preprocess both files:

```bash
python data/preprocess.py --path_to_dataset data/splits/train_raw.parquet \
  --output_path data/metabonet_train.parquet
python data/preprocess.py --path_to_dataset data/splits/validation_raw.parquet \
  --output_path data/metabonet_validation.parquet
```

   Training, the Optuna search and the tabular baselines validate on
   `data/metabonet_validation.parquet` (`--val_data_path`) and stop if it
   shares a participant with the train file.

4. Train with the hyperparameters in [hparams](hparams) (one JSON per model
   and feature set, tuned on these splits). `--epochs` is the epoch limit;
   training stops early after 5 epochs without improvement. These are the
   commands of the paper's models (`--num_workers 0` avoided DataLoader
   worker crashes on our cluster; LSTM diverged with `--amp`):

```bash
DATA="--data_path data/metabonet_train.parquet --val_data_path data/metabonet_validation.parquet"

# LSTM, UniTS and GluForecast, four feature sets each -> checkpoints/<model>_<features>.pth
python -m train.train $DATA --optuna_dir train/hparams --models lstm \
  --epochs 50 --device cuda --tf32 --num_workers 0
python -m train.train $DATA --optuna_dir train/hparams --models units \
  --epochs 50 --device cuda --amp --tf32 --num_workers 0
python -m train.train $DATA --optuna_dir train/hparams --models gluforecast \
  --epochs 50 --device cuda --amp --tf32 --num_workers 0

# Gluformer and Gluformer-tiny (CGM only) -> <checkpoint_dir>/gluformer_cgm.pth
python -m train.train $DATA --optuna_dir train/hparams --models gluformer \
  --feature_sets cgm --epochs 50 --device cuda --amp --tf32
python -m train.train $DATA --hparams_json train/hparams/gluformer_tiny.json \
  --models gluformer --feature_sets cgm --checkpoint_dir checkpoints/gluformer_tiny \
  --epochs 50 --device cuda --amp --tf32
```

   Loading the train split needs about 30 GB of memory.

5. To search the hyperparameters yourself (LSTM, UniTS and GluForecast),
   then train from the search output. The paper's search ran 30 trials per
   model and feature set, of at most 20 epochs each, on 10 % of the train
   and validation sequences:

```bash
python -m train.optuna_search $DATA --out_dir train/optuna --models lstm,units,gluforecast \
  --n_trials 30 --max_epochs_per_trial 20 --subset-fraction 0.1 --device cuda --tf32
python -m train.train $DATA --optuna_dir train/optuna --epochs 50 --device cuda
```

## Ridge and LightGBM

These tabular baselines use the last 24 readings of each window. They train
on CPU with the hyperparameters in [hparams/tabular.json](hparams/tabular.json),
which `train/tune_tabular.py` found (Ridge: alpha on a log grid; LightGBM:
30 Optuna trials on 10 % of the train sequences, early stopping on
validation):

```bash
VAL="data/metabonet_train.parquet data/metabonet_validation.parquet"
python train/train_tabular.py ridge $VAL other_models/results
for v in cgm insulin carbs all; do
  python train/train_tabular.py lightgbm $VAL other_models/results $v
done
python scripts/build_other_models_hub.py   # -> hub/ridge, hub/lightgbm

# to tune again: one file in the layout of hparams/tabular.json, then --hparams <file>
python train/tune_tabular.py ridge $VAL tuned.json
python train/tune_tabular.py lightgbm $VAL tuned.json cgm --n_trials 30 --subset 0.1
```

`hub/ridge` is committed and is what the benchmark loads;
`hub/lightgbm/boosters` is not, and is uploaded to the Hub with
`hub/lightgbm/push.sh`.

## Compute time

Measured on Stanford SCG for the paper's models: one H200 GPU and 16 CPUs
for the neural models, 16 CPUs for the tabular ones.

| Step | Time |
|---|---|
| `data/build_splits.py` (4 CPUs) | 2 min 19 s |
| `data/preprocess.py`, train + validation + test (8 CPUs, 31 GB peak) | 8 min 14 s |
| Optuna, 4 feature sets x 30 trials: LSTM / UniTS / GluForecast | 4.5 h / 4.8 h / 8.7 h |
| Training, 4 feature sets: LSTM / UniTS / GluForecast | 3.0 h / 5.0 h / 4.9 h |
| Training, Gluformer / Gluformer-tiny | 2.0 h / 1.6 h |
| Ridge, tuning + training (4 feature sets) | 6 min + 5 min |
| LightGBM, tuning + training, per feature set | 1.5-2.9 h |

## Using the trained weights

`benchmark.py` loads LSTM, UniTS and GluForecast from `checkpoints/`, and a
locally trained Gluformer as `--model gluformer-cgm`. To benchmark weights
trained elsewhere, point it at their folders:

```bash
METABONET_CKPT_DIR=<train.py checkpoint_dir> METABONET_TABULAR_DIR=other_models/results \
  python benchmark.py --model lstm-cgm,gluformer,gluformer-tiny,ridge-cgm,lightgbm-cgm
```

`METABONET_CKPT_DIR` also makes `gluformer` and `gluformer-tiny` load
`gluformer_cgm.pth` and `gluformer_tiny/gluformer_cgm.pth` from that folder
instead of the Hub.

Gluformer uses its own likelihood loss, so its training losses are not
comparable with the other models' MSE. Its checkpoints use the Hub model's
parameter names; to publish one, save its weights as the Hub repository's
`model.safetensors`:

```python
import torch
from safetensors.torch import save_file

ckpt = torch.load('checkpoints/gluformer_cgm.pth', weights_only=True)
save_file(ckpt['model_state_dict'], 'model.safetensors',
          metadata={'format': 'pt'})
```
