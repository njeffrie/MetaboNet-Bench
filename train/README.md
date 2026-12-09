# Training (feature ablation)

Scripts for Optuna search and training LSTM, UniTS, GluForecast, and Gluformer on MetaboNet with different input feature sets.

## Prerequisites

From the repository root, install dependencies ([requirements.txt](../requirements.txt)) and download the MetaboNet train split from [metabo-net.org](https://metabo-net.org/).

## Workflow

1. Place the train split at `data/metabonet_public_train.parquet`.

2. Preprocess:

```bash
python data/preprocess.py --path_to_dataset data/metabonet_public_train.parquet
```

This writes `data/metabonet_train.parquet`.

3. Train. To reproduce the published weights, use the hyperparameters in
   [hparams](hparams) (one JSON per model and feature set). `--epochs` is the
   epoch limit; training stops early after 5 epochs without improvement.

```bash
# LSTM and UniTS, all four feature sets -> checkpoints/<model>_<features>.pth
python -m train.train --data_path data/metabonet_train.parquet \
  --optuna_dir train/hparams --models lstm,units --epochs 20 \
  --device cuda --tf32

# GluForecast, all four feature sets
python -m train.train --data_path data/metabonet_train.parquet \
  --optuna_dir train/hparams --models gluforecast --epochs 40 \
  --device cuda --tf32

# Gluformer (CGM only) -> checkpoints/gluformer_cgm.pth
python -m train.train --data_path data/metabonet_train.parquet \
  --optuna_dir train/hparams --models gluformer --feature_sets cgm \
  --epochs 50 --device cuda --amp --tf32

# Gluformer-tiny: same output path, so move the base checkpoint first
python -m train.train --data_path data/metabonet_train.parquet \
  --hparams_json train/hparams/gluformer_tiny.json --models gluformer \
  --feature_sets cgm --epochs 50 --device cuda --amp --tf32
```

On one H200 GPU these took about 1.5 hours (LSTM), 3 hours (UniTS), 6 hours
(GluForecast), 4.5 hours (Gluformer) and 1 hour (Gluformer-tiny). Loading the
train split needs about 30 GB of memory.

4. Optionally, search hyperparameters yourself instead (LSTM, UniTS and
   GluForecast only), then train from the search output:

```bash
python -m train.optuna_search \
  --data_path data/metabonet_train.parquet --device cuda
python -m train.train --data_path data/metabonet_train.parquet \
  --optuna_dir train/optuna --epochs 20 --device cuda
```

## Ridge and LightGBM

These tabular baselines use the last 24 readings of each window. They train
on CPU with the published hyperparameters in
[hparams/tabular.json](hparams/tabular.json):

```bash
python train/train_tabular.py ridge data/metabonet_train.parquet other_models/results
for v in cgm insulin carbs all; do
  python train/train_tabular.py lightgbm data/metabonet_train.parquet other_models/results $v
done
python scripts/build_other_models_hub.py   # -> hub/ridge, hub/lightgbm
```

Ridge takes a few minutes; each LightGBM variant took 11 to 34 minutes on 16
cores. `hub/ridge` is committed and is what the benchmark loads;
`hub/lightgbm/boosters` (about 480 MB) is not, and is uploaded to the Hub with
`hub/lightgbm/push.sh`.

## Using the trained weights

`benchmark.py` loads LSTM, UniTS and GluForecast from `checkpoints/`, and a
locally trained Gluformer as `--model gluformer-cgm`.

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
