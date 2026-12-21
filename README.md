# MetaboNet Benchmark

Code for the MetaboNet glucose forecasting benchmark: preprocessing of the
MetaboNet data, the benchmark itself (CGM forecasts 5 to 60 minutes ahead,
scored by RMSE, MARD and the DTS error grid), the training of every baseline
and the paper's figures and tables.

Baselines: zero-order hold (ZOH), linear extrapolation (LE), Ridge, LightGBM,
LSTM, UniTS, GluForecast and Gluformer.

| Folder or file | Contents |
| --- | --- |
| [data/](data) | Preprocessing, window selection and participant splits ([docs/DATA.md](docs/DATA.md)) |
| [benchmark.py](benchmark.py) | Runs models on the test windows and writes `results/<model>_results.parquet` |
| [results_eval.py](results_eval.py), [calculate_metrics_with_ci.py](calculate_metrics_with_ci.py), [paired_bootstrap.py](paired_bootstrap.py) | Metrics, confidence intervals and model comparisons |
| [models/](models) | One runner per model, registered in [models/models.py](models/models.py) |
| [checkpoints/](checkpoints), [hub/](hub/README.md) | Weights of the LSTM, UniTS and GluForecast; Ridge and the Hub layout of the tabular models |
| [train/](train/README.md) | Hyperparameter search and training |
| [events/](events/README.md) | Hypo- and hyperglycemia alarms |
| [figures/](figures/README.md) | Figures of the benchmark results |
| [paper/](paper/README.md) | Every figure and table of the paper |
| [tests/](tests) | Tests on small synthetic data |

## Setup

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

(`python -m venv .venv` and `pip install -r requirements.txt` work as well.)

Download the public MetaboNet splits from [metabo-net.org](https://metabo-net.org/)
and place them at:

| File | Needed for |
| --- | --- |
| `data/metabonet_public_test.parquet` | Benchmark, evaluation, figures, alarms |
| `data/metabonet_public_train.parquet` | Training, and the validation participants of the alarms |

The MetaboNet data are shared under a data use agreement: `.gitignore` keeps
them, and the files derived from them, out of git.

## Quick start

1. Preprocess the test split. This writes `data/metabonet_test.parquet`,
   preprocessed exactly like the training data
   (see [Data and preprocessing](#data-and-preprocessing)):

```bash
python data/preprocess.py --path_to_dataset data/metabonet_public_test.parquet
```

2. Run the benchmark for one or more models. Each model writes
   `results/<model>_results.parquet`:

```bash
python benchmark.py --model zoh,le,ridge,lightgbm --batch_size 512 --device cpu
python benchmark.py --model lstm,units,gluforecast,gluformer --batch_size 512 --device cuda
```

3. Compute the metrics of every model in `results/`:

```bash
python results_eval.py --results_dir results --output_path results_summary/combined_results.parquet
```

This prints RMSE, MARD and the DTS zones for each model and horizon, and
writes every model's predictions in one file for the next steps.

## Models and weights

| `--model` names | Weights |
| --- | --- |
| `zoh`, `le` | Baselines without weights |
| `ridge-cgm`, `ridge-insulin`, `ridge-carbs`, `ridge-all` (`ridge` = `ridge-all`) | [hub/ridge](hub/ridge) in this repository |
| `lightgbm-cgm`, `lightgbm-insulin`, `lightgbm-carbs`, `lightgbm-all` (`lightgbm` = `lightgbm-all`) | Hugging Face Hub ([LightGBM](https://huggingface.co/anonymous-4FAD/LightGBMGlucosePrediction)) |
| `lstm-*`, `units-*`, `gluforecast-*` with `cgm`, `cgm-insulin`, `cgm-carbs`, `cgm-insulin-carbs` (`lstm` = `lstm-cgm-insulin-carbs`, same for `units` and `gluforecast`) | [checkpoints/](checkpoints) in this repository |
| `gluformer`, `gluformer-tiny` | Hugging Face Hub ([Gluformer](https://huggingface.co/anonymous-4FAD/Gluformer), [Gluformer-tiny](https://huggingface.co/anonymous-4FAD/Gluformer-tiny)) |
| `gluformer-cgm` | `checkpoints/gluformer_cgm.pth`, if you trained one locally |

Hub weights are downloaded on first use.

The weights currently in `checkpoints/` and on the Hub were trained with an
earlier version of this repository (sequence-level validation split, earlier
preprocessing and hyperparameters). The models retrained for the paper, with
the participant splits, the three-stage preprocessing and the hyperparameters
in [train/hparams](train/hparams), will be published at the same places. Until
then, the GluForecast checkpoints, trained without time inputs, cannot be
loaded; see [train/README.md](train/README.md) to benchmark locally trained
weights.

Platform notes:

- On macOS, LightGBM and PyTorch cannot run in the same process. Benchmark
  LightGBM on its own with
  `METABONET_PRELOAD_LIGHTGBM=1 python benchmark.py --model lightgbm-cgm,lightgbm-insulin,lightgbm-carbs,lightgbm-all`.
- On Apple Silicon, `--device mps` works for the LSTM and GluForecast. UniTS
  runs on CPU instead: PyTorch MPS `scaled_dot_product_attention` misreports
  the output shape when the value dimension differs from query/key
  ([issue](https://github.com/pytorch/pytorch/issues/176767),
  [fix PR](https://github.com/pytorch/pytorch/pull/176843)).

## Evaluation

After `results_eval.py` (quick start, step 3), two optional steps add
statistics:

```bash
python calculate_metrics_with_ci.py \
  --input_path results_summary/combined_results.parquet \
  --output_path results_summary/metrics_with_ci.csv
python paired_bootstrap.py \
  --input_path results_summary/combined_results.parquet \
  --output_path results_summary/paired_differences.csv
```

- `calculate_metrics_with_ci.py` gives 95 % confidence intervals by
  bootstrap over whole participants (dataset + patient_id), because the
  predictions of one participant are correlated. `--bootstrap_unit
  prediction` resamples single predictions instead, which gives intervals
  that are too narrow (it can run on GPU with `--device cuda`). `--skip_dts`
  omits the DTS error-grid intervals, and `--by_split` adds known and new
  participants.
- `paired_bootstrap.py` compares every pair of models on the targets that all
  models predicted, with the same participant resamples for both models. It
  gives the RMSE, MARD, DTS zone A and DTS zones C-E differences with their
  95 % CI and p-values, Holm-adjusted over the pairs of each horizon
  (`*_p_holm`).

## Figures

```bash
python figures/combine_results.py combine --results-dir results \
    --output results_summary/combined_with_demographics.parquet \
    --metabonet-test data/metabonet_public_test.parquet
python figures/summarize_results.py --input results_summary/combined_with_demographics.parquet \
    --out_dir results_summary/figure_summary
python figures/plot_model_rmse.py --summary results_summary/figure_summary
```

The first command adds the participants' demographics and recent inputs to
the predictions, the second writes a small summary that every figure reads.
[figures/README.md](figures/README.md) lists the figures and their options.

## Hypo- and hyperglycemia alarms

[events/](events/README.md) evaluates the models as alarms: a forecast every
5 min on the benchmark's windows, hypo (< 70, < 54 mg/dL) and hyper (> 180,> 250 mg/dL) 
events in the measured CGM, sensitivity, false alarms per day
and lead time, with operating points chosen on the validation participants.

## Paper figures and tables

[paper/](paper/README.md) builds every figure and table of the paper from the
outputs above: each one as a LaTeX float, and the figures as PDF and PNG.

## Training

[train/README.md](train/README.md) covers the participant splits and the
preprocessing of the train split, the Optuna search and the training of every
baseline. The deep models are written to `checkpoints/`, where `benchmark.py`
reads them.

## Data and preprocessing

Preprocessing has three stages. Every parameter is in
[data/preprocessing.yaml](data/preprocessing.yaml), with the values used in
the paper as defaults.

1. **Datasets and participants** ([data/dataset_processors/metabonet.py](data/dataset_processors/metabonet.py)):
   datasets without any carbohydrate entry and participants on multiple daily
   injections are excluded.
2. **Continuous series** ([data/preprocess.py](data/preprocess.py)): each
   participant's data is put on a 5-minute grid, CGM gaps of up to 20 minutes
   are linearly interpolated, and missing insulin and carbohydrate values are
   set to 0.
3. **Window selection** ([data/windowing.py](data/windowing.py)): a 15-hour
   input ending at the prediction time t and the next hour of CGM, a window
   every hour. A window is kept only if (1) it has no missing CGM value,
   (2) its input has no period of zero insulin longer than 2 hours and (3) the
   24 hours before t contain a carbohydrate entry.

`data/preprocess.py` runs stages 1 and 2 and stores the configuration in the
parquet it writes; training and the benchmark select windows with the rules
of that configuration. To change a parameter, copy the YAML file, edit it and
pass it with `--config`. Interpolated CGM targets are used for training but
not scored. Counts after each step:

```bash
cat data/metabonet_test.parquet.json        # stages 1 and 2
python data/windowing.py data/metabonet_test.parquet   # windows left after each rule
```

[docs/DATA.md](docs/DATA.md) details the participant groups, every
preprocessing rule and the counts after each step for the paper's splits.

## Add your own model

Write a runner in `models/<model_name>.py` (see [models/gluformer.py](models/gluformer.py)),
register it in [models/models.py](models/models.py), then run
`python benchmark.py --model <model_name>`. Weights can be shared on the
Hugging Face Hub, as for Gluformer.

The Ridge and LightGBM baselines are trained with
[train/train_tabular.py](train/train_tabular.py) and packaged in the Hub
layout, with one model per feature set (`cgm`, `insulin`, `carbs`, `all`).
To build and upload these Hub folders:

```bash
python scripts/build_other_models_hub.py        # writes hub/ridge and hub/lightgbm
bash hub/ridge/push.sh                          # uploads to anonymous-4FAD/Ridge
bash hub/lightgbm/push.sh                       # uploads to anonymous-4FAD/LightGBMGlucosePrediction
```

See [hub/README.md](hub/README.md) for details.

## Tests

```bash
pytest
```

The tests run preprocessing and Gluformer training end to end on small
synthetic data; they need no MetaboNet download.
