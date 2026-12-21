# Figures

Figures of the benchmark results, in three steps:

```bash
# 1. one parquet with every model's predictions, demographics and recent inputs
python figures/combine_results.py combine --results-dir results \
    --output results_summary/combined_with_demographics.parquet \
    --metabonet-test data/metabonet_public_test.parquet
# 2. a compact summary (a few MB) that every figure reads
python figures/summarize_results.py --input results_summary/combined_with_demographics.parquet \
    --out_dir results_summary/figure_summary
# 3. the figures, written as PNG in the current folder
S=results_summary/figure_summary
python figures/plot_model_rmse.py --summary $S
python figures/plot_rmse_by_bg.py --summary $S --combined --horizon 30
python figures/plot_meal_correction_combined.py --summary $S
python figures/plot_dts_rmse_column.py --summary $S
```

`results_summary/figure_summary/` is also where [paper/](../paper/README.md)
looks for the summary by default.

Other inputs of `combine_results.py`:

- the MetaboNet test file can also be given by `$METABONET_TEST_PARQUET`
  (a local path or an `s3://` URI), and `--no-demographics` skips it;
- `--results-dir` (or `--input-file`) also accepts a single parquet holding
  every model, in long format with a `model` column or with one prediction
  column per model; it is read one model at a time;
- `add` appends a model to an existing file:

```bash
python figures/combine_results.py add \
    --combined results_summary/combined_with_demographics.parquet \
    --add-files results/my_new_model_results.parquet --replace
```

## Data

- [combine_results.py](combine_results.py) pivots the `results/<model>_results.parquet`
  files of `benchmark.py` into one row per model and window (`label_t0..t11`,
  `pred_t0..t11`, t0 = 5 min), and adds the participants' demographics, their
  CGM mean and SD, and the CGM, insulin and carbs just before the prediction
  time, from the MetaboNet test file (`--metabonet-test` or
  `$METABONET_TEST_PARQUET`).
- [summarize_results.py](summarize_results.py) reads that file once, one
  model at a time, and writes sums of errors by participant, condition,
  reference glucose, signed-error bin and DTS zone. RMSE, MARD and their
  standard errors are exact functions of these sums, so the figures render
  in seconds. Its docstring lists the tables and the conditions (meal,
  correction bolus).
- [summary_io.py](summary_io.py) loads the summary and turns sums into
  metrics.

## Figures

| Script | Figure |
|---|---|
| [plot_model_rmse.py](plot_model_rmse.py) | RMSE against prediction horizon, one line per model |
| [plot_rmse_by_bg.py](plot_rmse_by_bg.py) | RMSE against reference CGM at one horizon, with the number of predictions per bin |
| [plot_meal_correction_combined.py](plot_meal_correction_combined.py) | RMSE after a meal minus RMSE without one, and with minus without a correction bolus, by horizon |
| [plot_dts_rmse_column.py](plot_dts_rmse_column.py) | DTS error grid of the best model at 30 min ([dts_vector.py](dts_vector.py)) above the RMSE by horizon |

The scripts share the model filters of [model_styles.py](model_styles.py)
(`--exclude-models`, `--all-variants`, `--ablation {all,only,exclude}`) and
`--figsize W H`. `model_styles.py` holds the colours, markers and legend
order, and applies [paper.mplstyle](paper.mplstyle) to every figure: draw
figures at their printed size, so that the 8 pt of the style is 8 pt on the
page.

Figures of the alarm evaluation are made by
[events/plot_events.py](../events/plot_events.py).
