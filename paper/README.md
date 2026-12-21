# Paper figures and tables

The scripts in this folder build every figure and table of the paper from the benchmark
outputs. Each table or figure is written as its own LaTeX float, a `figure` or `table`
environment with its caption and label, to `paper/output/floats/<name>.tex`. Each figure is
also written as a vector PDF and a 300 dpi PNG to `paper/output/figures/<name>.{pdf,png}`.
All numbers come from the results files; nothing is typed by hand. `paper/output/` is not
tracked by git.

The element names give the part of the paper and the kind of element:
`main_tab_*`, `main_fig_*`, `supp_tab_*` and `supp_fig_*`. The label of an element follows
the same pattern; for example `supp_tab_event_rates` has the label `tab:supp_event_rates`.

## Scripts

There is one script per theme. With no argument, a script builds every element of its theme.
To build only some of them, name them:

```bash
python paper/accuracy.py main_tab_performance_30min main_fig_rmse_by_horizon
```

| Script | Elements |
|---|---|
| [data_description.py](data_description.py) | `describe_data` (the CSVs below), `main_tab_data_splits`, `supp_tab_datasets_original` |
| [compute.py](compute.py) | `supp_tab_hyperparameters_neural`, `supp_tab_hyperparameters_tabular`, `supp_tab_model_complexity`, `supp_tab_compute_time`; `measure_inference_time` (run on its own, see below) |
| [accuracy.py](accuracy.py) | `main_tab_performance_30min`, `supp_tab_performance_60min`, `supp_tab_performance_all_horizons` (`_known`, `_novel`), `main_fig_dts_grid_best_30min`, `main_fig_rmse_vs_reference_cgm_30min`, `supp_fig_rmse_vs_reference_cgm_30_60min`, `main_fig_rmse_by_horizon`, `supp_fig_signed_error_by_horizon`, `supp_fig_signed_error_vs_reference_cgm_30_60min`, `supp_tab_rmse_by_reference_cgm_horizon` |
| [ablation.py](ablation.py) | `main_tab_ablation_rmse_30min`, `supp_tab_ablation_all_metrics_30min`, `main_fig_ablation_perturbation_gaps`, `supp_fig_ablation_perturbation_gaps_30min`, `supp_fig_postprandial_rmse_by_horizon`, `supp_fig_correction_bolus_rmse_by_horizon`, `supp_fig_ablation_gain_vs_parameters` |
| [event_detection.py](event_detection.py) | `main_tab_event_detection`, `supp_tab_event_rates`, `supp_tab_event_detection_recall_precision`, `supp_tab_event_detection_cgm_only`, `supp_tab_event_detection_lead30`, `supp_tab_event_detection_level2_lead15`, `supp_tab_event_detection_level2_lead30`, `supp_tab_event_detection_coverage`, `supp_tab_event_alarm_episodes`, `supp_fig_event_detection_f1_by_lead`, `supp_fig_event_detection_f1_hypo_vs_hyper` |
| [subpopulations.py](subpopulations.py) | `supp_fig_subpopulations_age_bmi`, `supp_fig_subpopulations_sex`, `supp_fig_age_effect_within_dataset`, `supp_fig_novel_vs_known_rmse_diff` |

[common.py](common.py) holds what every element shares:

- the model order, labels, colors and markers;
- the input paths;
- the rule for which values are in bold;
- the writers of figures and floats.

[make_all.sh](make_all.sh) runs every script in order:

```bash
bash paper/make_all.sh
```

`compute.py` runs before `ablation.py`, because `supp_fig_ablation_gain_vs_parameters` reads
the `paper/output/model_complexity.csv` that `supp_tab_model_complexity` writes.

Two steps need much more time or memory than the others:

| Step | Run time | Resources |
|---|---|---|
| `describe_data` | 5 min 36 s | 4 CPUs, 59 GB peak memory |
| `supp_tab_model_complexity` | 4 min 20 s | 1 CPU thread |

## Inputs

Each input is read from a default path, which an environment variable can change.

| Variable | Default | Contents | Produced by |
|---|---|---|---|
| `PAPER_SUMMARY_DIR` | `results_summary/` | `metrics_with_ci_participant.csv`, `dts_zone_ci_participant.csv`, `dts_zone_ci_participant_h60.csv`, `paired_differences.csv` | `calculate_metrics_with_ci.py`, `paired_bootstrap.py` (below) |
| `PAPER_FIGURE_SUMMARY` | `$PAPER_SUMMARY_DIR/figure_summary/` | figure summary | `figures/summarize_results.py` ([figures/README.md](../figures/README.md)) |
| `PAPER_EVENTS_DIR` | `events/results/` | operating points, per-participant counts, events | `events/run_events.py` ([events/README.md](../events/README.md)) |
| `PAPER_EVENTS_DATA` | `events/data/` | `<cohort>_cgm.parquet` | `events/predict.py` |
| `PAPER_TEST_DATA` | `data/metabonet_public_test.parquet` | MetaboNet test file (which participants are known) | MetaboNet release |
| `PAPER_METABONET` | `data/metabonet_public_{train,test}.parquet` | MetaboNet release files, separated by `:` | MetaboNet release |
| `PAPER_PREPROCESSED` | `data/metabonet_{split}.parquet` | preprocessed train, validation and test files | `data/preprocess.py` ([train/README.md](../train/README.md)) |
| `PAPER_DATA_DIR` | `paper/output/data/` | `metabonet_datasets.csv`, `split_overview.csv`, `demographics.csv` | `paper/data_description.py describe_data` |
| `PAPER_HPARAMS_DIR` | `train/optuna/` | `<feature_set>/best_<model>.json`, `meta_<model>.json` | `train/optuna_search.py --out_dir` |
| `PAPER_TABULAR_HPARAMS` | `train/hparams/tabular.json` | Ridge and LightGBM parameters and tuning | `train/tune_tabular.py` |
| `METABONET_CKPT_DIR`, `METABONET_TABULAR_DIR` | `checkpoints/` | trained models (`supp_tab_model_complexity`, `measure_inference_time`) | `train/train.py`, `train/train_tabular.py` |
| `PAPER_LOGS_DIR` | `logs/` | SLURM logs of the final training runs (`supp_tab_compute_time`) | training jobs |

The summary files come from the combined results of the benchmark (`README.md`, steps 4 to 6):

```bash
python calculate_metrics_with_ci.py --input_path results_summary/combined_results.parquet --by_split \
    --output_path results_summary/metrics_with_ci_participant.csv \
    --dts_output_path results_summary/dts_zone_ci_participant.csv
python calculate_metrics_with_ci.py --input_path results_summary/combined_results.parquet \
    --dts_horizon_minutes 60 --horizons 12 --no_include_overall --by_split \
    --output_path results_summary/metrics_h60.csv \
    --dts_output_path results_summary/dts_zone_ci_participant_h60.csv
python paired_bootstrap.py --input_path results_summary/combined_results.parquet --by_split \
    --output_path results_summary/paired_differences.csv
```

The coverage table (`supp_tab_event_detection_coverage`) also reads two runs of the event
evaluation with a stricter coverage of the useful window, next to `PAPER_EVENTS_DIR`:

```bash
python events/run_events.py --model <models> --min_coverage 0.8 --out_dir events/results_cov80
python events/run_events.py --model <models> --min_coverage 1.0 --out_dir events/results_cov100
```

The inference times of `supp_tab_compute_time` are measured once on CPU and once on GPU.
Each run writes `paper/output/inference_time_<device>.csv`:

```bash
python paper/compute.py measure_inference_time --device cpu --threads 8
python paper/compute.py measure_inference_time --device cuda
```

## Conventions

- **Model order** (in every element): LSTM, GluForecast, UniTS, Gluformer, LightGBM, Ridge,
  ZOH, LE. ZOH and LE are baselines and come after a rule in tables.
- **Main comparison:** the learned models use CGM, insulin and carbohydrates, except
  Gluformer, which uses CGM only.
- **Ablation:** LSTM, GluForecast, UniTS, LightGBM and Ridge, each with CGM only, CGM + carbs,
  CGM + insulin, and CGM + insulin + carbs.
- **Confidence intervals:** 95% participant-level bootstrap, 1,000 resamples.
- **Bold** marks the best value and every value not significantly different from it
  (Holm-adjusted p >= 0.05):
  - accuracy tables use the paired participant bootstrap of `paired_differences.csv`;
  - event tables use a paired bootstrap of the per-participant event counts, computed in
    `event_detection.py`;
  - DTS B and C-E are never bold, because they have no paired test.
- **Widths:** 3.25 in for one column and 6.75 in for the full page (ICML two-column template).
  Figures use the style of `figures/paper.mplstyle`.
