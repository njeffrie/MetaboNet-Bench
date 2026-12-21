# Event-based evaluation of hypo/hyper alarms

Each model runs as an online alarm: every 5 min it forecasts the next 60 min,
and its alarms are compared with the hypo- and hyperglycemic events seen in
the measured CGM.

## Pipeline

```bash
# 1. a forecast at every observed CGM reading of the benchmark's windows
python events/predict.py --cohort validation --model zoh,le,ridge-cgm
python events/predict.py --cohort test --model zoh,le,ridge-cgm
# 2. events, alarms, threshold sweep, operating points and CIs, per model
python events/run_events.py --model ridge-cgm
# 3. figures
python events/plot_events.py --models zoh,le,ridge-cgm
```

1. [predict.py](predict.py) predicts at every 5-min step t whose window (the
   15 h input ending at t and the next 60 min) passes the benchmark's window
   selection ([data/windowing.py](../data/windowing.py)) and where CGM is
   observed at t. At the hourly starts these are the benchmark's windows.
   Models are named as in `benchmark.py`; locally trained weights load
   through `METABONET_CKPT_DIR` and `METABONET_TABULAR_DIR`
   ([train/README.md](../train/README.md)).
2. [run_events.py](run_events.py) finds the events, sweeps the alarm
   threshold, picks operating points on the validation participants and
   applies them unchanged to the test participants, with 95 % bootstrap CIs
   over participants. With `data/splits/participant_split.csv` it also
   reports known (MetaboNet test participants with training rows) and novel
   test participants.

3. [plot_events.py](plot_events.py) draws, per event, the sensitivity
   against false alarms per day of each model (one line per minimum lead),
   and the sample-level precision-recall curves:
   `python events/plot_events.py --models zoh,le,ridge-cgm`.

Definitions are in [core.py](core.py) and parameters in
[config.json](config.json). Tests: `pytest tests/test_events.py`.

## Definitions and parameters (defaults)

| Parameter | Value |
|---|---|
| events | hypo < 70 and < 54 mg/dL; hyper > 180 and > 250 mg/dL |
| `n_consecutive` | 3 consecutive measured readings start an event, 3 back in range end it; a missing or interpolated reading breaks a run (`skip_unobserved`: false) |
| alarm | the forecast holds `n_alarm` = 3 consecutive values beyond the alarm threshold within `horizon_min` = 60 min |
| `merge_gap_min` | 30: alarms at most 30 min apart form one episode |
| `min_leads` | 0, 5, 10, 15, 20, 30 min |
| `min_coverage` | 0.5 of the useful window before the onset must hold prediction times, at every lead, for the event to be evaluable |
| `min_future_coverage` | 1.0 of t + 5 ... t + 70 min must be measured for the future of t to be evaluable |
| `post_event_min`, `late_as_fp` | 0, false |
| alarm threshold grids | hypo70 50-130, hypo54 39-119, hyper180 150-220, hyper250 220-290 mg/dL, step 2.5 |
| operating points | nominal (alarm threshold = event threshold), most sensitive with at most `fa_target_per_day` = 1 false alarm per day, max F1 |

An event is detected when an alarm falls in its useful window
[onset - 60 min, onset - min lead]. An alarm episode is true if one of its
alarms falls in some useful window, late if it only falls between the
minimum lead and the onset, and a false alarm otherwise. Following the DTS
CGM guideline (2026, section 7.3.2), alarms whose reference values are not
available are not evaluable: an episode none of whose alarm times has an
evaluable future counts as neither true nor false. False alarms per day =
false episodes / evaluable time (events included). Recall uses the same
evaluable events at every lead. Sample-level metrics (each prediction time
labelled by whether an onset follows within [t + lead, t + 60 min]) and the
threshold-free AUROC / AUPRC are reported too.

## Outputs (`events/results/`)

`events_<cohort>_<event>.parquet` (true events), `sweep_<model>.csv`,
`per_participant_<model>.csv.gz` and `operating_points_<model>.csv`.
