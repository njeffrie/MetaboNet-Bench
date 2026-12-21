# Data, splits and preprocessing

This page describes how the benchmark builds its training, validation and test data
from MetaboNet v1.3 ([metabo-net.org](https://metabo-net.org/)), and the counts left
after each step for the paper's splits. Models take 15 h of history (CGM, insulin,
carbohydrates) and predict the CGM 5 to 60 min ahead, with no future inputs. The commands
are in [train/README.md](../train/README.md) (splits and preprocessing of the training
data) and in the [README](../README.md) (test data and benchmark).

## Participant groups

A participant is always the pair (`source_file`, `id`), because some ids occur in several
datasets. [data/build_splits.py](../data/build_splits.py) assigns every participant to
one group:

| Group | Who | Used for |
|---|---|---|
| test | every participant with at least one MetaboNet test row (`is_test`) | test: MetaboNet's global test split, scored as published |
| validation | 15% of the other participants of each dataset (seed 42) | early stopping, hyperparameter choice |
| train | every other participant | training |

No MetaboNet test row is used for training or validation. MetaboNet splits some test
participants in time: their earlier rows are in its train split. By default
(`--use_train_rows_of all`) those earlier rows go to the training set, as in MetaboNet's
own split, and these participants count as *known* in the test results. The other test
participants are *novel*. With `--use_train_rows_of none`, every row of every test
participant is left out of training.

`build_splits.py` stops with an error in four cases:

- a MetaboNet test row is in train or validation, or a test participant left out of
  training has a row in train;
- a MetaboNet train row used for training does not come before the participant's first
  test row;
- a test participant is in validation;
- validation and train share a participant.

Training, the Optuna search and the tabular baselines also stop if the train and
validation files share a participant.

| | Train | Validation | Test |
|---|---|---|---|
| Participants in MetaboNet v1.3 | 1,324 | 237 | 351 |

166 of the 351 test participants also have earlier MetaboNet train rows. These rows go to
training, so the training data starts with 1,490 participants.

## Preprocessing

Train, validation and test go through the same three stages. Every threshold is in
[data/preprocessing.yaml](../data/preprocessing.yaml).
[data/preprocess.py](../data/preprocess.py) runs stages 1 and 2 and stores the
configuration in the parquet file it writes. Window selection reads the rules back from
that file.

### 1. Datasets and participants

Code: [data/dataset_processors/metabonet.py](../data/dataset_processors/metabonet.py).

- Datasets with no carbohydrate entry (no carbs > 0 on any row) are removed: DCLP3,
  DCLP5, FLAIR, IOBP2, SIESTA and Shanghai T1DM.
- Participants on multiple daily injections (MDI) are removed: a participant is on MDI
  if any of their rows has the device "Multiple Daily Injections" or the modality "MDI".
  Their long-acting insulin outlasts the 15-h input. An unknown delivery method does not
  count as MDI.
- Timestamps are floored to 5 min. Two rows of one participant in the same 5-min slot
  stop preprocessing with an error.

### 2. Continuous series

Code: [data/preprocess.py](../data/preprocess.py).

- Each participant's data is put on a 5-min grid, from their first to their last record.
- CGM gaps of at most 20 min are interpolated linearly. A gap is measured between the
  two readings around it, so 20 min means 3 missing readings. Longer gaps stay missing
  and split the series into sequences.
- Sequences shorter than one window (192 steps, 16 h) are dropped.
- Missing insulin and carbohydrate values are set to 0. Carbohydrate amounts are clipped
  to [0, 200] g.
- Two columns are added:
  - `CGMObserved` marks real readings, as opposed to interpolated ones;
  - `MinutesSinceMeal` counts the minutes since the participant's latest carbs > 0, over
    their whole timeline (infinite before the first meal).

### 3. Window selection

Code: [data/windowing.py](../data/windowing.py).

A window is a 15-h input (180 steps) ending at the prediction time t, followed by the
12 CGM values 5 to 60 min after t, all within one sequence. Windows start every hour
(12 steps) from the start of each sequence. For example, the data from 00:00 to 15:00
predict 15:00 to 16:00, then 01:00 to 16:00 predict 16:00 to 17:00. A window is kept only
if:

1. it has no missing CGM value. Sequences end at every gap longer than 20 min, so every
   window cut from a sequence passes this rule;
2. its input has no period of zero insulin longer than 2 h. Recorded zeros and missing
   values, which are 0 after stage 2, count alike. Only the part of a period inside the
   input counts; zeros among the targets do not matter;
3. the 24 h up to t contain a carbohydrate entry. Meals before the start of the sequence
   count.

Every model uses the same windows, whatever its inputs.

### Targets

Training uses all 12 targets, interpolated ones included. The benchmark scores only the
measured targets: interpolated values stay in the inputs but are never used as targets.

## Counts

These counts are for the paper's splits. To print them for your own files, run:

```bash
cat data/metabonet_test.parquet.json                    # stages 1 and 2
python data/windowing.py data/metabonet_test.parquet    # stage 3
```

### After each step

In this table, "part." stands for participants. Rows are 5-min steps after stage 2.

| Step | Train part. | Train rows / windows | Val. part. | Val. rows / windows | Test part. | Test rows / windows |
|---|---|---|---|---|---|---|
| Loaded | 1,490 | 113.5 M rows | 237 | 19.1 M rows | 351 | 22.2 M rows |
| Datasets with carbs | 965 | 92.3 M | 154 | 15.6 M | 226 | 18.1 M |
| MDI participants removed | 952 | 91.8 M | 152 | 15.5 M | 221 | 17.8 M |
| 5-min grid, CGM gaps up to 20 min interpolated | 952 | 77.8 M | 152 | 13.0 M | 221 | 16.0 M |
| Sequences of at least 16 h | 952 | 74.0 M | 152 | 12.3 M | 221 | 15.3 M |
| All windows (rule 1) | 952 | 5,102,418 | 152 | 844,387 | 221 | 1,068,608 |
| No zero-insulin period > 2 h (rule 2) | 947 | 3,967,325 | 151 | 652,808 | 221 | 860,755 |
| Meal in the 24 h up to t (rule 3) | **935** | **3,446,500** | **148** | **552,487** | **217** | **741,596** |

The test windows hold 8,899,152 targets. Of these, 8,850,570 (99.5%) are measured and
scored.

### Kept windows per dataset

Each cell gives participants / windows.

| Dataset | Train | Validation | Test |
|---|---|---|---|
| AZT1D | 18 / 9,102 | 3 / 1,567 | 4 / 2,038 |
| BrisT1D | 15 / 44,328 | 3 / 6,794 | 2 / 6,497 |
| CTR3 | 22 / 32,832 | 4 / 5,909 | 5 / 3,548 |
| HUPA-UCM | 10 / 2,371 | 1 / 289 | 1 / 119 |
| Loop | 649 / 2,721,746 | 101 / 419,620 | 159 / 607,888 |
| OhioT1DM | 10 / 6,555 | 2 / 829 | -- |
| PEDAP | 51 / 113,846 | 8 / 22,725 | 11 / 18,858 |
| ReplaceBG | 158 / 513,908 | 26 / 94,754 | 35 / 102,648 |
| T1D-UOM | 2 / 1,812 | -- | -- |
| **All** | **935 / 3,446,500** | **148 / 552,487** | **217 / 741,596** |

- Loop holds 79% of the training windows and 82% of the test windows.
- OhioT1DM has no MetaboNet test rows.
- T1D-UOM's test participants are on MDI.

### MetaboNet release

MetaboNet v1.3 has 15 datasets and 1,912 participants, of whom 1,884 are not on MDI.
9 datasets pass stage 1, and 1,199 participants give at least one kept window.
`paper/data_description.py describe_data` writes the same summary per dataset (license,
carbohydrates, participants used), the summary per split and the demographics, as CSVs
([paper/README.md](../paper/README.md)).
