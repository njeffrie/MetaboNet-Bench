"""Stage 3 of preprocessing: window selection.

Each window pairs a 15-hour input (SEQ_LEN 5-minute steps of CGM, insulin and
carbs) ending at a prediction time t with the following hour of CGM
(PRED_LEN values). Windows start every hour (STEP steps) from the start of
each sequence written by data/preprocess.py. A window is kept only if:

1. it contains no missing CGM value. Sequences end at every CGM gap longer
   than cgm_max_interpolation_minutes, so every window cut from one
   sequence passes;
2. its input has no period of zero insulin (recorded 0 or missing, which is
   0 after stage 2) longer than max_zero_insulin_minutes. Only the part of a
   period inside the input counts;
3. the meal_lookback_minutes up to t contain a carbohydrate entry
   (MinutesSinceMeal at t < meal_lookback_minutes). Meals before the start of
   the sequence count.

The thresholds come from the configuration stored in the preprocessed file:
load_preprocessed() puts them in df.attrs. Every script that builds windows goes through
window_starts(), so training, validation and test follow the same rules.

    python data/windowing.py data/metabonet_train.parquet

prints the windows left after each rule.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.config import file_config  # noqa: E402

SEQ_LEN = 180   # 15 h of input
PRED_LEN = 12   # CGM 5 to 60 min after t
STEP = 12       # a window every hour
WINDOW_LEN = SEQ_LEN + PRED_LEN


def load_preprocessed(path) -> pd.DataFrame:
    """A preprocessed parquet, with the window_selection rules it was written
    with in df.attrs['window_selection']."""
    df = pd.read_parquet(path)
    df.attrs['window_selection'] = file_config(path)['window_selection']
    return df


def rules_of(df: pd.DataFrame) -> dict:
    """The window_selection rules of a frame read with load_preprocessed."""
    if 'window_selection' not in df.attrs:
        raise ValueError('no window selection rules: read the file with '
                         'data.windowing.load_preprocessed')
    return df.attrs['window_selection']


def all_starts(n: int) -> np.ndarray:
    """Start index of every window of a sequence of n rows (rule 1)."""
    return np.arange(0, n - WINDOW_LEN + 1, STEP)


def zero_runs(insulin: np.ndarray) -> np.ndarray:
    """Number of consecutive zero-insulin steps ending at each step."""
    zero = insulin == 0
    idx = np.arange(len(zero))
    last_nonzero = np.maximum.accumulate(np.where(~zero, idx, -1))
    return np.where(zero, idx - last_nonzero, 0)


def rule_masks(seq: pd.DataFrame, starts: np.ndarray, rules: dict) -> dict:
    """For each start, whether its window passes rules 2 and 3."""
    k = int(rules['max_zero_insulin_minutes'] // 5)  # longest allowed period, in steps
    if len(starts) and k < SEQ_LEN:
        # A period of more than k zero steps lies in the input [s, s + SEQ_LEN)
        # iff some step in [s + k, s + SEQ_LEN) ends a run of more than k steps.
        runs = zero_runs(seq['Insulin'].to_numpy())
        insulin = sliding_window_view(runs, SEQ_LEN - k)[starts + k].max(axis=1) <= k
    else:
        insulin = np.ones(len(starts), bool)
    t = starts + SEQ_LEN - 1
    meal = seq['MinutesSinceMeal'].to_numpy()[t] < rules['meal_lookback_minutes']
    return {'insulin': insulin, 'meal': meal}


def window_starts(seq: pd.DataFrame, rules: dict) -> np.ndarray:
    """Start indices of the kept windows of one sequence (rows in time order)."""
    starts = all_starts(len(seq))
    masks = rule_masks(seq, starts, rules)
    return starts[masks['insulin'] & masks['meal']]


def window_attrition(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Windows, observed targets and participants left after each rule."""
    steps = ['rule 1: no missing CGM', 'rule 2: insulin', 'rule 3: meal']
    n = {s: {'windows': 0, 'observed_targets': 0, 'participants': set()} for s in steps}
    for (ds, pt, _), seq in df.groupby(['DatasetName', 'PtID', 'SequenceID'], sort=False):
        starts = all_starts(len(seq))
        if not len(starts):
            continue
        m = rule_masks(seq, starts, rules)
        observed = seq['CGMObserved'].to_numpy()
        for step, keep in zip(steps, [np.ones(len(starts), bool), m['insulin'],
                                      m['insulin'] & m['meal']]):
            s = starts[keep]
            if len(s):
                n[step]['windows'] += len(s)
                n[step]['observed_targets'] += int(
                    observed[s[:, None] + SEQ_LEN + np.arange(PRED_LEN)].sum())
                n[step]['participants'].add((ds, pt))
    return pd.DataFrame([{'step': s, 'participants': len(v.pop('participants')), **v}
                         for s, v in n.items()])


if __name__ == '__main__':
    for path in sys.argv[1:]:
        df = load_preprocessed(path)
        rules = rules_of(df)
        print(path, rules)
        print(window_attrition(df, rules).to_string(index=False))
