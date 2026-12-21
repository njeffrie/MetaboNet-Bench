"""Window selection rules shared by training and the benchmark (data/windowing.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.config import load_config  # noqa: E402
from data.windowing import SEQ_LEN, STEP, WINDOW_LEN, window_starts  # noqa: E402

RULES = load_config()['window_selection']
N = WINDOW_LEN + 5 * STEP


def seq(n=N, meal=0.0, insulin=1.0):
    return pd.DataFrame({'MinutesSinceMeal': np.full(n, meal, np.float32),
                         'Insulin': np.full(n, insulin)})


def test_windows_every_hour():
    assert list(window_starts(seq(), RULES)) == list(range(0, N - WINDOW_LEN + 1, STEP))
    assert len(window_starts(seq(WINDOW_LEN - 1), RULES)) == 0


def test_rule_2_zero_insulin():
    """No period of zero insulin longer than 2 h (24 steps) inside the input."""
    s = seq()
    s.loc[STEP:STEP + 24, 'Insulin'] = 0.0       # 25 zero steps: inputs of windows 0 and 1
    kept = window_starts(s, RULES)
    assert 0 not in kept and STEP not in kept and 2 * STEP in kept
    s.loc[STEP, 'Insulin'] = 1.0                 # 24 zero steps = exactly 2 h: kept
    assert 0 in window_starts(s, RULES) and STEP in window_starts(s, RULES)
    # Only the part of a period inside the input counts: 30 zeros at steps
    # 0-29 drop window 0, but window STEP sees only 18 of them.
    s = seq()
    s.loc[0:29, 'Insulin'] = 0.0
    kept = window_starts(s, RULES)
    assert 0 not in kept and STEP in kept
    # Zeros in the targets only do not matter.
    s = seq()
    s.loc[SEQ_LEN:SEQ_LEN + 11, 'Insulin'] = 0.0
    assert 0 in window_starts(s, RULES)
    # A longer allowed period keeps the window.
    s = seq()
    s.loc[0:29, 'Insulin'] = 0.0
    assert 0 in window_starts(s, {**RULES, 'max_zero_insulin_minutes': 150})


def test_rule_3_meal_before_t():
    """A carbohydrate entry in the 24 h up to the prediction time t."""
    assert len(window_starts(seq(meal=np.inf), RULES)) == 0
    t = SEQ_LEN - 1 + STEP                       # prediction time of window STEP
    s = seq()
    s.loc[t, 'MinutesSinceMeal'] = 24 * 60       # meal exactly 24 h before t: out
    assert STEP not in window_starts(s, RULES)
    s.loc[t, 'MinutesSinceMeal'] = 24 * 60 - 5   # 5 min later: in
    assert STEP in window_starts(s, RULES)
    s.loc[t, 'MinutesSinceMeal'] = 6 * 60
    assert STEP not in window_starts(s, {**RULES, 'meal_lookback_minutes': 6 * 60})
