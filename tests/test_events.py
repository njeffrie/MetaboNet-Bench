"""Synthetic checks of the event evaluation (events/core.py) and of the
prediction times (events/predict.py)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.config import load_config  # noqa: E402
from data.preprocess import write_preprocessed  # noqa: E402
from data.windowing import SEQ_LEN, load_preprocessed, rules_of, window_starts  # noqa: E402
from events.core import PRED_COLS, Grid, Params, evaluate, evaluate_frames, find_events, metrics  # noqa: E402
from events.predict import prediction_times  # noqa: E402

T0 = pd.Timestamp('2024-01-01')
FLAT = 150.0


def series(values, seq=1, pt='1', ds='X', start=0):
    """Observed truth rows; None marks a missing (or interpolated) step."""
    rows = [(ds, pt, seq, T0 + pd.Timedelta(minutes=5 * (start + i)), v)
            for i, v in enumerate(values) if v is not None]
    return pd.DataFrame(rows, columns=['DatasetName', 'PtID', 'SequenceID', 'DataDtTm', 'CGM'])


def preds(truth, alarms=(), low=50.0, flat=FLAT):
    """A forecast at every observed time: flat, except times in `alarms`
    (row timestamps) whose forecast is `low` everywhere."""
    p = truth[['DatasetName', 'PtID', 'SequenceID', 'DataDtTm']].copy()
    vals = np.full((len(p), 12), flat, np.float32)
    hit = p['DataDtTm'].isin([T0 + pd.Timedelta(minutes=5 * a) for a in alarms]).to_numpy()
    vals[hit] = low
    p[PRED_COLS] = vals
    return p


def run(truth, pred, thr=70, direction='below', A=70, leads=(0, 15, 30), **kw):
    grid = Grid.from_truth(truth)
    params = Params(min_leads=leads, alarm_thresholds=(A,), **kw)
    ev, counts, _ = evaluate_frames(grid, truth, pred, thr, direction, params, with_auc=False)
    summed = counts.groupby('min_lead').sum(numeric_only=True)
    return ev, summed


def dip(before=40, low=5, after=20, base=120.0, low_val=60.0):
    return [base] * before + [low_val] * low + [base] * after


def test_1_lead_time_min_lead():
    truth = series(dip())                       # onset at step 40
    ev, s = run(truth, preds(truth, alarms=[36]))   # alarm 20 min before
    assert len(ev) == 1 and ev['onset'].iloc[0] >= 0
    assert s.loc[15, 'tp'] == 1 and s.loc[15, 'fn'] == 0 and s.loc[15, 'ep_fp'] == 0
    assert s.loc[30, 'tp'] == 0 and s.loc[30, 'fn'] == 1
    assert s.loc[30, 'ep_late'] == 1 and s.loc[30, 'ep_fp'] == 0


def test_2_many_alarms_one_episode():
    truth = series(dip())
    ev, s = run(truth, preds(truth, alarms=range(28, 40)))
    for L in (0, 15):
        assert s.loc[L, 'tp'] == 1 and s.loc[L, 'ep_true'] == 1 and s.loc[L, 'ep_fp'] == 0


def test_3_isolated_alarm_is_false():
    truth = series([120.0] * 60)
    ev, s = run(truth, preds(truth, alarms=[10]))
    assert len(ev) == 0
    assert s.loc[15, 'ep_fp'] == 1 and s.loc[15, 'ep_true'] == 0


def test_4_short_rise_merges_dips():
    truth = series([120.0] * 20 + [60.0] * 3 + [80.0] * 2 + [60.0] * 3 + [120.0] * 10)
    ev, _ = run(truth, preds(truth))
    assert len(ev) == 1
    assert ev['end'].iloc[0] - ev['onset'].iloc[0] == 8


def test_5_two_points_no_event():
    truth = series([120.0] * 20 + [60.0] * 2 + [120.0] * 10)
    ev, _ = run(truth, preds(truth))
    assert len(ev) == 0


def test_6_missing_never_creates_or_extends():
    # two low readings, a missing step, one low reading: no event
    truth = series([120.0] * 20 + [60.0, 60.0, None, 60.0] + [120.0] * 10)
    ev, _ = run(truth, preds(truth))
    assert len(ev) == 0
    # event, then missing steps, then 3 readings above: the event ends at the
    # first reading above, and the missing steps never count as low
    truth = series([120.0] * 20 + [60.0] * 3 + [None, None] + [120.0] * 10)
    ev, _ = run(truth, preds(truth))
    assert len(ev) == 1 and ev['end'].iloc[0] - ev['onset'].iloc[0] == 5
    # with skip_unobserved, a missing step does not break a run
    truth = series([120.0] * 20 + [60.0, 60.0, None, 60.0] + [120.0] * 10)
    grid = Grid.from_truth(truth)
    ev, _, _ = evaluate_frames(grid, truth, preds(truth), 70, 'below',
                               Params(min_leads=(15,), alarm_thresholds=(70,)),
                               skip_unobserved=True, with_auc=False)
    assert len(ev) == 1


def test_7_alarms_inside_event_excluded():
    truth = series(dip(low=8))
    ev, s = run(truth, preds(truth, alarms=range(41, 47)))
    assert s.loc[15, 'ep_true'] + s.loc[15, 'ep_late'] + s.loc[15, 'ep_fp'] == 0


def test_8_hyper_mirrors_hypo():
    base = dip(low=6) + dip(before=30, low=3) + [120.0] * 30
    truth = series(base)
    alarms = [36, 50, 90]
    _, hypo = run(truth, preds(truth, alarms=alarms), thr=70, A=70)
    mirror = truth.copy()
    mirror['CGM'] = 250 - mirror['CGM']          # 70 -> 180
    pm = preds(mirror, alarms=alarms, low=250 - 50.0, flat=250 - FLAT)
    _, hyper = run(mirror, pm, thr=180, direction='above', A=180)
    cols = ['events', 'tp', 'fn', 'ep_true', 'ep_late', 'ep_fp', 'tn_blocks', 'pred_times',
            's_tp', 's_fp', 's_tn', 's_fn']
    pd.testing.assert_frame_equal(hypo[cols], hyper[cols])


def test_9_false_alarm_denominator():
    truth = series(dip(before=100, low=4, after=50))
    ev, s = run(truth, preds(truth, alarms=[10, 60]))
    assert s.loc[15, 'pred_times'] == len(truth) - 4     # 4 steps inside [onset, end)
    # false alarms per day count the time whose next 60 + 10 min are measured,
    # inside events too: every time but the last 14
    n_eval = len(truth) - 14
    assert s.loc[15, 'eval_times'] == n_eval and s.loc[15, 'ep_fp'] == 2
    m = metrics(s.loc[15])
    assert np.isclose(m['fa_per_day'], 2 / (n_eval * 5 / 1440))


def test_10_nothing_crosses_sequences():
    # two low readings at the end of one sequence, two at the start of the next
    a = series([120.0] * 20 + [60.0] * 2, seq=1)
    b = series([60.0] * 2 + [120.0] * 20, seq=2, start=22)
    truth = pd.concat([a, b], ignore_index=True)
    ev, _ = run(truth, preds(truth))
    assert len(ev) == 0
    # alarms on both sides of the split are two episodes (futures that run past
    # the end of a sequence count as evaluable here, to see the episodes)
    _, s = run(truth, preds(truth, alarms=[20, 23]), min_future_coverage=0.0)
    assert s.loc[15, 'ep_fp'] == 2
    # different participants, same times
    c = series([120.0] * 20, seq=3, pt='2')
    truth = pd.concat([series([120.0] * 20), c], ignore_index=True)
    _, s = run(truth, preds(truth, alarms=[5]), min_future_coverage=0.0)
    assert s.loc[15, 'ep_fp'] == 2


def test_censored_event():
    truth = series([120.0] * 20 + [60.0] * 4)
    ev, _ = run(truth, preds(truth))
    assert len(ev) == 1 and bool(ev['censored'].iloc[0])
    assert ev['end'].iloc[0] - ev['onset'].iloc[0] == 4


# ------------------------------------------------------------- core, by grid position

SIZE = 400


def run_core(cgm: dict, alarms: set, pred_times, leads=(0, 30), **kw):
    """cgm: grid position -> measured value (one sequence); alarms: prediction times
    with an alarm; pred_times: prediction times. Returns the per-lead counts summed."""
    pos = np.array(sorted(cgm), np.int64)
    val = np.array([cgm[p] for p in pos], float)
    ev = find_events(pos, val, np.zeros(len(pos), int), 70.0)
    pp = np.array(sorted(pred_times), np.int64)
    score = np.array([60.0 if p in alarms else 100.0 for p in pp])
    params = Params(min_leads=leads, alarm_thresholds=(70.0,), **kw)
    counts, _ = evaluate(SIZE, 1, ev, np.zeros(len(ev), int), pp, np.zeros(len(pp), int), score,
                         params, with_auc=False, obs_pos=pos)
    return ev, counts.set_index('min_lead')


def flat(a, b, v=120.0):
    return {p: v for p in range(a, b)}


def test_onset_is_first_of_three_readings():
    cgm = {0: 100, 1: 100, 2: 65, 3: 65, 4: 65, 5: 100, 6: 100, 7: 100}
    ev = find_events(np.arange(8), np.array([cgm[i] for i in range(8)], float),
                     np.zeros(8, int), 70.0)
    assert list(ev['onset']) == [2] and list(ev['end']) == [5]


def test_two_low_readings_are_not_an_event():
    v = np.array([100, 65, 65, 100, 100, 100], float)
    assert len(find_events(np.arange(6), v, np.zeros(6, int), 70.0)) == 0


def test_alarm_without_future_cgm_is_not_a_false_alarm():
    # measured CGM stops at 100: an alarm at 95 cannot be checked
    cgm = flat(0, 100)
    _, c = run_core(cgm, {95}, range(20, 100))
    assert c.loc[0, 'ep_fp'] == 0 and c.loc[0, 'ep_noneval'] == 1
    # the same alarm with 2 h of measured CGM after it is a false alarm
    _, c = run_core(flat(0, 200), {95}, range(20, 100))
    assert c.loc[0, 'ep_fp'] == 1 and c.loc[0, 'ep_noneval'] == 0


def test_one_missing_reading_makes_the_future_unknown():
    cgm = flat(0, 200)
    del cgm[100]                       # inside t+1 .. t+14 of t = 95
    _, c = run_core(cgm, {95}, range(20, 100))
    assert c.loc[0, 'ep_noneval'] == 1
    _, c = run_core(cgm, {95}, range(20, 100), min_future_coverage=0.9)
    assert c.loc[0, 'ep_fp'] == 1


def test_fa_per_day_counts_evaluable_time_inside_events():
    cgm = flat(0, 300)
    for p in range(150, 160):
        cgm[p] = 60.0                  # event 150 .. 159
    _, c = run_core(cgm, set(), range(100, 200))
    r = c.loc[0]
    assert r['eval_times'] == 100              # every time 100 .. 199 has its future
    assert r['eval_times_nonevent'] == 90      # minus the 10 times inside the event
    assert r['pred_times'] == 90


def test_same_events_for_every_lead():
    cgm = flat(0, 300)
    for p in range(150, 160):
        cgm[p] = 60.0
    # prediction times only at onset-12 .. onset-9: enough for L = 30 (4 of 7 steps),
    # not for L = 0 (4 of 13): the event is left out at both leads
    _, c = run_core(cgm, set(), range(138, 142))
    assert c.loc[30, 'evaluable_own'] == 1 and c.loc[0, 'evaluable_own'] == 0
    assert c.loc[30, 'evaluable'] == 0 and c.loc[0, 'evaluable'] == 0
    assert c.loc[30, 'fn'] == 0


def test_alarm_before_a_non_evaluable_event_is_true_not_false():
    cgm = flat(0, 300)
    for p in range(150, 160):
        cgm[p] = 60.0
    _, c = run_core(cgm, {139}, range(138, 142))
    r = c.loc[30]
    assert r['evaluable'] == 0 and r['tp'] == 0
    assert r['ep_true'] == 1 and r['ep_fp'] == 0


def test_detection_and_lead():
    cgm = flat(0, 300)
    for p in range(150, 160):
        cgm[p] = 60.0
    _, c = run_core(cgm, {140}, range(100, 150))
    assert c.loc[0, 'tp'] == 1 and c.loc[30, 'tp'] == 1      # alarm 50 min before onset
    _, c = run_core(cgm, {146}, range(100, 150))
    assert c.loc[0, 'tp'] == 1 and c.loc[30, 'fn'] == 1      # 20 min: too late for L = 30
    assert c.loc[30, 'ep_late'] == 1 and c.loc[30, 'ep_fp'] == 0
    m = metrics(c.loc[0])
    assert m['sensitivity'] == 1 and m['ppv'] == 1


def test_full_coverage_is_reachable_at_lead_zero():
    cgm = flat(0, 300)
    for p in range(150, 160):
        cgm[p] = 60.0
    _, c = run_core(cgm, set(), range(100, 150), min_coverage=1.0)
    assert c.loc[0, 'evaluable'] == 1 and c.loc[30, 'evaluable'] == 1


# ------------------------------------------------------------ prediction times

def test_prediction_times_are_the_benchmark_windows_every_5_min(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    rows = []
    for seq in range(3):
        insulin = np.full(n, 0.1)
        insulin[200:240 + 20 * seq] = 0          # a long zero-insulin period
        meal = np.where(np.arange(n) < 400, 0.0, 2000.0)   # no meal in the last day
        rows.append(pd.DataFrame({
            'PtID': f'p{seq}', 'SequenceID': seq, 'DatasetName': 'S',
            'DataDtTm': pd.date_range('2021-03-01', periods=n, freq='5min'),
            'CGM': 140.0, 'CGMObserved': rng.random(n) > 0.1, 'Insulin': insulin,
            'Carbs': 0.0, 'MinutesSinceMeal': meal}))
    write_preprocessed(pd.concat(rows), tmp_path / 'p.parquet', load_config())
    df = load_preprocessed(tmp_path / 'p.parquet')
    df = df.sort_values(['SequenceID', 'DataDtTm']).reset_index(drop=True)
    ends = prediction_times(df, rules_of(df))
    observed = df['CGMObserved'].to_numpy()
    assert observed[ends].all()
    for seq, part in df.groupby('SequenceID'):
        first = part.index[0]
        mine = ends[(ends >= first) & (ends <= part.index[-1])] - first - (SEQ_LEN - 1)
        # at the hourly starts: the benchmark windows whose prediction time is observed
        bench = window_starts(part.reset_index(drop=True), rules_of(df))
        bench = bench[observed[first + bench + SEQ_LEN - 1]]
        assert set(mine[mine % 12 == 0]) == set(bench)
        assert len(mine) > len(bench)


def test_predict_then_run_events(tmp_path):
    rng = np.random.default_rng(0)
    n = 800
    for cohort, n_pt in (('test', 3), ('validation', 2)):
        rows = [pd.DataFrame({
            'PtID': f'{cohort}{i}', 'SequenceID': i, 'DatasetName': 'S',
            'DataDtTm': pd.date_range('2021-03-01', periods=n, freq='5min'),
            'CGM': 120 + 70 * np.sin(np.arange(n) / 25 + i) + rng.normal(0, 3, n),
            'CGMObserved': True, 'Insulin': 0.1, 'Carbs': 0.0, 'MinutesSinceMeal': 0.0,
        }) for i in range(n_pt)]
        write_preprocessed(pd.concat(rows), tmp_path / f'{cohort}.parquet', load_config())
        subprocess.run([sys.executable, ROOT / 'events' / 'predict.py', '--cohort', cohort,
                        '--data_path', tmp_path / f'{cohort}.parquet', '--model', 'zoh,le',
                        '--out_dir', tmp_path / 'data'], check=True)
    pred = pd.read_parquet(tmp_path / 'data' / 'test_le_pred.parquet')
    assert len(pred) == 3 * (n - 192 + 1) and list(pred.columns[-12:]) == PRED_COLS
    cfg = json.loads((ROOT / 'events' / 'config.json').read_text())
    cfg.update(min_leads=[0, 15], bootstrap=50)          # a quicker run
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    subprocess.run([sys.executable, ROOT / 'events' / 'run_events.py', '--model', 'le',
                    '--config', tmp_path / 'config.json',
                    '--data_dir', tmp_path / 'data', '--out_dir', tmp_path / 'results',
                    '--participant_split', tmp_path / 'none.csv'], check=True)
    ops = pd.read_csv(tmp_path / 'results' / 'operating_points_le.csv')
    assert set(ops['event']) == {'hypo70', 'hypo54', 'hyper180', 'hyper250'}
    hypo = ops[(ops['event'] == 'hypo70') & (ops['min_lead'] == 0)]
    assert (hypo['sensitivity'] > 0.5).all() and hypo['sensitivity_lo'].notna().all()
