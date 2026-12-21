"""Event-based evaluation of hypo/hyper alarms on continuous forecasts: the core.

Everything lives on one integer time axis, the *grid*: each sequence (a
participant's series between CGM gaps > 20 min) occupies consecutive 5-min
steps, and sequences are put end to end with PAD empty steps between them,
more than any window used here. So no run, window or alarm episode can cross a
sequence (hence a participant) boundary.

Hyper evaluation reuses the hypo code on mirrored values: "above T" is
"-value below -T". Pass mirrored CGM, forecasts and thresholds.

Definitions (all lengths in grid steps of 5 min):

Events (observed CGM only), per sequence:
- onset = first of n consecutive observed readings below T;
- end   = first of n consecutive observed readings >= T (exclusive end);
- an event still open at the end of its sequence ends after its last reading
  and is flagged censored.
"Consecutive" (skip_unobserved=False, default): adjacent grid steps, so an
interpolated or missing step breaks a run. With skip_unobserved=True,
non-observed steps are skipped and runs only break at sequence ends.

Alarms: score m(t) = min over j of max(yhat_j .. yhat_{j+n_alarm-1}) over the
first `horizon` steps; alarm(t) = m(t) < A, i.e. the forecast holds n_alarm
consecutive values below A. Times inside an event, [onset, end + post), are
not prediction times. Alarms <= merge steps apart form one episode.

Future evaluability (one mask for every model and event): a prediction time t
has an evaluable future if at least min_future_coverage of the grid steps
t+1 .. t+H+n-1 hold a measured reading, i.e. the reference CGM can tell whether
an event starts in the next H steps, including the n-1 readings that confirm an
onset. (The DTS CGM guideline, section 7.3.2, leaves out of the false-alert
rate the alerts whose reference values are unavailable.)

Matching, for event k and minimum lead L: useful window W_k = [onset - H, onset - L].
- detected (TP) if an alarm lies in W_k, missed (FN) otherwise; lead time =
  onset - earliest alarm in W_k;
- not evaluable if, for at least one of the minimum leads of the run, fewer than
  min_coverage of the window's steps before the onset are prediction times: every lead is scored on
  the same evaluable events (count `evaluable`; `evaluable_own` is the count
  with the window of this lead only).
Episodes: true if an alarm lies in some W_k (of any event, evaluable or not);
late if not true but an alarm lies in some (onset - L, onset); otherwise a false
alarm (FP) if at least one of its alarm times has an evaluable future, and not
evaluable (ep_noneval) if none has.
Time: eval_times = prediction times with an evaluable future, inside events
included (the denominator of false alarms per day); eval_times_nonevent = the
same outside events (false alarms per 24 h of non-event monitoring); pred_times =
prediction times outside events.
TN convention: prediction times outside events and outside every
[onset - H, onset) with an evaluable future, cut in fixed 12-step blocks of the
grid; a block with at least min_coverage of its steps covered and no alarm is a TN.

Sample level, for each prediction time t: y = 1 if an onset falls in
[t + L, t + H]; y = 0 if none falls in (t, t + H] and the future of t is
evaluable; t is left out otherwise (next onset in (t, t + L), or no onset seen
and the future not evaluable). Prediction = alarm(t); threshold-free score = -m(t).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PAD = 64          # empty grid steps between sequences (> horizon + merge gap)
BLOCK = 12        # TN block length (60 min)
STEP_NS = 5 * 60 * 10 ** 9


# --------------------------------------------------------------------------- grid

@dataclass
class Grid:
    """Maps (SequenceID, time) to grid positions; participants are numbered 0..P-1."""
    seq_ids: np.ndarray          # sorted unique SequenceID
    seq_start: np.ndarray        # first time of each sequence, in 5-min steps
    seq_base: np.ndarray         # grid position of each sequence's first step
    seq_part: np.ndarray         # participant index of each sequence
    participants: pd.DataFrame   # DatasetName, PtID, index = participant index
    size: int

    @classmethod
    def from_truth(cls, truth: pd.DataFrame) -> 'Grid':
        steps = truth['DataDtTm'].values.astype('datetime64[ns]').astype(np.int64) // STEP_NS
        df = pd.DataFrame({'seq': truth['SequenceID'].to_numpy(), 'step': steps,
                           'ds': truth['DatasetName'].astype(str).to_numpy(),
                           'pt': truth['PtID'].astype(str).to_numpy()})
        g = df.groupby('seq', sort=True).agg(start=('step', 'min'), stop=('step', 'max'),
                                            ds=('ds', 'first'), pt=('pt', 'first'))
        parts = g[['ds', 'pt']].drop_duplicates().reset_index(drop=True)
        parts.columns = ['DatasetName', 'PtID']
        pidx = pd.MultiIndex.from_frame(parts)
        seq_part = pidx.get_indexer(pd.MultiIndex.from_frame(g[['ds', 'pt']]))
        length = (g['stop'] - g['start'] + 1).to_numpy()
        base = np.concatenate([[0], np.cumsum(length + PAD)[:-1]])
        return cls(g.index.to_numpy(), g['start'].to_numpy(), base, seq_part, parts,
                   int(base[-1] + length[-1] + PAD))

    def positions(self, seq: np.ndarray, times) -> tuple[np.ndarray, np.ndarray]:
        """Grid positions and participant indices of (SequenceID, DataDtTm) rows."""
        k = np.searchsorted(self.seq_ids, seq)
        if np.any(k >= len(self.seq_ids)) or np.any(self.seq_ids[np.minimum(k, len(self.seq_ids) - 1)] != seq):
            raise ValueError('sequence not in the truth file')
        steps = np.asarray(times).astype('datetime64[ns]').astype(np.int64) // STEP_NS
        return self.seq_base[k] + steps - self.seq_start[k], self.seq_part[k]


# ------------------------------------------------------------------------- events

def find_events(pos: np.ndarray, val: np.ndarray, seq: np.ndarray, thr: float,
                n: int = 3, skip_unobserved: bool = False) -> pd.DataFrame:
    """Events below `thr` from observed readings sorted by grid position.

    pos, val, seq: grid position, value and sequence of every observed reading.
    Returns onset, end (exclusive grid positions), nadir, duration_min,
    censored, row_onset, row_end (row indices).
    """
    m = len(pos)
    if m == 0:
        return _no_events()
    below = val < thr
    brk = np.ones(m, bool)                      # a new run starts at row i
    brk[1:] = (seq[1:] != seq[:-1]) | (below[1:] != below[:-1])
    if not skip_unobserved:
        brk[1:] |= np.diff(pos) != 1
    starts = np.flatnonzero(brk)
    lengths = np.diff(np.append(starts, m))
    long_ = lengths >= n
    lb = starts[long_ & below[starts]]          # rows starting a long below run
    la = starts[long_ & ~below[starts]]         # rows starting a long above run
    if not len(lb):
        return _no_events()
    # last row of every sequence, to censor events
    seq_last = np.flatnonzero(np.append(seq[1:] != seq[:-1], True))
    # an LB row is an onset if it is the first LB of its sequence or an LA
    # lies strictly between it and the previous LB of the same sequence
    first_in_seq = np.ones(len(lb), bool)
    first_in_seq[1:] = seq[lb[1:]] != seq[lb[:-1]]
    la_between = np.zeros(len(lb), bool)
    if len(la):
        j = np.searchsorted(la, lb[:-1], side='right')   # first LA after the previous LB
        ok = j < len(la)
        la_between[1:][ok] = la[j[ok]] < lb[1:][ok]
    onset_rows = lb[first_in_seq | la_between]
    # end: first LA after onset in the same sequence, else censored
    j = np.searchsorted(la, onset_rows, side='right') if len(la) else np.full(len(onset_rows), 0)
    last = seq_last[np.searchsorted(seq_last, onset_rows)]
    has_end = (j < len(la))
    end_rows = np.where(has_end, la[np.minimum(j, len(la) - 1)] if len(la) else 0, last + 1)
    censored = ~has_end | (end_rows > last)
    end_rows = np.where(censored, last + 1, end_rows)
    onset = pos[onset_rows]
    end = np.where(censored, pos[last] + 1, pos[np.minimum(end_rows, m - 1)])
    nadir = _segment_min(val, onset_rows, end_rows)
    return pd.DataFrame({'onset': onset, 'end': end, 'nadir': nadir,
                         'duration_min': (end - onset) * 5, 'censored': censored,
                         'row_onset': onset_rows, 'row_end': end_rows})


def _no_events() -> pd.DataFrame:
    return pd.DataFrame({c: np.zeros(0, t) for c, t in [
        ('onset', np.int64), ('end', np.int64), ('nadir', float), ('duration_min', np.int64),
        ('censored', bool), ('row_onset', np.int64), ('row_end', np.int64)]})


def _segment_min(val, a, b):
    """min(val[a_i:b_i]) for sorted, non-overlapping, non-empty segments."""
    v = np.append(val, np.inf)
    idx = np.empty(2 * len(a), np.int64)
    idx[0::2], idx[1::2] = a, b
    return np.minimum.reduceat(v, idx)[0::2]


# ------------------------------------------------------------------------- alarms

def alarm_score(pred: np.ndarray, horizon_steps: int = 12, n_alarm: int = 3) -> np.ndarray:
    """m(t) = min_j max(pred[:, j:j+n_alarm]) over the first horizon_steps steps."""
    p = np.asarray(pred, np.float32)[:, :horizon_steps]
    if n_alarm <= 1:
        return p.min(axis=1)
    w = np.lib.stride_tricks.sliding_window_view(p, n_alarm, axis=1).max(axis=2)
    return w.min(axis=1)


def interval_cover(size: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean grid marking the union of [a_i, b_i] (inclusive); empty if b < a."""
    keep = b >= a
    d = np.zeros(size + 1, np.int32)
    np.add.at(d, np.clip(a[keep], 0, size), 1)
    np.add.at(d, np.clip(b[keep] + 1, 0, size), -1)
    return np.cumsum(d[:-1]) > 0


# --------------------------------------------------------------------- evaluation

@dataclass
class Params:
    horizon_min: int = 60
    n_alarm: int = 3
    merge_gap_min: int = 30
    min_coverage: float = 0.5
    min_future_coverage: float = 1.0
    n_consecutive: int = 3
    post_event_min: int = 0
    late_as_fp: bool = False
    min_leads: tuple = (0, 5, 10, 15, 20, 30)
    alarm_thresholds: tuple = field(default_factory=lambda: tuple(np.arange(50, 130.1, 2.5)))


def future_coverage(grid_size: int, obs_pos: np.ndarray, pos: np.ndarray, span: int) -> np.ndarray:
    """Share of the grid steps pos+1 .. pos+span that hold a measured reading."""
    obs = np.zeros(grid_size, np.int64)
    obs[np.asarray(obs_pos, np.int64)] = 1
    cum = np.concatenate([[0], np.cumsum(obs)])
    a = np.clip(pos + 1, 0, grid_size)
    b = np.clip(pos + span + 1, 0, grid_size)
    return (cum[b] - cum[a]) / span


def evaluate(grid_size: int, n_part: int, events: pd.DataFrame, ev_part: np.ndarray,
             pred_pos: np.ndarray, pred_part: np.ndarray, score: np.ndarray,
             params: Params, groups: dict | None = None, with_auc: bool = True,
             obs_pos: np.ndarray | None = None):
    """Sweep alarm thresholds and minimum leads.

    events: from find_events (grid positions). pred_pos/pred_part/score: the
    kept prediction times (sorted by position) and their alarm score m(t).
    obs_pos: grid positions of the measured readings (future evaluability); None
    = every future is evaluable.
    groups: name -> boolean array over participants (for group lead times and AUCs).
    Returns (per_participant counts DataFrame, group stats DataFrame).
    """
    H = params.horizon_min // 5
    merge = params.merge_gap_min // 5
    post = params.post_event_min // 5
    groups = groups or {'all': np.ones(n_part, bool)}
    onset = events['onset'].to_numpy(np.int64)
    end = events['end'].to_numpy(np.int64)
    ev_part = np.asarray(ev_part)

    # future evaluability of every prediction time (model and event independent)
    if obs_pos is None:
        fut_all = np.ones(len(pred_pos), bool)
    else:
        span = H + params.n_consecutive - 1
        fut_all = future_coverage(grid_size, obs_pos, pred_pos, span) >= params.min_future_coverage
    n_eval = np.bincount(pred_part[fut_all], minlength=n_part)

    # prediction times outside events (and the post-event exclusion)
    in_event = interval_cover(grid_size, onset, end - 1 + post)
    ok = ~in_event[pred_pos]
    pos, part, m, fok = pred_pos[ok], pred_part[ok], score[ok], fut_all[ok]
    n_pred = np.bincount(part, minlength=n_part)
    n_eval_nonevent = np.bincount(part[fok], minlength=n_part)

    # TN blocks: prediction times outside every [onset - H, onset), evaluable future
    pre_any = interval_cover(grid_size, onset - H, onset - 1)
    tn_mask = ~pre_any[pos] & fok
    blk = pos[tn_mask] // BLOCK
    blk_ids, blk_first, blk_cnt = np.unique(blk, return_index=True, return_counts=True)
    blk_part = part[tn_mask][blk_first]
    blk_full = blk_cnt >= params.min_coverage * BLOCK

    # next onset after each prediction time (for sample-level labels)
    order = np.argsort(onset)
    on_sorted = onset[order]
    k = np.searchsorted(on_sorted, pos, side='right')
    dist = np.where(k < len(on_sorted), on_sorted[np.minimum(k, len(on_sorted) - 1)] - pos, 10 ** 9) \
        if len(on_sorted) else np.full(len(pos), 10 ** 9)

    # evaluable events: window coverage for every minimum lead of the run
    own = {}
    for L_min in params.min_leads:
        # the onset itself is inside the event, never a prediction time: coverage counts
        # the window steps before it
        w_a, w_b = onset - H, np.minimum(onset - L_min // 5, onset - 1)
        cov = (np.searchsorted(pos, w_b, side='right')
               - np.searchsorted(pos, w_a, side='left')) / (w_b - w_a + 1)
        own[L_min] = cov >= params.min_coverage
    evaluable = np.logical_and.reduce(list(own.values())) if own else np.ones(len(onset), bool)

    rows, gstats = [], []
    for L_min in params.min_leads:
        L = L_min // 5
        w_a, w_b = onset - H, onset - L
        in_w = interval_cover(grid_size, w_a, w_b)
        in_late = interval_cover(grid_size, onset - L + 1, onset - 1) if L > 1 else \
            np.zeros(grid_size, bool)
        # sample-level labels: 1 positive, 0 negative, -1 left out
        y = np.where((dist >= max(L, 1)) & (dist <= H), 1, np.where(dist > H, 0, -1))
        if L == 0:
            y = np.where(dist <= H, 1, 0)
        y = np.where((y == 0) & ~fok, -1, y)         # no onset seen, future not evaluable
        lab = y >= 0
        if with_auc:
            for gname, gmask in groups.items():
                sel = lab & gmask[part]
                gstats.append({'min_lead': L_min, 'group': gname,
                               **_auc(y[sel], -m[sel])})

        for A in params.alarm_thresholds:
            al = m < A
            ap, apart = pos[al], part[al]
            # events
            idx = np.searchsorted(ap, w_a, side='left')
            first = np.where(idx < len(ap), ap[np.minimum(idx, max(len(ap) - 1, 0))] if len(ap) else 0, -1)
            det = (idx < len(ap)) & (first <= w_b) & (first >= w_a) if len(ap) else np.zeros(len(onset), bool)
            lead = np.where(det, (onset - first) * 5, np.nan)
            tp = det & evaluable
            fn = ~det & evaluable
            # episodes
            if len(ap):
                new = np.ones(len(ap), bool)
                new[1:] = np.diff(ap) > merge
                eid = np.cumsum(new) - 1
                ep_part = apart[new]
                ep_true = np.bincount(eid, in_w[ap]) > 0
                ep_late = ~ep_true & (np.bincount(eid, in_late[ap]) > 0)
                ep_fok = np.bincount(eid, fok[al]) > 0      # some alarm time has a known future
                cand = ~ep_true & (~ep_late | params.late_as_fp)
                ep_fp = cand & ep_fok
                ep_noneval = cand & ~ep_fok
                ep_late = ep_late & ~params.late_as_fp
                tn_al = np.unique(ap[tn_mask[al]] // BLOCK)
            else:
                ep_part = np.zeros(0, int)
                ep_true = ep_late = ep_fp = ep_noneval = np.zeros(0, bool)
                tn_al = np.zeros(0, int)
            tn_blk = blk_full & ~np.isin(blk_ids, tn_al)
            # sample level
            s_tp = lab & (y == 1) & al
            s_fn = lab & (y == 1) & ~al
            s_fp = lab & (y == 0) & al
            s_tn = lab & (y == 0) & ~al
            bc = lambda w, p=part: np.bincount(p, weights=w, minlength=n_part)  # noqa: E731
            eb = lambda w: np.bincount(ev_part, weights=w, minlength=n_part)  # noqa: E731
            pb = lambda w: np.bincount(ep_part, weights=w, minlength=n_part)  # noqa: E731
            rows.append(pd.DataFrame({
                'participant': np.arange(n_part), 'min_lead': L_min, 'alarm_threshold': A,
                'events': eb(np.ones(len(onset))), 'evaluable': eb(evaluable.astype(float)),
                'evaluable_own': eb(own[L_min].astype(float)),
                'tp': eb(tp.astype(float)), 'fn': eb(fn.astype(float)),
                'ep_true': pb(ep_true.astype(float)), 'ep_late': pb(ep_late.astype(float)),
                'ep_fp': pb(ep_fp.astype(float)), 'ep_noneval': pb(ep_noneval.astype(float)),
                'tn_blocks': np.bincount(blk_part, weights=tn_blk.astype(float), minlength=n_part),
                'pred_times': n_pred, 'eval_times': n_eval, 'eval_times_nonevent': n_eval_nonevent,
                's_tp': bc(s_tp.astype(float)), 's_fn': bc(s_fn.astype(float)),
                's_fp': bc(s_fp.astype(float)), 's_tn': bc(s_tn.astype(float)),
            }))
            for gname, gmask in groups.items():
                l = lead[tp & gmask[ev_part]]
                gstats.append({'min_lead': L_min, 'alarm_threshold': A, 'group': gname,
                               'lead_median': np.median(l) if len(l) else np.nan,
                               'lead_q25': np.percentile(l, 25) if len(l) else np.nan,
                               'lead_q75': np.percentile(l, 75) if len(l) else np.nan})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(gstats)


def _auc(y, s):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if len(y) == 0 or y.min() == y.max():
        return {'auroc': np.nan, 'auprc': np.nan, 'prevalence': float(y.mean()) if len(y) else np.nan}
    return {'auroc': roc_auc_score(y, s), 'auprc': average_precision_score(y, s),
            'prevalence': float(y.mean())}


# ------------------------------------------------------------------------ metrics

def metrics(c: pd.DataFrame | pd.Series) -> dict:
    """Event and sample metrics from summed counts."""
    def div(a, b):
        return a / b if b else np.nan
    sens = div(c['tp'], c['tp'] + c['fn'])
    ppv = div(c['ep_true'], c['ep_true'] + c['ep_fp'])
    days = c['eval_times'] * 5 / 1440                       # evaluable time, events included
    days_nonevent = c['eval_times_nonevent'] * 5 / 1440
    episodes = c['ep_true'] + c['ep_late'] + c['ep_fp'] + c['ep_noneval']
    s_sens = div(c['s_tp'], c['s_tp'] + c['s_fn'])
    s_spec = div(c['s_tn'], c['s_tn'] + c['s_fp'])
    s_ppv = div(c['s_tp'], c['s_tp'] + c['s_fp'])
    s_npv = div(c['s_tn'], c['s_tn'] + c['s_fn'])
    tp, fp, tn, fn = (float(c[k]) for k in ('s_tp', 's_fp', 's_tn', 's_fn'))
    mcc_d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        'events': c['events'], 'evaluable': c['evaluable'],
        'not_evaluable': c['events'] - c['evaluable'],
        'sensitivity': sens, 'ppv': ppv,
        'f1': div(2 * sens * ppv, sens + ppv) if not (np.isnan(sens) or np.isnan(ppv)) else np.nan,
        'evaluable_pct': 100 * div(c['evaluable'], c['events']),
        'fa_per_day': div(c['ep_fp'], days),
        'fa_per_day_nonevent': div(c['ep_fp'], days_nonevent),
        'late_episodes': c['ep_late'], 'noneval_episodes': c['ep_noneval'],
        'late_pct': 100 * div(c['ep_late'], episodes),
        'noneval_pct': 100 * div(c['ep_noneval'], episodes),
        'fp_episodes': c['ep_fp'], 'true_episodes': c['ep_true'],
        'specificity_blocks': div(c['tn_blocks'], c['tn_blocks'] + c['ep_fp']),
        's_sensitivity': s_sens, 's_specificity': s_spec, 's_ppv': s_ppv, 's_npv': s_npv,
        's_f1': div(2 * tp, 2 * tp + fp + fn),
        's_mcc': div(tp * tn - fp * fn, mcc_d),
        's_balanced_accuracy': (s_sens + s_spec) / 2,
        'days': days, 'days_nonevent': days_nonevent,
    }


# ---------------------------------------------------------------- frames to counts

PRED_COLS = [f'pred_{5 * i}' for i in range(1, 13)]


def evaluate_frames(grid: Grid, truth: pd.DataFrame, pred: pd.DataFrame, event_threshold: float,
                    direction: str, params: Params, n_consecutive: int = 3,
                    skip_unobserved: bool = False, groups: dict | None = None,
                    with_auc: bool = True):
    """Events, then the sweep, for one cohort, model and event threshold.

    truth: observed CGM (SequenceID, DataDtTm, CGM), sorted by SequenceID, time.
    pred: kept prediction times (SequenceID, DataDtTm, pred_5 .. pred_60).
    direction 'below' (hypo) or 'above' (hyper, by mirroring).
    """
    sign = 1.0 if direction == 'below' else -1.0
    tpos, tpart = grid.positions(truth['SequenceID'].to_numpy(), truth['DataDtTm'].values)
    o = np.argsort(tpos, kind='stable')
    tpos, tpart = tpos[o], tpart[o]
    val = sign * truth['CGM'].to_numpy(np.float64)[o]
    seq = truth['SequenceID'].to_numpy()[o]
    ev = find_events(tpos, val, seq, sign * event_threshold, n=n_consecutive,
                     skip_unobserved=skip_unobserved)
    ev_part = tpart[ev['row_onset'].to_numpy(np.int64)] if len(ev) else np.zeros(0, int)
    ev['nadir'] = sign * ev['nadir'].astype(float)

    ppos, ppart = grid.positions(pred['SequenceID'].to_numpy(), pred['DataDtTm'].values)
    o = np.argsort(ppos, kind='stable')
    score = alarm_score(sign * pred[PRED_COLS].to_numpy(np.float32)[o],
                        params.horizon_min // 5, params.n_alarm)
    p = Params(**{**params.__dict__,
                  'alarm_thresholds': tuple(sign * a for a in params.alarm_thresholds)})
    counts, gstats = evaluate(grid.size, len(grid.participants), ev, ev_part, ppos[o], ppart[o],
                              score, p, groups=groups, with_auc=with_auc, obs_pos=tpos)
    for df in (counts, gstats):
        if 'alarm_threshold' in df:
            df['alarm_threshold'] = sign * df['alarm_threshold']
    ev['participant'] = ev_part
    return ev.drop(columns=['row_onset', 'row_end']), counts, gstats
