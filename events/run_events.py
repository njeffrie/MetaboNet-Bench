"""Event-based evaluation of hypo/hyper alarms: sweep, operating points, bootstrap.

Inputs, in --data_dir (from events/predict.py):
  <cohort>_cgm.parquet, <cohort>_<model>_pred.parquet

Definitions: events/core.py; parameters: events/config.json.

Outputs in --out_dir:
  events_<cohort>_<event>.parquet          true events (model independent)
  sweep_<model>.csv                        metrics per cohort x group x event x min_lead x alarm threshold
  per_participant_<model>.csv.gz           counts behind every sweep row
  operating_points_<model>.csv             thresholds chosen on validation, test metrics with
                                           95 % bootstrap CIs over participants

    python events/run_events.py --model ridge-cgm
"""
import json
import sys
import time
from pathlib import Path

import click
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from events.core import Grid, Params, evaluate_frames, metrics  # noqa: E402

COUNT_COLS = ['events', 'evaluable', 'evaluable_own', 'tp', 'fn', 'ep_true', 'ep_late', 'ep_fp',
              'ep_noneval', 'tn_blocks', 'pred_times', 'eval_times', 'eval_times_nonevent',
              's_tp', 's_fn', 's_fp', 's_tn']
CI_METRICS = ['sensitivity', 'ppv', 'f1', 'fa_per_day', 'fa_per_day_nonevent', 's_sensitivity',
              's_specificity', 's_ppv', 's_f1', 's_mcc']


def load_cohort(data_dir, cohort, model):
    truth = pd.read_parquet(data_dir / f'{cohort}_cgm.parquet')
    pred = pd.read_parquet(data_dir / f'{cohort}_{model}_pred.parquet')
    truth = truth.sort_values(['SequenceID', 'DataDtTm'], kind='stable').reset_index(drop=True)
    return truth, pred


def participant_groups(cohort, parts, split_path):
    """all, plus known / novel for the test set: MetaboNet test participants
    with / without rows in the training data (mixed_split in
    participant_split.csv from data/build_splits.py), when that file exists."""
    g = {'all': np.ones(len(parts), bool)}
    if cohort == 'test' and split_path.exists():
        split = pd.read_csv(split_path, dtype={'id': str})
        split = split[split['is_test'] & split['mixed_split']]
        known = set(zip(split['source_file'].astype(str), split['id'].astype(str)))
        k = np.array([(d, p) in known for d, p in zip(parts['DatasetName'].astype(str),
                                                       parts['PtID'].astype(str))])
        g['known'], g['novel'] = k, ~k
    return g


def summarize(counts, groups, cohort, model, event, gstats):
    """Pooled metrics per group, plus per-participant median / IQR."""
    rows = []
    for gname, gmask in groups.items():
        c = counts[gmask[counts['participant'].to_numpy()]]
        pooled = c.groupby(['min_lead', 'alarm_threshold'])[COUNT_COLS].sum()
        pp = c.assign(sens=c['tp'] / (c['tp'] + c['fn']).replace(0, np.nan),
                      fa=c['ep_fp'] / (c['eval_times'] * 5 / 1440).replace(0, np.nan))
        q = pp.groupby(['min_lead', 'alarm_threshold']).agg(
            pp_sens_median=('sens', 'median'), pp_sens_q25=('sens', lambda x: x.quantile(.25)),
            pp_sens_q75=('sens', lambda x: x.quantile(.75)),
            pp_fa_median=('fa', 'median'), pp_fa_q25=('fa', lambda x: x.quantile(.25)),
            pp_fa_q75=('fa', lambda x: x.quantile(.75)))
        for (L, A), r in pooled.iterrows():
            rows.append({'cohort': cohort, 'model': model, 'group': gname, 'event': event,
                         'min_lead': L, 'alarm_threshold': A,
                         'participants': int(gmask.sum()), **metrics(r), **q.loc[(L, A)].to_dict()})
    out = pd.DataFrame(rows)
    lead = gstats.dropna(subset=['alarm_threshold']) if 'alarm_threshold' in gstats else None
    if lead is not None and len(lead):
        out = out.merge(lead[['group', 'min_lead', 'alarm_threshold', 'lead_median', 'lead_q25',
                              'lead_q75']], on=['group', 'min_lead', 'alarm_threshold'], how='left')
    auc = gstats[gstats['alarm_threshold'].isna()] if 'alarm_threshold' in gstats else gstats
    auc = auc[['group', 'min_lead', 'auroc', 'auprc', 'prevalence']]
    return out.merge(auc, on=['group', 'min_lead'], how='left')


def choose(val_rows, direction, nominal, fa_target):
    """Operating points on validation: nominal A = event threshold, the most
    sensitive A with <= fa_target false alarms per day, and the A with max F1."""
    pts = {'nominal': nominal}
    ok = val_rows[val_rows['fa_per_day'] <= fa_target]
    if len(ok):
        best = ok.sort_values(['sensitivity', 'alarm_threshold'],
                              ascending=[False, direction == 'above']).iloc[0]
        pts[f'fa<={fa_target:g}/day'] = best['alarm_threshold']
    if val_rows['f1'].notna().any():
        pts['max_f1'] = val_rows.loc[val_rows['f1'].idxmax(), 'alarm_threshold']
    return pts


def bootstrap(c, n_boot, rng):
    """95 % CIs of pooled metrics, resampling participants."""
    m = c[COUNT_COLS].to_numpy(float)
    if len(m) == 0:
        return {}
    w = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=n_boot)
    sums = w @ m
    res = {}
    vals = {k: [] for k in CI_METRICS}
    for row in sums:
        r = metrics(pd.Series(row, index=COUNT_COLS))
        for k in CI_METRICS:
            vals[k].append(r[k])
    for k, v in vals.items():
        v = np.asarray(v, float)
        res[f'{k}_lo'], res[f'{k}_hi'] = np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() \
            else (np.nan, np.nan)
    return res


@click.command()
@click.option('--model', required=True)
@click.option('--config', default=str(ROOT / 'events' / 'config.json'), show_default=True)
@click.option('--cohorts', default='validation,test', show_default=True)
@click.option('--data_dir', default='events/data', show_default=True)
@click.option('--out_dir', default='events/results', show_default=True)
@click.option('--participant_split', default='data/splits/participant_split.csv', show_default=True,
              help='Known / novel test participants, when the file exists.')
@click.option('--min_coverage', type=float, default=None,
              help='Override the config min_coverage of the useful windows (sensitivity runs).')
def main(model, config, cohorts, data_dir, out_dir, participant_split, min_coverage):
    cfg = json.loads(Path(config).read_text())
    if min_coverage is not None:
        cfg['min_coverage'] = min_coverage
    split_path = ROOT / participant_split
    out = ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    sweep, per_part = [], []
    for cohort in cohorts.split(','):
        t0 = time.time()
        truth, pred = load_cohort(ROOT / data_dir, cohort, model)
        grid = Grid.from_truth(truth)
        groups = participant_groups(cohort, grid.participants, split_path)
        print(f'{cohort}: {len(grid.participants)} participants, {len(pred):,} prediction times '
              f'({", ".join(f"{k} {v.sum()}" for k, v in groups.items())})', flush=True)
        for ev_cfg in cfg['events']:
            a, b, s = ev_cfg['alarm_grid']
            params = Params(horizon_min=cfg['horizon_min'], n_alarm=cfg['n_alarm'],
                            merge_gap_min=cfg['merge_gap_min'], min_coverage=cfg['min_coverage'],
                            min_future_coverage=cfg['min_future_coverage'],
                            n_consecutive=cfg['n_consecutive'],
                            post_event_min=cfg['post_event_min'], late_as_fp=cfg['late_as_fp'],
                            min_leads=tuple(cfg['min_leads']),
                            alarm_thresholds=tuple(np.round(np.arange(a, b + s / 2, s), 2)))
            ev, counts, gstats = evaluate_frames(
                grid, truth, pred, ev_cfg['threshold'], ev_cfg['direction'], params,
                n_consecutive=cfg['n_consecutive'], skip_unobserved=cfg['skip_unobserved'],
                groups=groups)
            ev.join(grid.participants, on='participant').to_parquet(
                out / f'events_{cohort}_{ev_cfg["name"]}.parquet', index=False)
            sweep.append(summarize(counts, groups, cohort, model, ev_cfg['name'], gstats))
            per_part.append(counts.join(grid.participants, on='participant').assign(
                cohort=cohort, event=ev_cfg['name']))
            print(f'  {ev_cfg["name"]}: {len(ev):,} events [{time.time() - t0:.0f}s]', flush=True)
    sweep = pd.concat(sweep, ignore_index=True)
    sweep.to_csv(out / f'sweep_{model}.csv', index=False)
    per_part = pd.concat(per_part, ignore_index=True)
    per_part.to_csv(out / f'per_participant_{model}.csv.gz', index=False)

    # operating points: chosen on validation (all), applied unchanged to test
    if {'validation', 'test'} <= set(cohorts.split(',')):
        rng = np.random.default_rng(cfg['seed'])
        ops = []
        for ev_cfg in cfg['events']:
            for L in cfg['min_leads']:
                v = sweep[(sweep['cohort'] == 'validation') & (sweep['group'] == 'all')
                          & (sweep['event'] == ev_cfg['name']) & (sweep['min_lead'] == L)]
                for name, A in choose(v, ev_cfg['direction'], ev_cfg['threshold'],
                                      cfg['fa_target_per_day']).items():
                    for gname in sweep.loc[sweep['cohort'] == 'test', 'group'].unique():
                        t = sweep[(sweep['cohort'] == 'test') & (sweep['group'] == gname)
                                  & (sweep['event'] == ev_cfg['name']) & (sweep['min_lead'] == L)
                                  & np.isclose(sweep['alarm_threshold'], A)]
                        if not len(t):
                            continue
                        c = per_part[(per_part['cohort'] == 'test')
                                     & (per_part['event'] == ev_cfg['name'])
                                     & (per_part['min_lead'] == L)
                                     & np.isclose(per_part['alarm_threshold'], A)]
                        if gname != 'all':
                            gm = participant_groups('test', c[['DatasetName', 'PtID']]
                                                    .reset_index(drop=True), split_path)[gname]
                            c = c[gm]
                        ops.append({'model': model, 'event': ev_cfg['name'], 'min_lead': L,
                                    'operating_point': name, 'alarm_threshold': A,
                                    **t.iloc[0].drop(['cohort', 'model', 'event', 'min_lead',
                                                      'alarm_threshold']).to_dict(),
                                    **bootstrap(c, cfg['bootstrap'], rng)})
        pd.DataFrame(ops).to_csv(out / f'operating_points_{model}.csv', index=False)
    print('written', out)


if __name__ == '__main__':
    main()
