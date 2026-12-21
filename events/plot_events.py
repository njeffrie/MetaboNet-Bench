"""Figures of the event evaluation (run_events.py outputs).

- curves_<event>_<cohort>.png: event sensitivity against false alarms per day,
  one line per minimum lead, one panel per model (all participants);
- pr_<event>_<cohort>.png: sample-level precision against recall, one line per
  model, at the default minimum lead.

Figures are written next to the results.

    python events/plot_events.py --models zoh,le,ridge-cgm,lightgbm-cgm
"""
import sys
from pathlib import Path

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import figures.model_styles  # noqa: E402,F401  (applies the figure style)


@click.command()
@click.option('--models', required=True)
@click.option('--results', default='events/results', show_default=True,
              help='run_events.py output folder.')
@click.option('--cohort', default='test', show_default=True)
@click.option('--group', default='all', show_default=True)
@click.option('--min_lead', default=15, show_default=True)
def main(models, results, cohort, group, min_lead):
    res = ROOT / results
    models = [m for m in models.split(',') if (res / f'sweep_{m}.csv').exists()]
    sweep = pd.concat([pd.read_csv(res / f'sweep_{m}.csv') for m in models])
    sweep = sweep[(sweep['cohort'] == cohort) & (sweep['group'] == group)]
    for event, s in sweep.groupby('event'):
        fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.2),
                                 sharex=True, sharey=True, squeeze=False)
        for ax, m in zip(axes[0], models):
            for L, d in s[s['model'] == m].groupby('min_lead'):
                d = d.sort_values('alarm_threshold')
                ax.plot(d['fa_per_day'], d['sensitivity'], marker='.', ms=3, label=f'{L} min')
            ax.set_title(m)
            ax.set_xlabel('false alarms / day')
            ax.grid(alpha=.3)
        axes[0][0].set_ylabel('event sensitivity')
        axes[0][-1].legend(title='min lead')
        fig.suptitle(f'{event}, {cohort}, {group}')
        fig.tight_layout()
        fig.savefig(res / f'curves_{event}_{cohort}.png')
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4, 3.5))
        for m in models:
            d = s[(s['model'] == m) & (s['min_lead'] == min_lead)].sort_values('alarm_threshold')
            auprc = d['auprc'].iloc[0] if len(d) else float('nan')
            ax.plot(d['s_sensitivity'], d['s_ppv'], marker='.', ms=3, label=f'{m} (AUPRC {auprc:.2f})')
        prevalence = s.loc[s['min_lead'] == min_lead, 'prevalence'].dropna()
        if len(prevalence):  # the same for every model
            ax.axhline(prevalence.iloc[0], color='grey', ls=':', lw=1, label='prevalence')
        ax.set_xlabel('recall (sample level)')
        ax.set_ylabel('precision')
        ax.set_title(f'{event}, min lead {min_lead} min')
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(res / f'pr_{event}_{cohort}.png')
        plt.close(fig)
    print('written', res)


if __name__ == '__main__':
    main()
