"""The figure pipeline on a small synthetic combined parquet: summary, then every figure."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / 'figures'


def combined(n=400, models=('zoh', 'lstm-cgm', 'gluforecast-cgm-insulin-carbs')):
    rng = np.random.default_rng(0)
    rows = []
    for k, model in enumerate(models):
        label = rng.uniform(50, 350, (n, 12))
        d = pd.DataFrame({'model': model, 'dataset': 'S', 'user_id': rng.integers(0, 10, n).astype(str),
                          'timestamp_t0': pd.Timestamp('2021-03-01') + pd.to_timedelta(np.arange(n) * 60, 'min'),
                          'cgm_at_t0': rng.uniform(50, 350, n), 'cgm_std': 40.0, 'age': 30.0,
                          'carbs': rng.choice([0.0, 30.0], n)})
        for t in range(12):
            d[f'label_t{t}'] = label[:, t]
            d[f'pred_t{t}'] = label[:, t] + rng.normal(0, 10 + 2 * t + 3 * k, n)
        for i in range(1, 6):
            d[f'carbs_tminus_{i}'] = rng.choice([0.0, 30.0], n)
            d[f'insulin_tminus_{i}'] = rng.choice([0.0, 3.0], n)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_summary_then_figures(tmp_path):
    df = combined()
    df.to_parquet(tmp_path / 'combined.parquet')
    # carb records of the test data (MetaboNet columns), for the meal conditions
    t = pd.date_range('2021-02-28', '2021-03-02', freq='5min')
    rng = np.random.default_rng(1)
    pd.concat([pd.DataFrame({'source_file': 'S', 'id': str(u), 'date': t,
                             'carbs': np.where(rng.random(len(t)) < 0.01, 40.0, 0.0)})
               for u in range(10)]).to_parquet(tmp_path / 'test.parquet')
    run = lambda script, *args: subprocess.run(  # noqa: E731
        [sys.executable, FIGURES / script, *args], cwd=tmp_path, check=True)
    run('summarize_results.py', '--input', 'combined.parquet', '--out_dir', 'summary',
        '--test_data', 'test.parquet')
    s = pd.read_parquet(tmp_path / 'summary' / 'by_participant.parquet')
    # RMSE from the summary sums equals RMSE computed directly
    z = df[df['model'] == 'zoh']
    direct = np.sqrt(((z['pred_t5'] - z['label_t5']) ** 2).mean())
    h30 = s[(s['model'] == 'zoh') & (s['horizon'] == 30)]
    assert np.isclose(np.sqrt(h30['sum_se'].sum() / h30['n'].sum()), direct)
    assert set(pd.read_parquet(tmp_path / 'summary' / 'dts_zones.parquet')['zone']) <= set('ABCDE')

    run('plot_model_rmse.py', '--summary', 'summary', '--output', 'a.png')
    run('plot_rmse_by_bg.py', '--summary', 'summary', '--combined', '--horizon', '30', '--output', 'b.png')
    run('plot_meal_correction_combined.py', '--summary', 'summary', '--output', 'c.png')
    run('plot_dts_rmse_column.py', '--summary', 'summary', '--output', 'd.png')
    assert all((tmp_path / f'{x}.png').stat().st_size > 0 for x in 'abcd')
