"""DTS error grid zones from the published boundaries, and loading of result files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_utils import cluster_bootstrap_mean_ci, dts_zones, load_results, model_result_files  # noqa: E402


def test_dts_zones_at_known_points():
    ref = [100, 100, 50, 50, 50, 50, 50, 300, 300]
    pred = [100, 600, 59, 61, 87, 125, 180, 200, 40]
    assert list(dts_zones(ref, pred)) == list('AEABCDEBE')


def test_dts_zones_on_a_boundary_stay_in_the_inner_zone():
    # At ref = 50 the upper A/B boundary is pred = 60: points on the line are A.
    assert list(dts_zones([50, 50], [60, 60.01])) == ['A', 'B']


def test_dts_zones_get_worse_away_from_the_diagonal():
    ref = np.full(200, 150.0)
    order = 'ABCDE'
    for pred in (np.linspace(150, 600, 200), np.linspace(150, 0, 200)):
        zones = [order.index(z) for z in dts_zones(ref, pred)]
        assert zones[0] == 0
        assert all(b >= a for a, b in zip(zones, zones[1:]))


def test_participant_bootstrap_is_wider_when_participants_differ():
    # 20 participants of 50 predictions each, with an offset per participant:
    # the predictions of one participant are correlated.
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 50)
    values = rng.normal(0, 1, 20)[clusters] + rng.normal(0, 0.1, len(clusters))
    est, lo, hi = cluster_bootstrap_mean_ci(values, clusters, 2000, 95, seed=1)
    assert est == values.mean() and lo < est < hi
    # Close to the CI of the mean of 20 participant means, not of 1,000 rows.
    se = values.reshape(20, 50).mean(1).std(ddof=1) / np.sqrt(20)
    assert 0.8 < (hi - lo) / (2 * 1.96 * se) < 1.2


def test_load_results_skips_combined_files(tmp_path):
    row = {'horizon': [5], 'prediction': [100.0], 'label': [110.0]}
    pd.DataFrame(row).to_parquet(tmp_path / 'zoh_results.parquet')
    pd.DataFrame({'other': [1]}).to_parquet(tmp_path / 'combined_results.parquet')
    assert [p.name for p in model_result_files(tmp_path)] == ['zoh_results.parquet']
    assert load_results(tmp_path)['model'].tolist() == ['zoh']
