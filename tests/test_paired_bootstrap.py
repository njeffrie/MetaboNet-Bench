import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paired_bootstrap import paired_differences  # noqa: E402


def test_pairing_removes_the_shared_participant_difficulty():
    # Participants differ a lot in difficulty, shared by both models; model b
    # is slightly worse on every prediction.
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 100)
    hard = rng.uniform(5, 40, 40)[clusters]
    err_a = rng.normal(0, 1, len(clusters)) * hard
    err_b = err_a * 1.05
    values = {"rmse": np.stack([err_a ** 2, err_b ** 2], axis=1)}
    (row,) = paired_differences(values, clusters, ["a", "b"], 2000, 95, rng_seed=1)
    rmse_a, rmse_b = np.sqrt((err_a ** 2).mean()), np.sqrt((err_b ** 2).mean())
    assert np.isclose(row["rmse_diff"], rmse_a - rmse_b)
    assert row["rmse_diff_ci_upper"] < 0          # b is worse, and it shows
    assert row["rmse_p"] == 1 / 2000 and row["rmse_p_normal"] < 1e-6
    assert row["n_participants"] == 40


def test_cli_compares_every_pair(tmp_path):
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({'dataset': 'S', 'patient_id': rng.integers(0, 20, n), 'timestamp': 0,
                       'horizon': rng.integers(1, 13, n), 'label': rng.uniform(60, 300, n)})
    for name, sd in (('a', 15), ('b', 20), ('c', 25)):
        df[name] = df['label'] + rng.normal(0, sd, n)
    df.to_parquet(tmp_path / 'combined.parquet')
    subprocess.run([sys.executable, ROOT / 'paired_bootstrap.py',
                    '--input_path', tmp_path / 'combined.parquet',
                    '--output_path', tmp_path / 'paired.csv', '--n_bootstrap', '200'], check=True)
    out = pd.read_csv(tmp_path / 'paired.csv')
    assert len(out) == 3 * 13                     # 3 pairs x (12 horizons + overall)
    assert {'rmse_p_holm', 'mard_diff', 'dts_a_diff', 'dts_cde_diff'} <= set(out.columns)
    assert (out['rmse_p_holm'] >= out['rmse_p_normal']).all()
