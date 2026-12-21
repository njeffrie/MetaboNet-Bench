"""Ridge and LightGBM retrained by train/train_tabular.py, loaded from its output folder.

The folder holds models/ridge_<variant>.pkl and weights/<lgb dir>/horizon_XX.txt.
Features match train_tabular.windows(): the last 24 input steps of each channel
of the variant, then sin/cos of the hour of the last input step.
"""
import pickle
from pathlib import Path

import numpy as np

HISTORY = 24
PRED_LEN = 12
LGB_DIRS = {'cgm': 'lightgbm_cgm', 'insulin': 'lightgbm_insulin',
            'carbs': 'lgbm_carbs', 'all': 'lgbm_all'}
VARIANTS = {'cgm': 'cgm', 'insulin': 'insulin', 'carbs': 'carbs',
            'insulin-carbs': 'all', 'all': 'all'}


class TabularLocal:

    def __init__(self, kind: str, variant: str, folder: str):
        if variant not in VARIANTS:
            raise ValueError(f'unknown {kind} variant {variant!r}')
        self.variant = VARIANTS[variant]
        folder = Path(folder)
        if kind == 'ridge':
            with open(folder / 'models' / f'ridge_{self.variant}.pkl', 'rb') as f:
                self.model = pickle.load(f)['model']
            self.boosters = None
        else:
            import lightgbm as lgb
            d = folder / 'weights' / LGB_DIRS[self.variant]
            self.boosters = [lgb.Booster(model_file=str(d / f'horizon_{h:02d}.txt'))
                             for h in range(PRED_LEN)]

    def predict(self, timestamps, cgm, insulin, carbs):
        channels = {'cgm': [cgm], 'insulin': [cgm, insulin],
                    'carbs': [cgm, carbs], 'all': [cgm, insulin, carbs]}[self.variant]
        last = np.asarray(timestamps)[:, -1].astype(np.int64)
        hour = 2 * np.pi * ((last // 3_600_000_000_000) % 24) / 24
        x = np.column_stack([c[:, -HISTORY:] for c in channels]
                            + [np.sin(hour), np.cos(hour)]).astype(np.float32)
        if self.boosters is None:
            return self.model.predict(x)
        return np.column_stack([b.predict(x) for b in self.boosters])
