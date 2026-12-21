import os
import sys

# LightGBM must be imported before torch (see models/lightgbm.py). On macOS
# the two ship separate OpenMP runtimes and having both loaded segfaults torch
# inference, so there the pre-import is opt-in: set METABONET_PRELOAD_LIGHTGBM=1
# to benchmark LightGBM, in a process that runs no torch model. The import is
# optional — without lightgbm installed only the LightGBM model is unusable.
if (sys.platform != 'darwin'
        or os.environ.get('METABONET_PRELOAD_LIGHTGBM') == '1'):
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        pass

from models.gluformer import Gluformer, GluformerLocal
from models.zoh import ZeroOrderHold
from models.linear import LinearExtrapolation
from models.lstm import LSTM
from models.UniTS import UniTS
from models.gluforecast import GluForecast

# Local weights, until the retrained ones are published. METABONET_CKPT_DIR
# points the neural models at a train/train.py output folder; gluformer and
# gluformer-tiny then load <dir>/gluformer_cgm.pth and
# <dir>/gluformer_tiny/gluformer_cgm.pth instead of the Hub.
# METABONET_TABULAR_DIR points ridge-* and lightgbm-* at a
# train/train_tabular.py output folder.
ABLATION_CKPT_DIR = os.environ.get('METABONET_CKPT_DIR', 'checkpoints')
LOCAL_GLUFORMER = 'METABONET_CKPT_DIR' in os.environ
TABULAR_DIR = os.environ.get('METABONET_TABULAR_DIR')

HF_HUB_RIDGE = 'anonymous-4FAD/Ridge'
# Ridge weights are small enough to live in this repository.
RIDGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'hub',
                         'ridge')
HF_HUB_LIGHTGBM = 'anonymous-4FAD/LightGBMGlucosePrediction'

_ABLATION_MODELS = {
    'lstm-cgm':               ('lstm', 'cgm'),
    'lstm-cgm-insulin':       ('lstm', 'cgm_insulin'),
    'lstm-cgm-carbs':         ('lstm', 'cgm_carbs'),
    'lstm-cgm-insulin-carbs': ('lstm', 'cgm_insulin_carbs'),
    'units-cgm':               ('units', 'cgm'),
    'units-cgm-insulin':       ('units', 'cgm_insulin'),
    'units-cgm-carbs':         ('units', 'cgm_carbs'),
    'units-cgm-insulin-carbs': ('units', 'cgm_insulin_carbs'),
    'gluformer-cgm': ('gluformer', 'cgm'),
    'gluforecast-cgm':               ('gluforecast', 'cgm'),
    'gluforecast-cgm-insulin':       ('gluforecast', 'cgm_insulin'),
    'gluforecast-cgm-carbs':         ('gluforecast', 'cgm_carbs'),
    'gluforecast-cgm-insulin-carbs': ('gluforecast', 'cgm_insulin_carbs'),
}


def _split_ablation(name: str, prefix: str) -> str:
    """Return ``ablation`` from ``<prefix>`` or ``<prefix>-<ablation>``."""
    if name == prefix:
        return 'all'
    return name[len(prefix) + 1:]  # strip "<prefix>-"


def get_model(name, device='cpu'):
    if name in ('gluformer', 'gluformer-tiny') and LOCAL_GLUFORMER:
        sub = 'gluformer_tiny/' if name == 'gluformer-tiny' else ''
        return GluformerLocal(f'{ABLATION_CKPT_DIR}/{sub}gluformer_cgm.pth', device=device)
    if TABULAR_DIR and (name.startswith('ridge') or name.startswith('lightgbm')):
        from models.tabular_local import TabularLocal
        kind = 'ridge' if name.startswith('ridge') else 'lightgbm'
        return TabularLocal(kind, _split_ablation(name, kind), TABULAR_DIR)
    if name == 'gluformer':
        return Gluformer('anonymous-4FAD/Gluformer', device)
    elif name == 'gluformer-tiny':
        return Gluformer('anonymous-4FAD/Gluformer-tiny', device)
    elif name == 'zoh':
        return ZeroOrderHold()
    elif name == 'le':
        return LinearExtrapolation(15)
    elif name == 'ridge' or name.startswith('ridge-'):
        from models.ridge import Ridge as RidgeRunner
        return RidgeRunner(
            huggingface_model_name=RIDGE_DIR,
            ablation=_split_ablation(name, 'ridge'),
            device=device,
        )
    elif name == 'lightgbm' or name.startswith('lightgbm-'):
        from models.lightgbm import LightGBM as LightGBMRunner
        # Bare ``lightgbm`` uses the repo default ablation from config.json.
        ablation = None if name == 'lightgbm' else _split_ablation(name, 'lightgbm')
        return LightGBMRunner(
            huggingface_model_name=HF_HUB_LIGHTGBM,
            ablation=ablation,
            device=device,
        )
    elif name in {'lstm', 'units', 'gluforecast'}:
        name = f'{name}-cgm-insulin-carbs'

    if name in _ABLATION_MODELS:
        model_type, feature_set = _ABLATION_MODELS[name]
        ckpt = f'{ABLATION_CKPT_DIR}/{model_type}_{feature_set}.pth'
        if model_type == 'lstm':
            return LSTM(ckpt, feature_set=feature_set, device=device)
        elif model_type == 'units':
            return UniTS(ckpt, feature_set=feature_set, device=device)
        elif model_type == 'gluformer':
            return GluformerLocal(ckpt, device=device)
        else:
            return GluForecast(ckpt, feature_set=feature_set, device=device)
    else:
        raise ValueError(f'Model {name} not found')
