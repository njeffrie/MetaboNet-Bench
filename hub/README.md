# Hub staging area

Each subdirectory here is a self-contained Hugging Face Hub repository,
ready to push with `huggingface-cli`. Both repos use `trust_remote_code=True`
and expose all 4 feature ablations behind a single `ablation=` parameter at
load time, mirroring the [Gluformer Hub layout](https://huggingface.co/anonymous-4FAD/Gluformer).

| Directory       | Target repo                            | Weight format                                                |
|-----------------|----------------------------------------|--------------------------------------------------------------|
| `hub/ridge/`    | `anonymous-4FAD/Ridge`                 | `model_<ablation>.safetensors` (one per ablation)            |
| `hub/lightgbm/` | `anonymous-4FAD/LightGBMGlucosePrediction`              | `boosters/<ablation>/horizon_<NN>.txt` (12 boosters/ablation)|

LightGBM boosters can't be expressed as tensors, so they are stored as the
text dumps produced by `Booster.save_model()`. Ridge weights, scaler stats,
and intercept fit cleanly into safetensors.

## Build

Run from the repo root after [train/train_tabular.py](../train/train_tabular.py)
(see [train/README.md](../train/README.md)) has produced
`other_models/results/models/ridge_*.pkl` and the booster text files under
`other_models/results/weights/{lightgbm_cgm,lightgbm_insulin,lgbm_carbs,lgbm_all}/`:

```bash
python scripts/build_other_models_hub.py
```

This writes (or refreshes):

- `hub/ridge/config.json` and `hub/ridge/model_<ablation>.safetensors`.
- `hub/lightgbm/config.json` and `hub/lightgbm/boosters/<ablation>/horizon_<NN>.txt`.

If a LightGBM ablation is missing some horizon files, the build script skips
that ablation by default and records the available ones in `config.json`. Use
`--strict` to fail instead.

The hand-authored files (`model.py`, `README.md`, `push.sh`) are tracked in
git alongside the generated artifacts.

## Push

```bash
huggingface-cli login                         # only once per machine
bash hub/ridge/push.sh                        # -> anonymous-4FAD/Ridge
bash hub/lightgbm/push.sh                     # -> anonymous-4FAD/LightGBMGlucosePrediction
```

Each `push.sh` is a thin wrapper around `huggingface-cli upload`.

## Use

```python
from transformers import AutoConfig, AutoModel

cfg = AutoConfig.from_pretrained(
    "anonymous-4FAD/Ridge", trust_remote_code=True, ablation="cgm"
)
model = AutoModel.from_pretrained(
    "anonymous-4FAD/Ridge", trust_remote_code=True, config=cfg
)
preds = model.predict(timestamps, cgm, insulin, carbs)  # (B, 12)
```

The MetaboNet benchmark wires these in as `--model ridge[/-{cgm,insulin,carbs,all}]`
and `--model lightgbm[/-{cgm,insulin,carbs,all}]` via [models/models.py](../models/models.py).
Ridge is loaded from `hub/ridge` in this repository; LightGBM is loaded from the Hub.
