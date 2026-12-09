"""Stage HF Hub repos for the Ridge and LightGBM tabular baselines.

Reads training artifacts produced by train/train_tabular.py under
other_models/results and writes self-contained Hub
directories under ``hub/ridge`` and ``hub/lightgbm``:

  hub/ridge/
    config.json                  # auto_map -> model.RidgeMultiHorizonConfig/Model
    model.py                     # remote-code, hand-authored
    model_<ablation>.safetensors # one per ablation (cgm/insulin/carbs/all)
    README.md                    # model card (hand-authored)
    push.sh                      # huggingface-cli upload helper

  hub/lightgbm/
    config.json
    model.py
    boosters/<ablation>/horizon_<NN>.txt   # 4 ablations x 12 horizons
    README.md
    push.sh

Run from the repo root::

    python scripts/build_other_models_hub.py
"""

from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[1]
OTHER = ROOT / "other_models" / "results"
HUB_RIDGE = ROOT / "hub" / "ridge"
HUB_LGB = ROOT / "hub" / "lightgbm"

ABLATIONS = ["cgm", "insulin", "carbs", "all"]

# LightGBM weight folders use inconsistent prefixes (lgbm_* vs lightgbm_*).
LGB_WEIGHT_DIRS = {
    "cgm": "lightgbm_cgm",
    "insulin": "lightgbm_insulin",
    "carbs": "lgbm_carbs",
    "all": "lgbm_all",
}

HORIZON_LEN = 12


def _load_ridge_pkl(ablation: str) -> dict:
    path = OTHER / "models" / f"ridge_{ablation}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def build_ridge() -> None:
    HUB_RIDGE.mkdir(parents=True, exist_ok=True)

    feature_names_by_ablation: dict[str, list[str]] = {}
    n_features_by_ablation: dict[str, int] = {}
    target_names_ref: list[str] | None = None
    history_length_ref: int | None = None
    horizon_length_ref: int | None = None

    for ablation in ABLATIONS:
        bundle = _load_ridge_pkl(ablation)
        pipe = bundle["model"]
        cfg = bundle["config"]

        scaler = pipe.named_steps["scaler"]
        regressor = pipe.named_steps["regressor"]

        coef = np.stack(
            [est.coef_.astype(np.float32) for est in regressor.estimators_], axis=0
        )
        intercept = np.array(
            [float(est.intercept_) for est in regressor.estimators_],
            dtype=np.float32,
        )

        tensors = {
            "scaler_mean": torch.from_numpy(scaler.mean_.astype(np.float32)),
            "scaler_scale": torch.from_numpy(scaler.scale_.astype(np.float32)),
            "coef": torch.from_numpy(coef),
            "intercept": torch.from_numpy(intercept),
        }
        out_path = HUB_RIDGE / f"model_{ablation}.safetensors"
        save_file(tensors, str(out_path))

        feature_names_by_ablation[ablation] = list(cfg["feature_names"])
        n_features_by_ablation[ablation] = int(cfg["n_features"])
        if target_names_ref is None:
            target_names_ref = list(cfg["target_names"])
            history_length_ref = int(cfg["history_length"])
            horizon_length_ref = int(cfg["horizon_length"])
        else:
            assert list(cfg["target_names"]) == target_names_ref, (
                f"target_names mismatch for ridge_{ablation}"
            )
            assert int(cfg["history_length"]) == history_length_ref
            assert int(cfg["horizon_length"]) == horizon_length_ref

        print(
            f"  ridge_{ablation}: F={n_features_by_ablation[ablation]} "
            f"H={horizon_length_ref}  -> {out_path.relative_to(ROOT)}"
        )

    config = {
        "model_type": "ridge_multihorizon",
        "auto_map": {
            "AutoConfig": "model.RidgeMultiHorizonConfig",
            "AutoModel": "model.RidgeMultiHorizonModel",
        },
        "architectures": ["RidgeMultiHorizonModel"],
        "ablation": "all",
        "ablations": ABLATIONS,
        "history_length": history_length_ref,
        "horizon_length": horizon_length_ref,
        "feature_names_by_ablation": feature_names_by_ablation,
        "n_features_by_ablation": n_features_by_ablation,
        "target_names": target_names_ref,
        "transformers_version": "4.54.0",
    }
    (HUB_RIDGE / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"  wrote {HUB_RIDGE / 'config.json'}")


def build_lightgbm(strict: bool = False) -> None:
    HUB_LGB.mkdir(parents=True, exist_ok=True)
    boosters_root = HUB_LGB / "boosters"

    feature_names_by_ablation: dict[str, list[str]] = {}
    n_features_by_ablation: dict[str, int] = {}
    target_names_ref: list[str] | None = None
    history_length_ref: int | None = None
    completed_ablations: list[str] = []

    for ablation in ABLATIONS:
        src_dir = OTHER / "weights" / LGB_WEIGHT_DIRS[ablation]
        missing = [
            h for h in range(HORIZON_LEN)
            if not (src_dir / f"horizon_{h:02d}.txt").is_file()
        ]
        if missing:
            msg = (
                f"  lightgbm_{ablation}: skipping (missing horizon files "
                f"{missing} under {src_dir.relative_to(ROOT)})"
            )
            if strict:
                raise FileNotFoundError(msg.lstrip())
            print(msg)
            continue

        dst_dir = boosters_root / ablation
        dst_dir.mkdir(parents=True, exist_ok=True)
        for h in range(HORIZON_LEN):
            shutil.copyfile(
                src_dir / f"horizon_{h:02d}.txt",
                dst_dir / f"horizon_{h:02d}.txt",
            )

        # LightGBM trained on the same preprocessed parquet as Ridge (X = df[feature_cols].values),
        # so we mirror the Ridge feature_names lists. The boosters themselves do not embed
        # human-readable feature names because training passed numpy arrays, not DataFrames.
        bundle = _load_ridge_pkl(ablation)
        cfg = bundle["config"]
        feature_names_by_ablation[ablation] = list(cfg["feature_names"])
        n_features_by_ablation[ablation] = int(cfg["n_features"])
        if target_names_ref is None:
            target_names_ref = list(cfg["target_names"])
            history_length_ref = int(cfg["history_length"])

        completed_ablations.append(ablation)
        print(
            f"  lightgbm_{ablation}: F={n_features_by_ablation[ablation]} "
            f"H={HORIZON_LEN}  -> {dst_dir.relative_to(ROOT)}"
        )

    if not completed_ablations:
        raise RuntimeError(
            "No LightGBM ablations had a complete set of 12 horizon boosters; "
            "nothing to stage."
        )

    default_ablation = "all" if "all" in completed_ablations else completed_ablations[0]
    config = {
        "model_type": "lightgbm_multihorizon",
        "auto_map": {
            "AutoConfig": "model.LightGBMMultiHorizonConfig",
            "AutoModel": "model.LightGBMMultiHorizonModel",
        },
        "architectures": ["LightGBMMultiHorizonModel"],
        "ablation": default_ablation,
        "ablations": completed_ablations,
        "history_length": history_length_ref,
        "horizon_length": HORIZON_LEN,
        "feature_names_by_ablation": feature_names_by_ablation,
        "n_features_by_ablation": n_features_by_ablation,
        "target_names": target_names_ref,
        "transformers_version": "4.54.0",
    }
    (HUB_LGB / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"  wrote {HUB_LGB / 'config.json'}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any LightGBM ablation is missing booster files (default: skip).",
    )
    args = parser.parse_args()

    print("Building hub/ridge ...")
    build_ridge()
    print("\nBuilding hub/lightgbm ...")
    build_lightgbm(strict=args.strict)
    print("\nDone. Hand-authored files (model.py, README.md, push.sh) are tracked alongside.")


if __name__ == "__main__":
    main()
