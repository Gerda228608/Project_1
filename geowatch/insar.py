"""Inference for the checkpoint 3 InSAR patch classifier."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import BinaryIO, Literal

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier


MODEL_VERSION = "insar-hgb-checkpoint3-v1"
PHASE_SCALE = 2 * np.pi / 256
PATCH_SIZE = 224


@dataclass(frozen=True)
class Prediction:
    model_version: str
    label: Literal["deformation", "noise"]
    deformation_score: float


class InvalidPatch(ValueError):
    """The input is not a supported InSAR patch."""


def wrapped_difference(phase: np.ndarray, axis: int) -> np.ndarray:
    return np.angle(np.exp(1j * np.diff(phase, axis=axis)))


def extract_features(source: Path | BinaryIO) -> np.ndarray:
    """Return one feature row in the same order as ML.ipynb."""
    try:
        with Image.open(source, formats=["TIFF"]) as image:
            if image.mode != "L" or image.size != (PATCH_SIZE, PATCH_SIZE):
                raise InvalidPatch("Expected a grayscale 8-bit TIFF patch of 224 × 224 pixels")
            if image.n_frames != 1:
                raise InvalidPatch("Expected a single-frame TIFF patch")
            pixels = np.asarray(image)
            thumbnail = image.resize((56, 56), Image.Resampling.BILINEAR)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidPatch("Could not read the TIFF patch") from error

    phase = pixels.astype(np.float32) * PHASE_SCALE
    dx, dy = wrapped_difference(phase, 1), wrapped_difference(phase, 0)
    gradient = np.hypot(dx[:-1, :], dy[:, :-1])
    complex_phase = np.exp(1j * phase)
    coherence = np.abs(complex_phase.reshape(32, 7, 32, 7).mean(axis=(1, 3)))

    thumb_phase = np.asarray(thumbnail).astype(np.float32) * PHASE_SCALE
    thumb_dx = wrapped_difference(thumb_phase, 1)
    thumb_dy = wrapped_difference(thumb_phase, 0)
    fringe_fraction = (np.hypot(thumb_dx[:-1], thumb_dy[:, :-1]) > 0.5).mean()
    statistics = np.array(
        [
            ((np.abs(dx) > np.pi / 2).mean() + (np.abs(dy) > np.pi / 2).mean()) / 2,
            gradient.mean(),
            np.percentile(gradient, 90),
            coherence.mean(),
            (coherence < 0.3).mean(),
            np.abs(complex_phase.mean()),
            (pixels == 0).mean(),
            fringe_fraction,
        ],
        dtype=np.float32,
    )
    reduced = thumbnail.resize((28, 28), Image.Resampling.BILINEAR)
    small_phase = np.asarray(reduced).astype(np.float32).ravel() * PHASE_SCALE
    return np.concatenate([np.cos(small_phase), np.sin(small_phase), statistics])


def load_model(path: Path) -> HistGradientBoostingClassifier:
    """Load a trusted model artifact created by the project."""
    return joblib.load(path)


def predict(model: HistGradientBoostingClassifier, source: Path | BinaryIO) -> Prediction:
    score = float(model.predict_proba(extract_features(source).reshape(1, -1))[0, 1])
    return Prediction(MODEL_VERSION, "deformation" if score > 0.5 else "noise", score)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/insar/hgb.joblib"))
    args = parser.parse_args()
    print(json.dumps(asdict(predict(load_model(args.model), args.patch))))


if __name__ == "__main__":
    main()
