"""Score an exported ONNX model the way `train.py` scores a checkpoint.

Scoring the ONNX rather than the PyTorch weights tests the exact file the
browser will download. Both the candidate and the production model go
through this, on the same loader, so their numbers are comparable even when
the dataset version changed since production was trained.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import torch
from torch.utils.data import DataLoader

from src.data.utils import prepare_images
from src.training.calibration import apply_user_calibration, fit_user_calibration
from src.training.metrics import ErrorStats, screen_fraction_error, summarize


@dataclass(frozen=True)
class Predictions:
    predicted: np.ndarray
    """(N, 2) screen fractions."""
    target: np.ndarray
    """(N, 2) screen fractions."""
    subjects: list[str]


@dataclass(frozen=True)
class Scores:
    raw: ErrorStats
    calibrated: ErrorStats


def predict_onnx(model_path: Path, loader: DataLoader[Any]) -> Predictions:
    """Run the ONNX file over `loader` with the browser's preprocessing."""
    session = onnxruntime.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    names = [value.name for value in session.get_inputs()]
    cpu = torch.device("cpu")
    predicted: list[np.ndarray] = []
    target: list[np.ndarray] = []
    subjects: list[str] = []
    for batch in loader:
        feeds = {
            name: prepare_images(batch[name], cpu, imagenet=True).numpy()
            for name in names
        }
        output = session.run(None, feeds)[0]
        predicted.append(np.asarray(output, dtype=np.float64))
        target.append(batch["label"].numpy().astype(np.float64))
        # sample_id looks like "<dataset>/<subject>/..."
        subjects.extend(sample_id.split("/")[1] for sample_id in batch["sample_id"])
    if not predicted:
        raise ValueError("the evaluation loader produced no batches")
    return Predictions(np.concatenate(predicted), np.concatenate(target), subjects)


def score(predictions: Predictions, ridge_lambda: float = 0.1) -> Scores:
    """Raw and per-user-calibrated error, as in train.py's test pass."""
    fits = fit_user_calibration(
        predictions.predicted,
        predictions.target,
        predictions.subjects,
        selection_labels=predictions.target,
        lamb=ridge_lambda,
    )
    calibrated = apply_user_calibration(
        predictions.predicted, predictions.subjects, fits
    )
    target = torch.as_tensor(predictions.target)
    return Scores(
        raw=summarize(
            screen_fraction_error(torch.as_tensor(predictions.predicted), target),
            predictions.subjects,
        ),
        calibrated=summarize(
            screen_fraction_error(torch.as_tensor(calibrated), target),
            predictions.subjects,
        ),
    )
