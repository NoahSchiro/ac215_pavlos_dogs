"""The published-model layout in the models bucket.

    <models_root>/<version>/gazenet.onnx       what the browser downloads
    <models_root>/<version>/metrics.json       validation stats from training
    <models_root>/<version>/validation.json    the gate's numbers and verdict
    <models_root>/latest.json                  newest model that passed the gate
    <models_root>/production.json              the model the app should serve

A version is never overwritten, so a URL always means the same bytes (safe
to cache forever, safe to roll back to). Publishing only moves latest.json;
production.json changes only when someone promotes a version
(deploy/promote-model.sh), because a model that passed the gate still
deserves a look before users get it.
"""

import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODEL_FILE = "gazenet.onnx"
LATEST = "latest.json"
PRODUCTION = "production.json"


@dataclass(frozen=True)
class ProductionModel:
    version: str
    model_path: Path
    run_id: str | None
    """Training run in the results bucket, for warm starts; None if unknown."""


def read_pointer(models_root: Path, name: str) -> dict[str, Any] | None:
    path = models_root / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def production_model(models_root: Path) -> ProductionModel | None:
    """The model production.json points at, or None before the first promotion."""
    pointer = read_pointer(models_root, PRODUCTION)
    if pointer is None:
        return None
    version = pointer["version"]
    model_path = models_root / version / MODEL_FILE
    if not model_path.is_file():
        raise FileNotFoundError(
            f"production.json points at {version}, but {model_path} is missing"
        )
    return ProductionModel(
        version=version, model_path=model_path, run_id=pointer.get("run_id")
    )


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def publish(
    *,
    models_root: Path,
    version: str,
    onnx_path: Path,
    metrics_path: Path | None,
    validation: dict[str, Any],
    public_base_url: str,
) -> dict[str, Any]:
    """Write a new immutable version and point latest.json at it."""
    destination = models_root / version
    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists; published versions are immutable"
        )
    destination.mkdir(parents=True)
    shutil.copyfile(onnx_path, destination / MODEL_FILE)
    if metrics_path is not None and metrics_path.is_file():
        shutil.copyfile(metrics_path, destination / "metrics.json")
    _write_json(destination / "validation.json", validation)

    latest = {
        "version": version,
        "model_url": f"{public_base_url.rstrip('/')}/{version}/{MODEL_FILE}",
        "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_id": validation.get("run_id"),
        "test_mean_calibrated": validation.get("candidate_error"),
    }
    # Last, so latest.json never points at a version that is not all there.
    _write_json(models_root / LATEST, latest)
    return latest
