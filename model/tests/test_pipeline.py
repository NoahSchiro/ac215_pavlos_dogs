"""Tests for the retraining pipeline: versions, cache keys, the gate,
scoring, publishing, and the three pipeline.py steps.

Uses tiny synthetic datasets and randomly initialized models, so nothing here
needs the real data or a network connection.
"""

import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import pipeline
from src.data import utils
from src.pipeline import gate, publish, scoring, versions
from src.training.export import export_onnx
from src.training.model import GazeNet


class FakeGaze(Dataset[dict[str, Any]]):
    """The keys and dtypes a real Dataset emits, with random pixels."""

    def __init__(self, subject: int = 14, count: int = 12, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.items = [
            {
                "sample_id": f"mpiifacegaze/p{subject:02d}/day01/{i:04d}",
                "face": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
                "left_eye": rng.integers(0, 255, (36, 60, 3), dtype=np.uint8),
                "right_eye": rng.integers(0, 255, (36, 60, 3), dtype=np.uint8),
                "label": rng.uniform(0, 1, 2).astype(np.float32),
            }
            for i in range(count)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def exported_model(path: Path, *, use_eyes: bool = True, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    return export_onnx(path, GazeNet(pretrained=False, use_eyes=use_eyes))


def fake_checkpoint(path: Path, **overrides: Any) -> Path:
    """Just the fields the pipeline reads from a best.pt."""
    state = {
        "output_mode": "screen_fraction",
        "pretrained": True,
        "use_eyes": True,
        "dropout": 0.1,
    }
    torch.save({**state, **overrides}, path)
    return path


# -- versions ----------------------------------------------------------------


def test_preprocessing_hash_tracks_code_changes(tmp_path: Path) -> None:
    (tmp_path / "utils.py").write_text("A = 1\n")
    first = versions.preprocessing_hash(tmp_path)
    assert versions.preprocessing_hash(tmp_path) == first
    (tmp_path / "utils.py").write_text("A = 2\n")
    assert versions.preprocessing_hash(tmp_path) != first


def test_preprocessing_hash_covers_the_real_data_code() -> None:
    assert len(versions.preprocessing_hash()) == 12


def test_preprocessing_hash_needs_code(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no preprocessing code"):
        versions.preprocessing_hash(tmp_path)


def test_resolve_version(tmp_path: Path) -> None:
    folder = tmp_path / "mpiifacegaze"
    folder.mkdir()
    for name in ("20261101.tar.gz", "20261208.tar.gz", "notes.txt"):
        (folder / name).write_bytes(b"")
    assert versions.dataset_versions(tmp_path, "mpiifacegaze") == [
        "20261101",
        "20261208",
    ]
    assert versions.resolve_version(tmp_path, "mpiifacegaze", "latest") == "20261208"
    assert versions.resolve_version(tmp_path, "mpiifacegaze", "20261101") == "20261101"
    with pytest.raises(FileNotFoundError, match="no version"):
        versions.resolve_version(tmp_path, "mpiifacegaze", "20250101")
    with pytest.raises(FileNotFoundError, match="no gazecapture versions"):
        versions.resolve_version(tmp_path, "gazecapture", "latest")


def test_cache_is_complete_only_after_marking(tmp_path: Path) -> None:
    cache = versions.cache_dir(tmp_path, "mpiifacegaze", "20261208", "abc")
    assert cache == tmp_path / "mpiifacegaze" / "20261208" / "abc"
    cache.mkdir(parents=True)
    assert not versions.is_complete(cache)
    versions.mark_complete(cache)
    assert versions.is_complete(cache)


# -- gate --------------------------------------------------------------------


def test_gate_passes_a_good_model() -> None:
    verdict = gate.decide(0.08, 0.09, max_error=0.10, max_regression=0.05)
    assert verdict.passed and verdict.reasons == []


def test_gate_passes_the_first_model_without_a_baseline() -> None:
    assert gate.decide(0.09, None, max_error=0.10, max_regression=0.05).passed


def test_gate_rejects_above_the_ceiling() -> None:
    verdict = gate.decide(0.12, 0.13, max_error=0.10, max_regression=0.05)
    assert not verdict.passed
    assert verdict.reasons == ["error 0.1200 is above the ceiling 0.1000"]


def test_gate_rejects_a_regression() -> None:
    # 0.09 > 0.08 * 1.05: under the ceiling, but more than 5% worse.
    verdict = gate.decide(0.09, 0.08, max_error=0.10, max_regression=0.05)
    assert not verdict.passed
    assert "more than 5% worse" in verdict.reasons[0]
    assert gate.decide(0.083, 0.08, max_error=0.10, max_regression=0.05).passed


def test_gate_rejects_nan_and_contract_problems() -> None:
    assert not gate.decide(
        float("nan"), 0.08, max_error=0.1, max_regression=0.05
    ).passed
    verdict = gate.decide(
        0.05, None, max_error=0.1, max_regression=0.05, contract_problems=["bad inputs"]
    )
    assert not verdict.passed and verdict.reasons == ["bad inputs"]


def test_onnx_contract_accepts_what_the_browser_expects(tmp_path: Path) -> None:
    assert gate.onnx_contract_problems(exported_model(tmp_path / "m.onnx")) == []


def test_onnx_contract_rejects_a_model_without_eye_inputs(tmp_path: Path) -> None:
    problems = gate.onnx_contract_problems(
        exported_model(tmp_path / "m.onnx", use_eyes=False)
    )
    assert problems and "inputs are ['face']" in problems[0]


def test_checkpoint_contract(tmp_path: Path) -> None:
    assert gate.checkpoint_contract_problems(fake_checkpoint(tmp_path / "ok.pt")) == []
    bad = fake_checkpoint(
        tmp_path / "bad.pt", output_mode="gaze_direction", pretrained=False
    )
    problems = gate.checkpoint_contract_problems(bad)
    assert len(problems) == 2


# -- scoring -----------------------------------------------------------------


def test_score_reports_raw_and_calibrated_error() -> None:
    rng = np.random.default_rng(0)
    target = rng.uniform(0, 1, (40, 2))
    # A constant offset is exactly what per-user calibration removes.
    predictions = scoring.Predictions(target + [0.3, 0.4], target, ["p14"] * 40)
    scores = scoring.score(predictions, ridge_lambda=0.0)
    assert scores.raw.mean == pytest.approx(0.5)
    assert scores.calibrated.mean < 0.01
    assert scores.raw.count == 40


def test_predict_onnx_runs_the_browser_preprocessing(tmp_path: Path) -> None:
    model = exported_model(tmp_path / "m.onnx")
    predictions = scoring.predict_onnx(
        model, DataLoader(FakeGaze(count=5), batch_size=2)
    )
    assert predictions.predicted.shape == (5, 2)
    assert predictions.target.shape == (5, 2)
    assert predictions.subjects == ["p14"] * 5
    with pytest.raises(ValueError, match="no batches"):
        scoring.predict_onnx(model, DataLoader(FakeGaze(count=0), batch_size=2))


# -- publish -----------------------------------------------------------------


def test_publish_writes_an_immutable_version_and_moves_latest(tmp_path: Path) -> None:
    models = tmp_path / "models"
    onnx_file = tmp_path / "best.onnx"
    onnx_file.write_bytes(b"model")
    metrics = tmp_path / "best_metrics.json"
    metrics.write_text("{}")
    latest = publish.publish(
        models_root=models,
        version="run1",
        onnx_path=onnx_file,
        metrics_path=metrics,
        validation={"run_id": "run1", "candidate_error": 0.08},
        public_base_url="https://example.com/models/",
    )
    assert (models / "run1" / "gazenet.onnx").read_bytes() == b"model"
    assert (models / "run1" / "metrics.json").is_file()
    assert (
        json.loads((models / "run1" / "validation.json").read_text())["run_id"]
        == "run1"
    )
    assert latest["model_url"] == "https://example.com/models/run1/gazenet.onnx"
    assert publish.read_pointer(models, "latest.json") == latest
    with pytest.raises(FileExistsError, match="immutable"):
        publish.publish(
            models_root=models,
            version="run1",
            onnx_path=onnx_file,
            metrics_path=None,
            validation={},
            public_base_url="https://example.com/models",
        )


def test_production_model(tmp_path: Path) -> None:
    assert publish.production_model(tmp_path) is None
    (tmp_path / "production.json").write_text(
        json.dumps({"version": "v1", "run_id": "r1"})
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        publish.production_model(tmp_path)
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1" / "gazenet.onnx").write_bytes(b"")
    production = publish.production_model(tmp_path)
    assert production is not None
    assert (production.version, production.run_id) == ("v1", "r1")


# -- pipeline.py steps -------------------------------------------------------


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    names = ("datasets", "cache", "results", "models", "work")
    paths = {name: tmp_path / name for name in names}
    for path in paths.values():
        path.mkdir()
    return paths


def root_args(roots: dict[str, Path]) -> list[str]:
    return [
        "--datasets-root", str(roots["datasets"]),
        "--cache-root", str(roots["cache"]),
        "--results-root", str(roots["results"]),
        "--models-root", str(roots["models"]),
        "--work-dir", str(roots["work"]),
    ]  # fmt: skip


def add_dataset_version(roots: dict[str, Path], version: str = "20261208") -> None:
    source = roots["work"] / "src" / "MPIIFaceGaze" / "p00"
    source.mkdir(parents=True)
    (source / "frame.txt").write_text("raw")
    folder = roots["datasets"] / "mpiifacegaze"
    folder.mkdir(exist_ok=True)
    with tarfile.open(folder / f"{version}.tar.gz", "w:gz") as tar:
        tar.add(source.parent, arcname="MPIIFaceGaze")


def fake_spec(built: list[Path]) -> pipeline.DatasetSpec:
    def build(root: Path) -> None:
        assert (root / "p00" / "frame.txt").read_text() == "raw"
        built.append(root)
        (root / "MPIIFaceGaze_wd").mkdir()
        (root / "MPIIFaceGaze_wd" / "shard-0.tar").write_text("shard")

    return pipeline.DatasetSpec(
        archive_dir="MPIIFaceGaze",
        cache_name="MPIIFaceGaze_wd",
        build=build,
        test_split=lambda root, participant: FakeGaze(subject=participant),
    )


def test_preprocess_builds_the_cache_once(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Path] = []
    monkeypatch.setitem(pipeline.DATASETS, "mpiifacegaze", fake_spec(built))
    add_dataset_version(roots)

    pipeline.main([*root_args(roots), "preprocess"])
    cache = versions.cache_dir(
        roots["cache"], "mpiifacegaze", "20261208", versions.preprocessing_hash()
    )
    assert versions.is_complete(cache)
    assert (cache / "MPIIFaceGaze_wd" / "shard-0.tar").read_text() == "shard"

    pipeline.main([*root_args(roots), "preprocess"])
    assert len(built) == 1  # the second run found the cache and skipped


def prepared_cache(roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(pipeline.DATASETS, "mpiifacegaze", fake_spec([]))
    add_dataset_version(roots)
    pipeline.main([*root_args(roots), "preprocess"])


def test_train_saves_the_run_and_warm_starts_from_production(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared_cache(roots, monkeypatch)
    # Production was trained by run "prod-run", whose checkpoint is in results.
    (roots["models"] / "v0").mkdir()
    (roots["models"] / "v0" / "gazenet.onnx").write_bytes(b"")
    (roots["models"] / "production.json").write_text(
        json.dumps({"version": "v0", "run_id": "prod-run"})
    )
    (roots["results"] / "runs" / "prod-run").mkdir(parents=True)
    production_pt = fake_checkpoint(roots["results"] / "runs" / "prod-run" / "best.pt")

    commands: list[list[str]] = []

    def fake_train(command: list[str], check: bool, cwd: Path) -> None:
        commands.append(command)
        data_root = Path(command[command.index("--data-root") + 1])
        assert (data_root / "MPIIFaceGaze_wd" / "shard-0.tar").is_file()
        run = Path(command[command.index("--checkpoint-dir") + 1]) / "20261208-000000"
        run.mkdir(parents=True)
        (run / "best.onnx").write_bytes(b"onnx")
        (run / "best.pt").write_bytes(b"pt")

    monkeypatch.setattr(pipeline.subprocess, "run", fake_train)
    monkeypatch.setenv("GIT_SHA", "abc1234")
    pipeline.main(
        [*root_args(roots), "train", "--run-id", "new-run", "--mode", "smoke"]
    )

    command = commands[0]
    assert command[command.index("--epochs") + 1] == "1"
    assert "--max-train-samples" in command
    assert command[command.index("--weights") + 1] == str(production_pt)
    assert command[command.index("--output-mode") + 1] == "screen_fraction"
    run = roots["results"] / "runs" / "new-run"
    assert (run / "best.onnx").read_bytes() == b"onnx"
    info = json.loads((run / "run_info.json").read_text())
    assert info["data_version"] == "20261208"
    assert info["git_sha"] == "abc1234"

    with pytest.raises(SystemExit, match="already exists"):
        pipeline.main([*root_args(roots), "train", "--run-id", "new-run"])


def test_train_needs_a_cache(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(pipeline.DATASETS, "mpiifacegaze", fake_spec([]))
    add_dataset_version(roots)
    with pytest.raises(SystemExit, match="run the preprocess step first"):
        pipeline.main([*root_args(roots), "train", "--run-id", "r"])


def test_checkpoint_flags_match_the_architecture(tmp_path: Path) -> None:
    flags = pipeline.checkpoint_flags(
        fake_checkpoint(
            tmp_path / "b.pt", use_eyes=False, pretrained=False, dropout=0.0
        )
    )
    assert flags == ["--output-mode", "screen_fraction", "--no-eyes", "--no-pretrained",
                     "--dropout", "0.0"]  # fmt: skip


def trained_run(roots: dict[str, Path], run_id: str, **checkpoint: Any) -> Path:
    cache_hash = versions.preprocessing_hash()
    run = roots["results"] / "runs" / run_id
    run.mkdir(parents=True)
    exported_model(run / "best.onnx", seed=1)
    fake_checkpoint(run / "best.pt", **checkpoint)
    (run / "best_metrics.json").write_text("{}")
    (run / "run_info.json").write_text(
        json.dumps(
            {
                "dataset": "mpiifacegaze",
                "data_version": "20261208",
                "preprocessing_hash": cache_hash,
            }
        )
    )
    return run


def test_publish_step_ships_a_model_that_passes(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared_cache(roots, monkeypatch)
    exported_model(roots["models"] / "v0" / "gazenet.onnx", seed=2)
    (roots["models"] / "production.json").write_text(json.dumps({"version": "v0"}))
    run = trained_run(roots, "new-run")

    pipeline.main(
        [
            *root_args(roots), "publish", "--run-id", "new-run",
            "--max-error", "10", "--max-regression", "10",
            "--public-base-url", "https://example.com/models",
        ]
    )  # fmt: skip

    validation = json.loads((run / "validation.json").read_text())
    assert validation["status"] == "published"
    assert validation["production_version"] == "v0"
    assert validation["candidate"]["calibrated"]["count"] == 12
    assert validation["production"]["calibrated"]["count"] == 12
    assert (roots["models"] / "new-run" / "gazenet.onnx").is_file()
    latest = publish.read_pointer(roots["models"], "latest.json")
    assert latest is not None and latest["version"] == "new-run"
    # Promotion is a separate, deliberate step.
    assert (
        json.loads((roots["models"] / "production.json").read_text())["version"] == "v0"
    )


def test_publish_step_rejects_and_records_why(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared_cache(roots, monkeypatch)
    run = trained_run(roots, "bad-run", pretrained=False)

    pipeline.main([*root_args(roots), "publish", "--run-id", "bad-run", "--limit", "5"])

    validation = json.loads((run / "validation.json").read_text())
    assert validation["status"] == "rejected"
    assert "ImageNet normalization" in validation["reasons"][0]
    assert validation["candidate"] is None
    assert not (roots["models"] / "bad-run").exists()
    assert not (roots["models"] / "latest.json").exists()


# -- the cache can move ------------------------------------------------------


def write_shard(folder: Path, name: str, keys: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / name, "w") as tar:
        for key in keys:
            member = folder / "member.json"
            member.write_text("{}")
            tar.add(member, arcname=f"{key}.json")
            member.unlink()


def test_shard_lookup_survives_copying_the_cache(tmp_path: Path) -> None:
    """The pipeline copies the cache to local disk; copy2 keeps mtimes, so the
    saved index is reused and must not point back at the original folder."""
    original = tmp_path / "bucket" / "MPIIFaceGaze_wd"
    write_shard(original, "shard-000000.tar", ["mpiifacegaze/p14/day01/0001"])
    assert utils.shard_lookup(original) == {
        "mpiifacegaze/p14/day01/0001": str(original / "shard-000000.tar")
    }

    copied = tmp_path / "local" / "MPIIFaceGaze_wd"
    shutil.copytree(original, copied)
    assert utils.shard_lookup(copied) == {
        "mpiifacegaze/p14/day01/0001": str(copied / "shard-000000.tar")
    }


def test_shard_lookup_reads_indexes_with_absolute_paths(tmp_path: Path) -> None:
    cache = tmp_path / "MPIIFaceGaze_wd"
    write_shard(cache, "shard-000000.tar", ["mpiifacegaze/p00/day01/0001"])
    utils.shard_lookup(cache)
    index = json.loads((cache / "index.json").read_text())
    # What caches built before this change stored.
    index["lookup"] = {
        "mpiifacegaze/p00/day01/0001": "/data/MPIIFaceGaze/MPIIFaceGaze_wd/shard-000000.tar"
    }
    (cache / "index.json").write_text(json.dumps(index))
    assert utils.shard_lookup(cache) == {
        "mpiifacegaze/p00/day01/0001": str(cache / "shard-000000.tar")
    }
