"""Retraining pipeline steps, one subcommand per Cloud Run Job.

    uv run pipeline.py preprocess --data-version latest
    uv run pipeline.py train --run-id 20261208-1530-abc1234 --mode smoke
    uv run pipeline.py publish --run-id 20261208-1530-abc1234

The cloud workflow (infra/workflows/retrain.yaml) runs them in that order.
Every location is a local path: in the cloud, each bucket is mounted into the
job's container (defaults below), so the steps run the same way on a laptop
against local folders.

  preprocess  build the cached, preprocessed dataset for a data version and
              the current preprocessing code (skipped if it already exists)
  train       copy that cache to local disk, train (warm-started from the
              production model when possible), save the run to results
  publish     score the new model and production on the same test set, apply
              the gate, write validation.json, and publish if it passed
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from src.data.mpiifacegaze import MPII
from src.pipeline import gate, publish, scoring, versions

MODEL_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetSpec:
    archive_dir: str
    """Top-level folder inside the archive; train.py's --data-root."""
    cache_name: str
    """Folder the Dataset class builds its preprocessed cache into."""
    build: Callable[[Path], object]
    """Builds the cache under the given data root."""
    test_split: Callable[[Path, int], Any]
    """Returns the test split as a sized Dataset."""


DATASETS = {
    "mpiifacegaze": DatasetSpec(
        archive_dir="MPIIFaceGaze",
        cache_name="MPIIFaceGaze_wd",
        build=lambda root: MPII(list(range(15)), root),
        test_split=lambda root, participant: MPII(participant, root),
    ),
}

# Smoke runs prove the pipeline end to end in minutes on a CPU.
SMOKE_TRAIN_SAMPLES = 2000


def log(message: str) -> None:
    print(f"[pipeline] {message}", flush=True)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def local_copy_of_cache(cache: Path, spec: DatasetSpec, work: Path) -> Path:
    """Copy the cache to local disk and return the data root to train from.

    Training reads samples at random; doing that over a bucket mount would be
    far slower than one sequential copy.
    """
    root = work / spec.archive_dir
    started = time.monotonic()
    shutil.copytree(cache / spec.cache_name, root / spec.cache_name)
    log(f"copied the cache to {root} in {time.monotonic() - started:.0f}s")
    return root


def resolve_cache(args: argparse.Namespace) -> tuple[str, str, Path]:
    version = versions.resolve_version(
        args.datasets_root, args.dataset, args.data_version
    )
    code_hash = versions.preprocessing_hash()
    return (
        version,
        code_hash,
        versions.cache_dir(args.cache_root, args.dataset, version, code_hash),
    )


def cmd_preprocess(args: argparse.Namespace) -> None:
    spec = DATASETS[args.dataset]
    version, code_hash, cache = resolve_cache(args)
    if versions.is_complete(cache):
        log(
            f"cache for {args.dataset} {version} (code {code_hash}) exists; nothing to do"
        )
        return

    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        work = Path(tmp)
        archive = versions.archive_path(args.datasets_root, args.dataset, version)
        log(f"unpacking {archive}")
        with tarfile.open(archive) as tar:
            tar.extractall(work, filter="data")
        root = work / spec.archive_dir
        if not root.is_dir():
            raise SystemExit(f"{archive} has no top-level {spec.archive_dir}/ folder")

        log(f"preprocessing {args.dataset} {version} with code {code_hash}")
        started = time.monotonic()
        spec.build(root)
        log(f"preprocessed in {time.monotonic() - started:.0f}s")

        if cache.exists():
            shutil.rmtree(cache)  # a copy that was interrupted earlier
        shutil.copytree(root / spec.cache_name, cache / spec.cache_name)
        versions.mark_complete(cache)
    log(f"cache ready at {cache}")


def checkpoint_flags(path: Path) -> list[str]:
    """train.py flags that match a checkpoint's architecture, for --weights."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    flags = ["--output-mode", str(state["output_mode"])]
    if state.get("use_eyes") is False:
        flags.append("--no-eyes")
    if state.get("pretrained") is False:
        flags.append("--no-pretrained")
    if "dropout" in state:
        flags += ["--dropout", str(state["dropout"])]
    return flags


def warm_start(args: argparse.Namespace) -> Path | None:
    """The production model's checkpoint, if we have it."""
    if not args.warm_start:
        return None
    production = publish.production_model(args.models_root)
    if production is None or production.run_id is None:
        log("no production run to warm-start from; training from ImageNet weights")
        return None
    checkpoint = args.results_root / "runs" / production.run_id / "best.pt"
    if not checkpoint.is_file():
        log(f"{checkpoint} not found; training from ImageNet weights")
        return None
    return checkpoint


def cmd_train(args: argparse.Namespace) -> None:
    spec = DATASETS[args.dataset]
    version, code_hash, cache = resolve_cache(args)
    if not versions.is_complete(cache):
        raise SystemExit(f"no complete cache at {cache}; run the preprocess step first")
    destination = args.results_root / "runs" / args.run_id
    if destination.exists():
        raise SystemExit(f"{destination} already exists; pick a new --run-id")

    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        work = Path(tmp)
        root = local_copy_of_cache(cache, spec, work)
        command = [
            sys.executable, "train.py",
            "--dataset", args.dataset,
            "--data-root", str(root),
            "--checkpoint-dir", str(work / "checkpoints"),
            "--device", args.device,
            "--workers", str(args.workers),
        ]  # fmt: skip
        if args.mode == "smoke":
            command += [
                "--epochs",
                "1",
                "--max-train-samples",
                str(SMOKE_TRAIN_SAMPLES),
            ]
        else:
            command += ["--epochs", str(args.epochs)]
        weights = warm_start(args)
        if weights is not None:
            command += ["--weights", str(weights), *checkpoint_flags(weights)]

        log("running " + " ".join(command))
        subprocess.run(command, check=True, cwd=MODEL_DIR)

        runs = [path for path in (work / "checkpoints").iterdir() if path.is_dir()]
        if len(runs) != 1 or not (runs[0] / "best.onnx").is_file():
            raise SystemExit(f"expected one finished run with best.onnx, found {runs}")
        shutil.copytree(runs[0], destination)

    write_json(
        destination / "run_info.json",
        {
            "run_id": args.run_id,
            "dataset": args.dataset,
            "data_version": version,
            "preprocessing_hash": code_hash,
            "mode": args.mode,
            "warm_start": str(weights) if weights else None,
            "git_sha": os.environ.get("GIT_SHA"),
        },
    )
    log(f"run saved to {destination}")


def test_loader(args: argparse.Namespace, root: Path) -> DataLoader[Any]:
    dataset: Any = DATASETS[args.dataset].test_split(root, args.test)
    if args.limit is not None and args.limit < len(dataset):
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(len(dataset), generator=generator)[
            : args.limit
        ].tolist()
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)


def stats_summary(scores: scoring.Scores) -> dict[str, Any]:
    return {
        "raw": {k: v for k, v in asdict(scores.raw).items() if k != "per_participant"},
        "calibrated": {
            k: v for k, v in asdict(scores.calibrated).items() if k != "per_participant"
        },
    }


def cmd_publish(args: argparse.Namespace) -> None:
    spec = DATASETS[args.dataset]
    run_dir = args.results_root / "runs" / args.run_id
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    candidate_onnx, candidate_pt = run_dir / "best.onnx", run_dir / "best.pt"

    problems = gate.onnx_contract_problems(candidate_onnx)
    problems += gate.checkpoint_contract_problems(candidate_pt)
    cache = versions.cache_dir(
        args.cache_root,
        info["dataset"],
        info["data_version"],
        info["preprocessing_hash"],
    )
    production = publish.production_model(args.models_root)

    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        loader = test_loader(args, local_copy_of_cache(cache, spec, Path(tmp)))
        candidate = None
        if not problems:
            candidate = scoring.score(scoring.predict_onnx(candidate_onnx, loader))
        baseline = None
        if production is not None:
            baseline = scoring.score(
                scoring.predict_onnx(production.model_path, loader)
            )

    verdict = gate.decide(
        candidate.calibrated.mean if candidate else float("nan"),
        baseline.calibrated.mean if baseline else None,
        max_error=args.max_error,
        max_regression=args.max_regression,
        contract_problems=problems,
    )
    validation: dict[str, Any] = {
        **asdict(verdict),
        "status": "published" if verdict.passed else "rejected",
        "run_id": args.run_id,
        "dataset": info["dataset"],
        "data_version": info["data_version"],
        "preprocessing_hash": info["preprocessing_hash"],
        "git_sha": info.get("git_sha"),
        "test_participant": args.test,
        "test_samples": len(loader.dataset),  # ty: ignore[invalid-argument-type]
        "metric": "mean screen-fraction error after per-user calibration",
        "candidate": stats_summary(candidate) if candidate else None,
        "production_version": production.version if production else None,
        "production": stats_summary(baseline) if baseline else None,
        "decided_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if verdict.passed:
        validation["latest"] = publish.publish(
            models_root=args.models_root,
            version=args.run_id,
            onnx_path=candidate_onnx,
            metrics_path=run_dir / "best_metrics.json",
            validation=validation,
            public_base_url=args.public_base_url,
        )
    # Written for rejected runs too, so every run says why it did or did not ship.
    write_json(run_dir / "validation.json", validation)
    log(
        json.dumps({k: validation[k] for k in ("status", "reasons", "candidate_error")})
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="mpiifacegaze")
    parser.add_argument("--datasets-root", type=Path, default=Path("/mnt/datasets"))
    parser.add_argument("--cache-root", type=Path, default=Path("/mnt/data/cache"))
    parser.add_argument("--results-root", type=Path, default=Path("/mnt/results"))
    parser.add_argument("--models-root", type=Path, default=Path("/mnt/models/models"))
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="scratch space (default: system temp)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    pre = commands.add_parser(
        "preprocess", help="build the preprocessed cache for a data version"
    )
    pre.add_argument("--data-version", default="latest")
    pre.set_defaults(handler=cmd_preprocess)

    train = commands.add_parser("train", help="train and save the run to results")
    train.add_argument("--data-version", default="latest")
    train.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    train.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    train.add_argument("--epochs", type=int, default=10, help="epochs in full mode")
    train.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    train.add_argument("--workers", type=int, default=4)
    train.add_argument(
        "--no-warm-start",
        dest="warm_start",
        action="store_false",
        help="train from ImageNet weights instead of the production model",
    )
    train.set_defaults(handler=cmd_train)

    pub = commands.add_parser(
        "publish", help="validate a run and publish it if it passes"
    )
    pub.add_argument("--run-id", required=True)
    pub.add_argument("--test", type=int, default=14, help="MPII test participant")
    pub.add_argument(
        "--limit", type=int, default=None, help="score on a subset (smoke runs)"
    )
    pub.add_argument("--max-error", type=float, default=0.10)
    pub.add_argument("--max-regression", type=float, default=0.05)
    pub.add_argument(
        "--public-base-url",
        default=os.environ.get("MODELS_PUBLIC_URL", "http://localhost/models"),
        help="public URL of --models-root, for latest.json",
    )
    pub.set_defaults(handler=cmd_publish)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
