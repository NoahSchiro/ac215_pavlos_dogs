"""The validation gate: may a newly trained model be published?

Two checks, both on the error after per-user calibration (what players get,
since the app calibrates every user), measured in screen-fraction units:

  - an absolute ceiling: the model must be usable at all;
  - no regression: at most `max_regression` (relative) worse than the model
    in production, both scored on the same test set in the same run.

Plus a contract check: the browser feeds the ONNX three ImageNet-normalized
crops named face / left_eye / right_eye and reads a (B, 2) "prediction", so
a model that differs cannot ship however accurate it is.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import onnx
import torch

# What ui/src/vision/model.ts feeds the model and reads back.
BROWSER_INPUTS = {
    "face": (3, 224, 224),
    "left_eye": (3, 36, 60),
    "right_eye": (3, 36, 60),
}
BROWSER_OUTPUT = "prediction"


@dataclass(frozen=True)
class Verdict:
    passed: bool
    candidate_error: float
    production_error: float | None
    max_error: float
    max_regression: float
    reasons: list[str] = field(default_factory=list)


def decide(
    candidate_error: float,
    production_error: float | None,
    *,
    max_error: float,
    max_regression: float,
    contract_problems: list[str] | None = None,
) -> Verdict:
    """Pass only if every check passes; `reasons` lists each failure."""
    reasons = list(contract_problems or [])
    if not math.isfinite(candidate_error):
        reasons.append(f"candidate error is {candidate_error}")
    elif candidate_error > max_error:
        reasons.append(
            f"error {candidate_error:.4f} is above the ceiling {max_error:.4f}"
        )
    if production_error is not None and math.isfinite(candidate_error):
        allowed = production_error * (1 + max_regression)
        if candidate_error > allowed:
            reasons.append(
                f"error {candidate_error:.4f} is more than {max_regression:.0%} worse"
                f" than production's {production_error:.4f}"
            )
    return Verdict(
        passed=not reasons,
        candidate_error=candidate_error,
        production_error=production_error,
        max_error=max_error,
        max_regression=max_regression,
        reasons=reasons,
    )


def _dims(value: onnx.ValueInfoProto) -> list[int | str]:
    return [
        d.dim_value if d.HasField("dim_value") else d.dim_param
        for d in value.type.tensor_type.shape.dim
    ]


def onnx_contract_problems(path: Path) -> list[str]:
    """How the ONNX file differs from what the browser expects (empty if it doesn't)."""
    graph = onnx.load(str(path), load_external_data=False).graph
    problems: list[str] = []
    inputs = {value.name: _dims(value) for value in graph.input}
    if sorted(inputs) != sorted(BROWSER_INPUTS):
        problems.append(
            f"inputs are {sorted(inputs)}, the browser feeds {sorted(BROWSER_INPUTS)}"
        )
    for name, shape in BROWSER_INPUTS.items():
        dims = inputs.get(name)
        if dims is not None and tuple(dims[1:]) != shape:
            problems.append(f"input {name} has shape {dims}, expected [batch, {shape}]")
    outputs = {value.name: _dims(value) for value in graph.output}
    if list(outputs) != [BROWSER_OUTPUT]:
        problems.append(
            f"outputs are {list(outputs)}, the browser reads [{BROWSER_OUTPUT!r}]"
        )
    elif outputs[BROWSER_OUTPUT][-1:] != [2]:
        problems.append(
            f"prediction has shape {outputs[BROWSER_OUTPUT]}, expected [batch, 2]"
        )
    return problems


def checkpoint_contract_problems(path: Path) -> list[str]:
    """Training choices the browser depends on, read from the run's best.pt."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    problems: list[str] = []
    if state.get("output_mode") != "screen_fraction":
        problems.append(
            f"output_mode is {state.get('output_mode')!r}; the app steers by screen_fraction"
        )
    if state.get("pretrained") is False:
        problems.append(
            "trained without ImageNet normalization; the browser always applies it"
        )
    return problems
