"""Versioned AutoML contracts. Runtime policy is deliberately outside the LLM."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

ADAPTATION_MODES = frozenset({"pretrained_eval", "partial_finetune", "full_finetune", "scratch"})


def fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def file_fingerprint(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ValueError("ID must be a safe, non-empty path component")
    return value


@dataclass(frozen=True)
class ComparisonProtocol:
    dataset_fingerprint: str
    validation_pairs_sha256: str
    evaluation_config_sha256: str
    primary_metric: str = "eer"
    metric_mode: str = "min"
    metric_units: dict = field(default_factory=lambda: {"eer": "ratio_0_1", "min_dcf": "x100"})
    scoring: dict = field(default_factory=dict)
    confirmation: dict = field(default_factory=lambda: {"seeds": [41, 43]})
    resource_limits: dict = field(default_factory=dict)
    target: float | None = None
    schema_version: int = 1

    def __post_init__(self):
        if self.schema_version != 1 or self.metric_mode not in {"min", "max"}:
            raise ValueError("unsupported comparison protocol")
        if not all((self.dataset_fingerprint, self.validation_pairs_sha256, self.evaluation_config_sha256)):
            raise ValueError("comparison requires frozen data, pairs and evaluation configuration")
        if self.primary_metric not in {"eer", "min_dcf"}:
            raise ValueError("ECAPA AutoML supports eer and min_dcf objectives")
        if self.metric_units != {"eer": "ratio_0_1", "min_dcf": "x100"}:
            raise ValueError("metric units must be eer fraction / min_dcf x100")
        if self.target is not None and (isinstance(self.target, bool) or not math.isfinite(self.target)):
            raise ValueError("target must be finite")
        seeds = self.confirmation.get("seeds", [])
        if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("confirmation requires distinct nonnegative integer seeds")
        if type(self.confirmation.get("top_k", 1)) is not int or self.confirmation.get("top_k", 1) < 1:
            raise ValueError("confirmation top_k must be positive")
        fingerprint(asdict(self))

    @property
    def signature(self) -> str:
        return fingerprint(asdict(self))


@dataclass(frozen=True)
class ExperimentPlan:
    plan_id: str
    protocol_signature: str
    model_family: str = "ecapa_tdnn"
    adaptation_mode: str = "scratch"
    initialization: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self):
        safe_id(self.plan_id)
        if self.schema_version != 1 or self.adaptation_mode not in ADAPTATION_MODES:
            raise ValueError("unsupported experiment plan or adaptation mode")
        if not self.protocol_signature:
            raise ValueError("a frozen comparison protocol is required")
        if self.model_family != "ecapa_tdnn":
            raise ValueError("AutoML adaptation currently supports ecapa_tdnn only")
        if self.adaptation_mode != "scratch" and not self.initialization:
            raise ValueError("adaptation requires an explicit initialization artifact")
        if self.adaptation_mode == "scratch" and self.initialization:
            raise ValueError("scratch must not silently load pretrained weights")
        if self.data.get("policy", "full") not in {"full", "random_half", "coverage_half", "short_half"}:
            raise ValueError("unsupported training data policy")
        if self.data.get("policy", "full") != "full" and self.training.get("data_fraction", 1.0) != 1.0:
            raise ValueError("data selection cannot be combined with fractional rung data")
        fingerprint(asdict(self))

    @property
    def execution_fingerprint(self) -> str:
        # Explanations and IDs do not change the computation; seeds and data do.
        fields = self.to_dict()
        for key in ("decision", "plan_id"):
            fields.pop(key)
        return fingerprint(fields)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> ExperimentPlan:
        # Records predating adaptation retain the original scratch semantics.
        return cls(**value)

    def operation_context(self, action_id: str, parent_action_id: str | None = None) -> dict:
        safe_id(action_id)
        if parent_action_id is not None:
            safe_id(parent_action_id)
        return {"experiment_plan": self.to_dict(), "plan_id": self.plan_id,
                "action_id": action_id, "parent_action_id": parent_action_id,
                "execution_fingerprint": self.execution_fingerprint}
