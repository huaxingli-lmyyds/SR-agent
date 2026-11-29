"""Immutable validation and metric protocol for HPO experiments."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from agent.tasks.speaker_verification import METRIC_PROTOCOL_ID, METRIC_UNITS
from agent.utils import ConfigParser
from agent.utils.path_tool import resolve_config_path, resolve_project_path
from recipes.voxceleb.speaker_inventory import excluded_speaker_ids
from recipes.voxceleb.verification_compat import normalization_mode


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _resolve_required_file(value: Any, field: str, *, config: bool = False) -> Path:
    if value is None or not str(value).strip():
        raise ValueError(f"HPO requires {field}")
    path = resolve_config_path(str(value)) if config else resolve_project_path(str(value))
    if not path.is_file():
        raise ValueError(f"HPO {field} file not found: {path}")
    return path


def validate_training_exclusions(validation_pairs: Path, training_exclusion_pairs: Path,
                                 *, heldout_pairs: Path | None = None) -> None:
    validation_speakers = excluded_speaker_ids(validation_pairs)
    excluded_speakers = excluded_speaker_ids(training_exclusion_pairs)
    if not validation_speakers <= excluded_speakers:
        missing = sorted(validation_speakers - excluded_speakers)
        raise ValueError(
            "training_exclusion_pairs does not cover all validation speakers; "
            f"missing: {', '.join(missing[:10])}"
        )
    if heldout_pairs is not None:
        heldout_speakers = excluded_speaker_ids(heldout_pairs, check_labels=True)
        if heldout_speakers & validation_speakers:
            raise ValueError("held-out test speakers overlap validation speakers")
        if not heldout_speakers <= excluded_speakers:
            raise ValueError("training_exclusion_pairs does not cover all held-out test speakers")


def _check_generated_exclusions(
    validation: Path, exclusions: Path, validation_hash: str, exclusion_hash: str
) -> None:
    """Check the generator's held-out membership before dispatching any Trial."""
    manifest = validation.with_name("hpo_validation_manifest.json")
    if validation.name != "hpo_validation.txt" or not manifest.is_file():
        return
    record = json.loads(manifest.read_bytes())
    integrity = record.get("integrity") if isinstance(record, dict) else None
    if (not isinstance(integrity, dict)
            or integrity.get("hpo_validation_sha256") != validation_hash
            or integrity.get("validation_test_speaker_overlap") != 0):
        raise ValueError(f"generated validation protocol conflicts with manifest: {manifest}")

    expected = integrity.get("training_exclusions_sha256")
    if expected == exclusion_hash:
        return
    reference = validation.with_name("training_exclusions.txt")
    if expected and reference.is_file() and file_sha256(reference) == expected:
        if not excluded_speaker_ids(reference) <= excluded_speaker_ids(exclusions):
            raise ValueError("training_exclusion_pairs does not cover all held-out test speakers")
        return
    # Older manifests only fingerprint the original final-test membership.
    original = record.get("test_pairs")
    if isinstance(original, str) and original:
        heldout = Path(original)
        if heldout.is_file() and file_sha256(heldout) == integrity.get("test_pairs_sha256"):
            validate_training_exclusions(validation, exclusions, heldout_pairs=heldout)
            return
    raise ValueError(f"cannot verify held-out test exclusions against manifest: {manifest}")


def resolve_hpo_validation_protocol(
    runtime_options: Any,
    *,
    persisted_execution: dict[str, Any] | None = None,
    require_explicit: bool,
) -> dict[str, Any]:
    """Resolve and verify the immutable validation inputs used by an HPO Study."""
    runtime = dict(runtime_options or {}) if isinstance(runtime_options, dict) else {}
    persisted = dict(persisted_execution or {})
    if runtime.get("test_pairs") is not None:
        raise ValueError("test_pairs cannot be supplied to HPO; use them only after model lock")

    if require_explicit:
        verification_value = runtime.get("verification_config")
        validation_value = runtime.get("validation_pairs")
    else:
        verification_value = (
            runtime.get("verification_config")
            or persisted.get("evaluation_config_path")
        )
        validation_value = (
            runtime.get("validation_pairs")
            or persisted.get("validation_pairs_path")
        )

    verification_config = _resolve_required_file(
        verification_value, "verification_config", config=True
    )
    try:
        config = ConfigParser(str(verification_config)).load_config(resolve_references=True)
    except Exception as exc:
        raise ValueError(
            f"invalid HPO verification_config: {verification_config}: {exc}"
        ) from exc
    validation_pairs = _resolve_required_file(validation_value, "validation_pairs")
    # Never silently equate validation pairs with the complete training
    # exclusion protocol.  A held-out final-test protocol may contain other
    # speakers that must be excluded from training without being exposed to
    # HPO evaluation.  New Studies provide this file explicitly; resumed
    # Studies recover the already frozen path from their execution record.
    training_exclusion_value = runtime.get("training_exclusion_pairs")
    if not require_explicit:
        training_exclusion_value = (
            training_exclusion_value
            or persisted.get("training_exclusion_pairs_path")
        )
    training_exclusion_pairs = _resolve_required_file(
        training_exclusion_value, "training_exclusion_pairs"
    )
    validate_training_exclusions(validation_pairs, training_exclusion_pairs)

    resolved = {
        **runtime,
        "verification_config": str(verification_config),
        "validation_pairs": str(validation_pairs),
        "training_exclusion_pairs": str(training_exclusion_pairs),
        "verification_config_sha256": file_sha256(verification_config),
        "validation_pairs_sha256": file_sha256(validation_pairs),
        "training_exclusion_pairs_sha256": file_sha256(training_exclusion_pairs),
        "metric_protocol": METRIC_PROTOCOL_ID,
        "metric_units": dict(METRIC_UNITS),
    }
    _check_generated_exclusions(validation_pairs, training_exclusion_pairs,
                                resolved["validation_pairs_sha256"], resolved["training_exclusion_pairs_sha256"])
    resolved.pop("cohort_protocol", None)
    mode = normalization_mode(config.get("score_norm"))
    if mode:
        cohort = {"version": 1, "mode": mode}
        configured = resolve_project_path(config["train_data"])
        if configured != (resolve_project_path(config["save_folder"]) / "train.csv").resolve():
            cohort["csv_sha256"] = file_sha256(configured)
        resolved["cohort_protocol"] = cohort
    if persisted and resolved.get("cohort_protocol") != persisted.get("cohort_protocol"):
        raise ValueError("persisted normalization cohort protocol changed or predates frozen exclusions")
    for field in (
        "verification_config_sha256",
        "validation_pairs_sha256",
        "training_exclusion_pairs_sha256",
    ):
        expected = persisted.get(field)
        if expected is not None and expected != resolved[field]:
            raise ValueError(f"persisted HPO validation input changed: {field}")
    persisted_protocol = persisted.get("metric_protocol")
    if persisted and persisted_protocol != METRIC_PROTOCOL_ID:
        raise ValueError(
            "legacy or incompatible HPO metric protocol cannot be resumed: "
            f"{persisted_protocol!r}"
        )
    return resolved


def metric_protocol_record() -> dict[str, Any]:
    return {
        "metric_protocol": METRIC_PROTOCOL_ID,
        "metric_units": dict(METRIC_UNITS),
    }


__all__ = [
    "METRIC_PROTOCOL_ID",
    "METRIC_UNITS",
    "file_sha256",
    "metric_protocol_record",
    "resolve_hpo_validation_protocol",
    "validate_training_exclusions",
]
