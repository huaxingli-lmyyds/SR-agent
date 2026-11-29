"""Validated dataset handoff from data processing to downstream agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from agent.utils.path_tool import is_remote_path, resolve_data_path


def build_data_handoff(
    version: Dict[str, Any], experiment_id: Any = None
) -> Dict[str, Any]:
    """Build the stable handoff payload exposed by data-processing agents."""

    decision = version.get("quality_decision") or {}
    return {
        "dataset_id": version.get("dataset_id"),
        "dataset_version": version.get("version"),
        "consumer_uri": version.get("consumer_uri"),
        "consumption_status": version.get("consumption_status"),
        "consumption_reason": version.get("consumption_reason"),
        "quality_status": decision.get("status"),
        "training_allowed": decision.get("training_allowed"),
        "blockers": decision.get("blockers") or [],
        "warnings": decision.get("warnings") or [],
        **({"prepared_data": version["prepared_data"]} if version.get("prepared_data") else {}),
        "data_processing_experiment_id": str(experiment_id)
        if experiment_id
        else None,
    }


def resolve_data_handoff(
    context: Dict[str, Any], config_data_folder: Any
) -> Dict[str, Any]:
    """Resolve the exact dataset downstream agents must consume."""

    previous = context.get("previous_results") or {}
    data_result = previous.get("data_processing_agent")
    explicit_handoff = context.get("data_handoff")
    if data_result is not None and data_result.get("status") != "success":
        raise ValueError("data processing agent did not complete successfully")

    summary = (data_result or {}).get("summary") or {}
    version = summary.get("dataset_version") or {}
    published = summary.get("data_handoff")
    if not published and version:
        published = build_data_handoff(
            version, ((data_result or {}).get("experiment_ids") or {}).get("data_processing")
        )
    if data_result is not None and not published:
        raise ValueError(
            "data processing result does not provide a dataset handoff"
        )

    handoff = published or explicit_handoff
    if handoff:
        if (
            handoff.get("training_allowed") is False
            or handoff.get("quality_status") == "block"
        ):
            blockers = handoff.get("blockers") or handoff.get(
                "quality_blockers"
            )
            blockers = ", ".join(blockers or []) or "quality gate"
            raise ValueError(
                f"data quality gate blocked downstream training: {blockers}"
            )
        status = str(handoff.get("consumption_status") or "ready")
        if status not in {"ready", "source_unchanged"}:
            raise ValueError(
                "data processing output is not ready for downstream consumption: "
                f"{handoff.get('consumption_reason') or status}"
            )
        if published and explicit_handoff:
            for key in ("dataset_id", "dataset_version", "consumer_uri", "prepared_data", "data_processing_experiment_id"):
                if key in explicit_handoff and explicit_handoff[key] != published.get(key):
                    raise ValueError(f"explicit data_handoff conflicts with published {key}")
        consumer_uri = handoff.get("consumer_uri")
        if not consumer_uri:
            raise ValueError(
                "data processing handoff does not provide consumer_uri"
            )
        resolved = (
            str(consumer_uri)
            if is_remote_path(consumer_uri)
            else str(resolve_data_path(consumer_uri))
        )
        if not is_remote_path(resolved) and not Path(resolved).exists():
            raise ValueError(
                f"data processing consumer_uri does not exist: {resolved}"
            )
        return {
            "source": "data_processing_agent"
            if data_result is not None
            else "context",
            "dataset_id": handoff.get("dataset_id"),
            "consumer_uri": resolved,
            "consumption_status": status,
            "dataset_version": handoff.get("dataset_version"),
            "data_processing_experiment_id": handoff.get(
                "data_processing_experiment_id"
            ),
            "quality_status": handoff.get("quality_status"),
            "training_allowed": handoff.get("training_allowed"),
            "blockers": handoff.get("blockers")
            or handoff.get("quality_blockers")
            or [],
            "warnings": handoff.get("warnings") or [],
            **({"prepared_data": handoff["prepared_data"]} if handoff.get("prepared_data") else {}),
        }

    requested = context.get("data_folder") or context.get("dataset_uri")
    selected = requested or config_data_folder
    return {
        "source": "context" if requested else "config",
        "dataset_id": None,
        "consumer_uri": str(selected) if is_remote_path(selected) else str(resolve_data_path(selected)),
        "consumption_status": "source_unchanged",
        "dataset_version": None,
        "data_processing_experiment_id": None,
        "quality_status": None,
        "training_allowed": None,
        "blockers": [],
        "warnings": [],
    }


__all__ = ["build_data_handoff", "resolve_data_handoff"]
