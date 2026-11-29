from pathlib import Path

import pytest

from agent.data_processing.handoff import (
    build_data_handoff,
    resolve_data_handoff,
)


def _context(handoff, status="success"):
    return {
        "previous_results": {
            "data_processing_agent": {
                "status": status,
                "summary": {"data_handoff": handoff},
                "experiment_ids": {"data_processing": "dp_1"},
            }
        }
    }


def test_ready_data_handoff_is_selected_for_hpo(tmp_path: Path) -> None:
    derived = tmp_path / "derived"
    derived.mkdir()

    resolved = resolve_data_handoff(
        _context(
            {
                "consumer_uri": str(derived),
                "consumption_status": "ready",
                "dataset_version": "v1",
                "data_processing_experiment_id": "dp_1",
            }
        ),
        tmp_path / "source",
    )

    assert resolved["consumer_uri"] == str(derived)
    assert resolved["source"] == "data_processing_agent"
    assert resolved["dataset_version"] == "v1"


def test_handoff_builder_keeps_stable_public_fields() -> None:
    handoff = build_data_handoff(
        {
            "dataset_id": "demo",
            "version": "v1",
            "source_uri": "source",
            "output_uri": "output",
            "consumer_uri": "consumer",
            "consumption_status": "ready",
            "consumption_reason": "complete",
            "quality_decision": {
                "status": "warn",
                "training_allowed": True,
                "blockers": [],
                "warnings": ["duration_out_of_range"],
            },
        },
        "dp_1",
    )

    assert set(handoff) == {
        "dataset_id",
        "dataset_version",
        "consumer_uri",
        "consumption_status",
        "consumption_reason",
        "quality_status",
        "training_allowed",
        "blockers",
        "warnings",
        "data_processing_experiment_id",
    }

    assert handoff["quality_status"] == "warn"
    assert handoff["warnings"] == ["duration_out_of_range"]


def test_stale_context_cannot_override_published_dataset_or_quality_gate(tmp_path):
    stale = {"consumer_uri": str(tmp_path), "dataset_version": "v1", "training_allowed": True}
    context = _context({**stale, "dataset_version": "v2", "training_allowed": False})
    context["data_handoff"] = stale
    with pytest.raises(ValueError, match="quality gate blocked"):
        resolve_data_handoff(context, tmp_path)
    context["previous_results"]["data_processing_agent"]["summary"]["data_handoff"]["training_allowed"] = True
    with pytest.raises(ValueError, match="conflicts with published dataset_version"):
        resolve_data_handoff(context, tmp_path)


def test_context_data_folder_is_used_without_upstream_result(tmp_path):
    actual = tmp_path / "selected"
    result = resolve_data_handoff({"data_folder": str(actual)}, tmp_path / "default")
    assert result["consumer_uri"] == str(actual)

def test_non_consumable_processing_output_cannot_silently_fall_back(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="not ready"):
        resolve_data_handoff(
            _context(
                {
                    "consumer_uri": None,
                    "consumption_status": "not_ready",
                    "consumption_reason": "manifests only",
                }
            ),
            tmp_path / "source",
        )


def test_successful_data_processing_must_publish_handoff(
    tmp_path: Path,
) -> None:
    context = {
        "previous_results": {
            "data_processing_agent": {
                "status": "success",
                "summary": {},
            }
        }
    }

    with pytest.raises(ValueError, match="does not provide"):
        resolve_data_handoff(context, tmp_path / "source")


def test_failed_data_processing_blocks_downstream_training(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="did not complete"):
        resolve_data_handoff(_context({}, status="failed"), tmp_path / "source")


def test_quality_gate_explicitly_blocks_hpo(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    with pytest.raises(ValueError, match="quality gate blocked"):
        resolve_data_handoff(
            _context(
                {
                    "consumer_uri": str(dataset),
                    "consumption_status": "ready",
                    "quality_status": "block",
                    "training_allowed": False,
                    "blockers": ["speaker_split_overlap"],
                }
            ),
            tmp_path / "source",
        )
