import csv
from pathlib import Path

import pytest

from agent.core.experiment_plan import ComparisonProtocol, file_fingerprint
from agent.data_processing.experiment_plans import (
    generate_plans,
    publish_selection,
)
from agent.data_processing.preparation import PreparationOptions, prepare_audio
from tests.unit.test_audio_preparation import raw_audio


def test_plans_publish_before_training_and_are_immutable(tmp_path):
    prepared = prepare_audio(raw_audio(tmp_path / "raw"), tmp_path / "prepared")
    root = Path(prepared["root"])
    protocol = ComparisonProtocol(prepared["protocol_sha256"], file_fingerprint(root / "validation_pairs.txt"), "config")
    training = {"epochs": 10, "optimizer_updates": 8, "parameters": {"seed": 11, "step_size": 4, "sentence_len": 3.0}}
    plans, _ = generate_plans(prepared, protocol, tmp_path / "plans", training=training,
                             recipe_variants=[{"sentence_len": 2.0}])
    assert {p.data["policy"] for p in plans} >= {"full", "random_half"}
    for plan in plans:
        assert Path(plan.data["selection"]["manifest"]).is_file()
        assert plan.training["optimizer_updates"] == 8
        assert plan.data["frozen_data"]["train_annotation"]["sha256"] == file_fingerprint(root / "train.csv")
    assert any(p.decision.get("control_plan_id") for p in plans)
    again, _ = generate_plans(prepared, protocol, tmp_path / "plans", training=training,
                             recipe_variants=[{"sentence_len": 2.0}])
    assert [p.execution_fingerprint for p in again] == [p.execution_fingerprint for p in plans]
    with pytest.raises(ValueError, match="frozen AutoML"):
        generate_plans(prepared, protocol, tmp_path / "plans", training={**training, "optimizer_updates": 9})


def test_infeasible_coverage_is_explicit(tmp_path):
    raw = raw_audio(tmp_path / "raw")
    with (raw / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "speaker_id", "session_id"])
        for wav in sorted(raw.rglob("0.wav")):
            writer.writerow([wav.relative_to(raw).as_posix(), wav.parent.parent.name, wav.parent.name])
    prepared = prepare_audio(raw, tmp_path / "prepared", PreparationOptions(labels_csv="labels.csv"))
    # One remaining training clip per speaker: half cannot cover every identity.
    data = publish_selection(prepared, tmp_path / "selection", "coverage_half", 11,
                             coverage={"speaker_fraction": 1, "session_fraction": 1})
    selection = data["selection"]
    assert not selection["feasible"]
    assert any(reason.startswith("speaker_fraction:") for reason in selection["infeasible_reasons"])
    assert selection["target_audio_seconds"] == selection["eligible_audio_seconds"] / 2
    assert selection["audio_seconds"] < selection["eligible_audio_seconds"]
