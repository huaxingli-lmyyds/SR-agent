import csv
from types import SimpleNamespace

import pytest

from agent.data_processing.training_selection import training_selection


def inventory(tmp_path):
    path = tmp_path / "train.csv"
    records = {}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("ID", "duration", "wav", "start", "stop", "spk_id"))
        for speaker in ("a", "b", "c"):
            for session in ("x", "y"):
                for clip in range(4):
                    key = f"{speaker}/{session}/{clip}"
                    wav = f"{tmp_path}/{key}.wav"
                    writer.writerow((key, 2, wav, 0, 32000, speaker))
                    records[key] = dict(duration=2.0, wav=wav, start="0", stop="32000", spk_id=speaker)
    return path, SimpleNamespace(data_ids=list(records), data=records)


@pytest.mark.parametrize("policy,count", [("full", 24), ("random_half", 12), ("coverage_half", 12)])
def test_policy_selects_reproducible_loader_rows(tmp_path, policy, count):
    annotation, dataset = inventory(tmp_path)
    indices, evidence = training_selection(dataset, annotation, tmp_path, policy, 11, 1, tmp_path)
    _, repeat = training_selection(dataset, annotation, tmp_path, policy, 11, 1, None)
    assert evidence["loader_sha256"] == repeat["loader_sha256"]
    assert evidence["audio_seconds"] == 2 * count
    with open(evidence["manifest"], encoding="utf-8") as handle:
        assert [r["ID"] for r in csv.DictReader(handle)] == [dataset.data_ids[i] for i in indices]
    if policy == "coverage_half":
        assert evidence["speakers"] == 3 and evidence["sessions"] == 6


def test_old_loader_with_same_ids_is_detected(tmp_path):
    path, dataset = inventory(tmp_path)
    dataset.data[dataset.data_ids[1]]["wav"] = "stale.wav"
    with pytest.raises(ValueError, match="training loader/manifest mismatch"):
        training_selection(dataset, path, tmp_path, "full", 11, 1, tmp_path)


def test_group_errors_share_threshold_and_preserve_missing_classes(tmp_path):
    from recipes.voxceleb.verification_groups import duration_errors
    path, _ = inventory(tmp_path)
    # Change one duration to distinguish the two predeclared groups.
    path.write_text(path.read_text().replace("a/x/0,2,", "a/x/0,1,"), encoding="utf-8")
    result = duration_errors(["1 a/x/0.wav a/y/1.wav", "0 a/x/1.wav b/y/1.wav"],
                             [0.4], [0.6], 0.4, 1.5, path, path)
    assert result["groups"]["short"]["frr"] == 1.0
    assert result["groups"]["short"]["far"] is None
    assert result["groups"]["regular"]["far"] == 1.0


def test_checkpoint_failures_generate_readonly_diagnosis():
    from agent.agents.system_diagnostics import diagnose_trials
    trials = [SimpleNamespace(trial_id=str(i), status="failed", stop_reason="loader failed",
                              cost={"evaluated_checkpoint": f"checkpoint-{i}", "failure_stage": "evaluation",
                                    "failure_fingerprint": "same failure"}) for i in range(2)]
    assert diagnose_trials(trials[:1])[0]["issue"] == "checkpoint_evaluation_failure"
    finding, = diagnose_trials(trials)
    assert finding["issue"] == "repeated_checkpoint_evaluation_failure"
    assert finding["checkpoint"] == "checkpoint-1"
    assert finding["next_check"] == "replay_validation_from_checkpoint"
