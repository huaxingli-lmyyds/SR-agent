"""Admission, isolation, evidence and GPU planning without GPU hardware or an API key."""
import json
from pathlib import Path

import pytest

from agent.agents.automl_advice import prioritize, propose
from agent.agents.automl_reporting import proposal_outcomes
from agent.agents.system_diagnostics import validation_progress
from agent.data_processing.training_selection import _half_recordings
from agent.hpo.automl import campaign_request, local_policy, validate_batch_layout, validate_local_proposal
from agent.hpo.contracts import StrategyProposal
from agent.hpo.history import budget_key
from agent.runners.automl_execution import AutoMLExecutor
from agent.runners.automl_resources import choose, configure
from agent.runners.speechbrain_distributed import _selected_visible_devices
from agent.runners.stage_pool import validate_options
from scripts.experiments.run_automl_benchmark import group_specification


@pytest.fixture
def base():
    path = Path(__file__).resolve().parents[2] / "configs/experiments/automl_ecapa.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_group_isolation_and_study_grants(base):
    expected = {"expanded_fixed": "fixed", "balanced_rule": "fixed", "agent_coordinator": "fixed",
                "agent_data": "fixed", "agent_training": "llm", "expanded_agent": "llm"}
    for group, mode in expected.items():
        spec = group_specification(base["automl"], group, 17)
        training = spec["training"]
        policy = local_policy(training, spec["controller_mode"])
        assert policy["controller_mode"] == mode and policy["hpo_seed"] == 17
        assert policy["runs_per_study"] == 5
        assert policy["sampler_config"]["n_startup_trials"] == 2
        context, limits = campaign_request(training, policy, 9, 600)
        assert limits["max_studies"] == 1 and limits["max_total_training_runs"] == 5
        assert context["pruner"] == "successive_halving"
        assert [b["optimizer_updates"] for b in context["budgets"]] == [1000, 4000]
        assert budget_key(context["budgets"][0]) != budget_key(context["budgets"][1])
        with pytest.raises(ValueError, match="complete Study"):
            campaign_request(training, policy, 4, 600)
    assert base["automl"]["training"]["hpo"]["controller_mode"] == "inherit"


def test_legacy_configuration_and_invalid_ladder(base):
    training = base["automl"]["training"]
    training["hpo"]["rung_updates"] = [4000, 4000]
    with pytest.raises(ValueError, match="strictly increase"):
        local_policy(training, "rule")
    del training["hpo"]
    training["hpo_trials"] = 3
    policy = local_policy(training, "fixed")
    assert policy["max_studies"] == 1 and policy["runs_per_study"] == 3
    assert policy["rung_updates"] == [4000]


def test_partitioned_gpu_estimates_and_mask(base, monkeypatch):
    spec = configure(base, 8)["automl"]
    assert base["automl"]["stage_limits"]["training_seconds"] == 7200
    assert spec["stage_limits"]["training_seconds"] == 2700
    training = spec["training"]
    training["hpo"]["gpus_per_trial"] = 4
    policy = local_policy(training, "llm")
    validate_batch_layout(training, spec["runtime_options"], policy)
    executor = AutoMLExecutor("train", "eval", {}, None, runtime=spec["runtime_options"], stage_limits=spec["stage_limits"])
    executor.configure_hpo(policy, None)
    opts = validate_options(executor.hpo_runtime)
    assert opts["max_concurrent_trials"] == 2 and opts["gpu_pool"] == list(range(8))
    assert "ddp_devices" not in opts and executor.runtime["ddp_devices"] == list(range(8))
    assert executor.estimate({"kind": "hpo"}, None)["gpu_seconds"] == 10 * (4 * 2700 + 1800)
    assert executor.estimate({"kind": "confirm_train"}, None)["gpu_seconds"] == 8 * 2700 + 1800
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,2,4,1")
    assert _selected_visible_devices([1, 2]) == "2,4"
    with pytest.raises(ValueError, match="dividing"):
        configure(base, 5)


def test_ddp_rejects_incompatible_batches_and_proposals(base):
    spec = base["automl"]
    training = spec["training"]
    training["search_space"]["parameters"].append(
        {"name": "batch_size", "parameter_type": "categorical", "choices": [72, 64]})
    policy = local_policy(training, "llm")
    with pytest.raises(ValueError, match="divisible"):
        validate_batch_layout(training, spec["runtime_options"], policy)
    with pytest.raises(ValueError, match="pool"):
        validate_batch_layout(training, spec["runtime_options"], dict(policy, gpus_per_trial=4))
    contract = {"tunable": ["lr", "margin", "batch_size"], "batch_sizes": [72], "pruner": "successive_halving"}
    proposal = StrategyProposal(action="keep_strategy", search_space=training["search_space"])
    with pytest.raises(ValueError, match="DDP"):
        validate_local_proposal(proposal, contract)
    training["search_space"]["parameters"][-1]["choices"] = [72]
    validate_batch_layout(training, spec["runtime_options"], policy)
    validate_local_proposal(proposal, contract)


def test_gpu_choice_only_accepts_measured_options():
    rows = [{"gpus": 2, "seconds": 10, "gpu_hours": .006}, {"gpus": 4, "seconds": 8, "gpu_hours": .009}]
    assert choose(rows, "seconds")["gpus"] == 4
    assert choose(rows, "gpu_hours")["gpus"] == 2
    fallback = choose(rows, "seconds", lambda *a, **k: {"gpus": 8, "reason": "unmeasured"})
    assert fallback["gpus"] == 4 and fallback["source"] == "rule_fallback"


def test_short_policy_preserves_turns_and_prefers_short_recordings():
    recordings = {f"{s}-{c}-{duration}": (s, c, duration)
                  for s in ("a", "b") for c in ("1", "2") for duration in (1, 2, 3)}
    short = _half_recordings(recordings, "short_half", 11)
    assert short == {p for p, (_, _, d) in recordings.items() if d < 3}


def test_proposal_guard_and_recovery_priority():
    reply = propose("data", lambda *a, **k: {"action_id": "invented"}, [{"action_id": "x"}],
                    {"action_id": "a"}, {"objective": {"primary_metric": "eer"}})
    assert reply["status"] == "unavailable"
    replay = {"kind": "replay_evaluation", "action_id": "replay"}
    assert prioritize([replay], [], {"selection_policy": "uniform_random"}, {}) == (replay, "diagnostic_recovery")


def test_feedback_uses_only_matching_search_validation():
    records = [{"status": "success", "action": {"action_id": str(i), "phase": "test" if i == 4 else "search"},
                "result": {"status": "success", "metrics": {"eer": val}, "protocol_signature": "abc"}}
               for i, val in enumerate([.05, .09, .06, .07, .01])]
    findings = validation_progress(records, "eer", "min")
    assert findings[0]["best_action_id"] == "0" and "4" not in findings[0]["recent"]
    records[2]["decision"] = {"context": {"specialists": {"data": {
        "selected": True, "control_action_id": "1", "hypothesis": "coverage"}}}}
    assert proposal_outcomes(records, "eer", "min")[0]["improvement"] == pytest.approx(.03)
    records[2]["result"]["protocol_signature"] = "different"
    assert "improvement" not in proposal_outcomes(records, "eer", "min")[0]


def test_specialist_registry_binds_two_distinct_agents_offline(tmp_path, base):
    from agent.agents.automl_advice import specialists
    from agent.agents.orchestrator import CoordinatorAgent

    controller = CoordinatorAgent(config_path=base["train_config"], output_dir=str(tmp_path / "run"),
                                  verbose=False, enable_llm_advisor=True)
    settings = base["automl"]["decision_settings"]
    assert specialists(controller, settings, "fixed") == {}
    bound = specialists(controller, settings, "llm")
    assert type(bound["data"].__self__).__name__ == "DataProcessingAgent"
    assert type(bound["training"].__self__).__name__ == "HPOAgent"


def test_gpu_calibration_uses_compatible_measurements_only(tmp_path, base):
    from hashlib import sha256
    from agent.runners.automl_resources import profiles

    def write(path, payload):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return sha256(path.read_bytes()).hexdigest()

    spec = base["automl"]
    base["initialization_manifest"] = tmp_path / "model.json"
    weights = {"embedding_model": {"sha256": "test"}}
    write(base["initialization_manifest"], {"files": weights})
    spec["prepared_data"] = tmp_path
    protocol = write(tmp_path / "prepared_protocol.json", {"version": 1})
    previous = {**spec, "prepared_data": str(tmp_path), "initialization": {"files": weights}}
    config_sha = sha256(Path(base["train_config"]).read_bytes()).hexdigest()
    write(tmp_path / "run.json", {"runner": "speechbrain", "specification": previous, "train_config_sha256": config_sha})
    folder = tmp_path / "actions" / "search_full_finetune_full"
    write(folder / "result.json", {"status": "success"})
    runtime = {"ddp": {"world_size": 3}, "device_name": "A", "prepared_protocol_sha256": protocol,
               "global_batch_size": 72, "training_recipe": {"optimizer_updates": 4000},
               "model_adaptation": {"mode": "full_finetune"}}
    write(folder / "training_raw.json", {"raw": {"status": "success", "runtime": runtime}, "seconds": 1200})
    rows, skipped = profiles(base, [tmp_path], ["A"] * 4)
    assert rows[0]["gpu_hours"] == 1 and not skipped
    with pytest.raises(ValueError, match="no eligible"):
        profiles(base, [tmp_path], ["B"] * 4)
    write(tmp_path / "prepared_protocol.json", {"version": 2})
    with pytest.raises(ValueError, match="calibration mismatch"):
        profiles(base, [tmp_path], ["A"] * 4)
