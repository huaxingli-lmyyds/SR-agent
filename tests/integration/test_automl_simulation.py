import time
from pathlib import Path

import pytest

from agent.agents.orchestrator import CoordinatorAgent
from agent.runners import RUNNER_ADAPTERS
from agent.runners.automl_execution import AutoMLExecutor
from agent.runners.automl_simulation import SimulatedAutoMLRunner
from agent.runners.stages import execute_stage
from scripts.experiments.run_automl_benchmark import synthetic_inputs


def specification(tmp_path):
    raw, config, artifact = synthetic_inputs(tmp_path / "inputs")
    return config, {"data_folder": str(raw), "verification_config": str(config), "initialization": artifact,
        "modes": ["full_finetune"], "data_policies": ["full"], "controller_mode": "rule",
        "preparation_seconds": 30, "runtime_options": {"device": "cpu"},
        "stage_limits": {"training_seconds": 60, "evaluation_seconds": 60},
        "confirmation": {"seeds": [41, 43], "evaluate_test": True},
        "limits": {"max_actions": 15, "max_training_runs": 5, "max_evaluations": 12, "max_wall_seconds": 1000, "max_gpu_hours": 1},
        "training": {"epochs": 5, "optimizer_updates": 2, "parameters": {"seed": 11, "step_size": 1, "lr": .001},
                     "hpo_trials": 2, "sampler": "random_search", "search_space": {"parameters": [
                         {"name": "lr", "parameter_type": "float", "low": .0005, "high": .003}], "constraints": []}}}


def test_simulated_replay_confirmation_and_test_are_separated(tmp_path, monkeypatch):
    monkeypatch.setitem(RUNNER_ADAPTERS, "automl_simulation", SimulatedAutoMLRunner())
    config, spec = specification(tmp_path)
    spec["training"]["parameters"]["simulation_fail_evaluation_once"] = True
    coordinator = CoordinatorAgent(config_path=str(config), output_dir=str(tmp_path / "run"),
                                   runner="automl_simulation", verbose=False)
    calls = []

    def inline(request, path, deadline, attach):
        import json
        payload = json.loads(request.payload_json)
        calls.append(request.stage)
        if payload["overrides"].get("verification_file", "").endswith("final_test_pairs.txt"):
            assert (tmp_path / "run/automl/delivery.json").is_file()
        started = time.time()
        return {"raw": execute_stage(request), "seconds": time.time() - started}

    def factory(*args, **kwargs):
        return AutoMLExecutor(*args, **kwargs, stage_runner=inline)
    result = coordinator.run_automl(spec, executor_factory=factory)
    assert result["status"] == "success", result
    assert result["final_test"]["status"] == "success"
    assert result["final_test"]["feeds_controller"] is False
    assert result["summary"]["training_runs"] == 3
    assert result["summary"]["successful_evaluation_replays"] == 3
    assert result["summary"]["evaluations"] == 7
    assert calls.count("training") == 3
    before = len(calls)
    resumed = coordinator.run_automl(spec, resume=True, executor_factory=factory)
    assert resumed["status"] == "success"
    assert len(calls) == before
    assert resumed["resources"]["wall_seconds"] == result["resources"]["wall_seconds"]
    checkpoint = Path(result["confirmation"]["delivery"]["artifact"]["files"]["embedding_model"]["path"])
    checkpoint.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="locked model artifact changed"):
        coordinator.run_automl(spec, resume=True, executor_factory=factory)


def test_local_hpo_uses_a_slice_of_outer_budget(tmp_path, monkeypatch):
    monkeypatch.setitem(RUNNER_ADAPTERS, "automl_simulation", SimulatedAutoMLRunner())
    config, spec = specification(tmp_path)
    spec["decision_settings"] = {"enable_hpo": True}
    coordinator = CoordinatorAgent(config_path=str(config), output_dir=str(tmp_path / "run"),
                                   runner="automl_simulation", verbose=False)

    def inline(request, path, deadline, attach):
        return {"raw": execute_stage(request), "seconds": .01}

    result = coordinator.run_automl(spec, executor_factory=lambda *a, **kw: AutoMLExecutor(*a, **kw, stage_runner=inline))
    assert result["status"] == "success", result
    hpo = next(r for r in result["records"] if r["action"]["kind"] == "hpo")
    assert hpo["status"] == "success", hpo
    assert hpo["result"]["cost"]["training_runs"] == 2
    assert result["resources"]["training_runs"] == 5
    assert result["resources"]["evaluations"] == 6
    assert result["resources"]["gpu_hours"] == 0
