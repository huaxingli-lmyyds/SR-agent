"""Exercise the actual HPO scheduler/tools, using only in-process simulated stages."""
import json

import pytest

from agent.agents.orchestrator import CoordinatorAgent
from agent.runners import RUNNER_ADAPTERS
from agent.runners.automl_execution import AutoMLExecutor
from agent.runners.automl_simulation import SimulatedAutoMLRunner
from agent.runners.stages import execute_stage
from agent.runners.stage_pool import StagePool
from tests.integration.test_automl_simulation import specification


def inline_pool(pool, executor, jobs):
    results = {}
    for trial, attempt in jobs:
        iterator = executor.steps(trial, attempt)
        response = None
        while True:
            try:
                request, trial_id, _ = iterator.send(response)
            except StopIteration as done:
                results[trial.trial_id] = done.value
                break
            stage_id = f"{trial_id}_{attempt}_{request.stage}"
            pool.resources.start_stage(experiment_id=executor.experiment_id, trial_id=trial_id,
                attempt=attempt, stage=request.stage, gpu_count=0, stage_id=stage_id)
            response = execute_stage(request)
            pool.resources.finish_stage(stage_id=stage_id, seconds=.01)
    return results


def inline_factory(*args, **kwargs):
    def stage(request, path, deadline, attach):
        return {"raw": execute_stage(request), "seconds": .01}
    return AutoMLExecutor(*args, **kwargs, stage_runner=stage)


@pytest.mark.parametrize("mode", ["fixed", "rule", "llm"])
def test_multi_study_real_update_ladder(tmp_path, monkeypatch, mode):
    monkeypatch.setitem(RUNNER_ADAPTERS, "automl_simulation", SimulatedAutoMLRunner())
    monkeypatch.setattr(StagePool, "run", inline_pool)
    from agent.agents.hpo_agent import HPOAgent
    from agent.hpo.contracts import StrategyProposal
    from scripts.experiments.run_automl_benchmark import simulated_advisor
    calls = []
    def proposal(agent, *args, **kwargs):
        calls.append(agent.enable_llm_advisor)
        return StrategyProposal(action="keep_strategy")
    monkeypatch.setattr(HPOAgent, "_request_strategy_proposal", proposal)
    monkeypatch.setattr(HPOAgent, "_request_campaign_decision", lambda *args: {})
    config, spec = specification(tmp_path)
    spec["training"].pop("hpo_trials")
    spec["training"]["hpo"] = dict(max_studies=2, initial_trial_count=4, candidate_batch_size=2,
                                    reduction_factor=4, rung_updates=[1, 2], sampler="tpe",
                                    sampler_config={"n_startup_trials": 2})
    spec["limits"].update(max_training_runs=13, max_evaluations=14, max_wall_seconds=3000)
    spec.update(controller_mode=mode, decision_settings={"enable_hpo": True, "allow_early_stop": False})
    agent = CoordinatorAgent(config_path=str(config), output_dir=str(tmp_path / "run"),
        runner="automl_simulation", verbose=False, enable_llm_advisor=mode == "llm")
    agent._request_json_advice = simulated_advisor
    result = agent.run_automl(spec, executor_factory=inline_factory)
    record = next(r for r in result["records"] if r["action"]["kind"] == "hpo")
    observed = record["result"]
    assert observed["status"] == "success", observed.get("error")
    assert observed["cost"]["training_runs"] == 10
    assert result["summary"]["hpo_studies"] == 2
    assert record["action"]["action_id"] + "_one_study" in record["decision"]["offered_action_ids"]
    assert len(observed["hpo_result"]["summary"]["studies"]) == 2
    assert bool(calls) == (mode == "llm") and all(calls)
    assert observed["effective"]["training_recipe"]["optimizer_updates"] == 2
    root = tmp_path / "run/automl/actions" / record["action"]["action_id"] / "hpo"
    studies = list(root.rglob("study.json"))
    assert len(studies) == 2
    for path in studies:
        s = json.loads(path.read_text(encoding="utf-8"))
        assert s["controller_mode"] == mode
        assert s["candidate_batch_size"] == 2
        assert [b["optimizer_updates"] for b in s["budgets"]] == [1, 2]
    assert result["summary"]["training_runs"] == 13
    assert result["summary"]["evaluations"] == 14
    assert result["final_test"]["status"] == "success"


def test_resume_nested_campaign_after_first_study(tmp_path, monkeypatch):
    from agent.agents.hpo_agent import HPOAgent

    monkeypatch.setitem(RUNNER_ADAPTERS, "automl_simulation", SimulatedAutoMLRunner())
    monkeypatch.setattr(StagePool, "run", inline_pool)
    config, spec = specification(tmp_path)
    spec["training"].pop("hpo_trials")
    spec["training"]["hpo"] = dict(max_studies=2, initial_trial_count=2, candidate_batch_size=1,
                                    reduction_factor=2, rung_updates=[1, 2])
    spec["limits"].update(max_training_runs=9, max_evaluations=10, max_wall_seconds=2700)
    spec["decision_settings"] = {"enable_hpo": True}
    agent = CoordinatorAgent(config_path=str(config), output_dir=str(tmp_path / "run"),
        runner="automl_simulation", verbose=False)
    original = HPOAgent._review_campaign_boundary

    def interrupt(*args):
        original(*args)
        raise KeyboardInterrupt()

    monkeypatch.setattr(HPOAgent, "_review_campaign_boundary", interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.run_automl(spec, executor_factory=inline_factory)
    monkeypatch.setattr(HPOAgent, "_review_campaign_boundary", original)
    result = agent.run_automl(spec, executor_factory=inline_factory, resume=True)
    hpo = next(r["result"] for r in result["records"] if r["action"]["kind"] == "hpo")
    assert hpo["status"] == "success", hpo.get("error")
    assert hpo["cost"]["training_runs"] == 6
    assert result["summary"]["training_runs"] == 9
    assert result["summary"]["test_eer"] is not None


def test_coordinator_receives_both_controlled_alternatives_and_feedback(tmp_path, monkeypatch):
    monkeypatch.setitem(RUNNER_ADAPTERS, "automl_simulation", SimulatedAutoMLRunner())
    config, spec = specification(tmp_path)
    spec.update(controller_mode="llm", modes=["partial_finetune", "full_finetune"],
                data_policies=["full", "random_half"], primary_metric="min_dcf", target=3.2,
                decision_settings={"specialists": ["data", "training"], "max_advice_rounds": 1,
                                   "common_start": ["partial_finetune_full"], "allow_early_stop": False})
    spec["limits"]["max_training_runs"] = 4
    agent = CoordinatorAgent(config_path=str(config), output_dir=str(tmp_path / "run"),
        runner="automl_simulation", verbose=False, enable_llm_advisor=True)
    seen = []
    def advise(prompt, validator=None):
        value = json.loads(prompt)
        seen.append(value)
        return {"action_id": value["specialists"]["data"]["action_id"], "evidence_refs": ["search_partial_finetune_full"],
                "hypothesis": "check the half dataset", "reason": "coverage", "stop_condition": "budget"}
    agent._request_json_advice = advise
    result = agent.run_automl(spec, executor_factory=inline_factory)
    assert len(seen) == 1
    assert seen[0]["objective"]["target"] == 3.2
    assert seen[0]["resources"]["available_for_search"]["training_runs"] == 1
    assert seen[0]["resources"]["reserved_for_confirmation"]["training_runs"] == 2
    assert seen[0]["specialists"]["training"]["action_id"] == "search_full_finetune_full"
    assert seen[0]["specialists"]["data"]["action_id"] == "search_partial_finetune_random_half"
    assert result["summary"]["data_selected"] == result["summary"]["training_proposals"] == 1
    assert result["summary"]["training_selected"] == 0
    assert result["summary"]["proposal_outcomes"][0]["metric"] == "min_dcf"
    assert result["final_test"]["status"] == "success"
