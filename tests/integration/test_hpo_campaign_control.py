import json
from pathlib import Path

import pytest

from agent.agents.communication import AgentTaskRequest
from agent.agents.hpo_agent import HPOAgent
from agent.hpo import StrategyProposal
from agent.memory import MemoryService
from agent.runners import RUNNER_ADAPTERS
from tests.fakes import FakeRunnerAdapter


@pytest.mark.parametrize("mode", ["rule", "llm"])
def test_joint_campaign_applies_matched_data_change(campaign_run, monkeypatch, mode):
    agent, request, _ = campaign_run
    request.context.update(joint_decisions=True, controller_mode=mode, sampler="grid_search",
        search_space={"parameters": [{"name": name, "parameter_type": "categorical", "choices": [value]}
                                     for name, value in (("training_data_policy", "full"),
                                                         ("sentence_len", 3.0), ("augmentation_policy", "recipe"))]})
    request.budget.update(max_training_runs=1, initial_trial_count=1, max_total_training_runs=2, max_studies=2)
    applied = []
    def choose(prompt):
        context = json.loads(prompt)["context"]
        assert {"short_crop", "coverage_half", "noise", "reverb"} <= context["plans"].keys()
        assert context["joint_evidence"]["interpretation"]["finding_index"] == 0
        return {"plan_id": "coverage_half", "reason": "test data coverage at the same update budget",
                "evidence_study_ids": [context["studies"][-1]["study_id"]]}
    monkeypatch.setattr(agent, "_request_campaign_decision", choose)
    monkeypatch.setattr(agent, "_request_json_advice", lambda *a, **k: {
        "finding_index": 0, "explanation": "Check training coverage using the matched alternative."})

    def execute(trial, attempt):
        policy = trial.parameters["training_data_policy"]
        applied.append(policy)
        short = {"positive": 20, "negative": 10, "frr": .3, "far": .1}
        regular = {**short, "frr": .1}
        return {"status": "success", "metrics": {"eer": .2 if policy == "full" else .19},
                "cost": {"duration_errors": {"groups": {"short": short, "regular": regular}} if mode == "llm" else {},
                         "training_observation": {"training_selection": {"policy": policy, "loader_sha256": policy},
                         "training_recipe": {"augmentation_policy": "recipe", "sentence_len": 3.0,
                                             "step_size": 4, "optimizer_updates": 8, "seed": 11}}}}

    monkeypatch.setattr(agent, "_trial_executor", lambda *args: execute)
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert applied == ["full", "coverage_half"]
    decision = result.summary["campaign"]["study_summaries"][0]["continuation_decision"]
    assert decision["plan"]["hypothesis"]["field"] == "training_data_policy"
    assert decision["source"] == mode
    assert decision["outcome"]["outcome"] == "observed_improvement"


def test_diagnosis_replays_only_validation(campaign_run, monkeypatch):
    from agent.hpo.service import HPOService
    from agent.utils import ExperimentTracker
    from scripts.tools.diagnose_system import replay
    agent, request, training = campaign_run
    runner = RUNNER_ADAPTERS["fake"]
    original = runner.run_evaluation
    def fail_validation(config_path, model_path, data_path, overrides):
        # Retain the fixture checkpoint as a real trainer would.
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(model_path).touch()
        return {"status": "failed", "error": "AttributeError: broken validation loader"}

    monkeypatch.setattr(runner, "run_evaluation", fail_validation)
    request.context["controller_mode"] = "fixed"
    request.budget.update(max_retries=0, max_studies=1)
    result = agent.execute_task(request)
    assert result.status == "failed"
    count = len(training)
    exp = agent._resource_experiment_ids[0]
    service = HPOService(ExperimentTracker(agent.experiments_dir))
    failed = next(t for t in service.list_trials(exp) if t.status == "failed")
    monkeypatch.setattr(runner, "run_evaluation", original)
    recovered = replay(agent.experiments_dir, exp, failed.trial_id, "cpu", 60)
    assert recovered["status"] == "success", recovered["error"]
    assert len(training) == count
    assert service.load_trial(exp, failed.trial_id).status == "failed"


@pytest.fixture
def campaign_run(tmp_path, minimal_config, dataset_dir, monkeypatch):
    runner = FakeRunnerAdapter()
    monkeypatch.setitem(RUNNER_ADAPTERS, "fake", runner)
    pairs = tmp_path / "validation.txt"
    pairs.write_text(
        "1 val1/a.wav val1/b.wav\n0 val1/a.wav val2/a.wav\n", encoding="utf-8"
    )
    agent = HPOAgent(
        config_path=str(minimal_config),
        runner="fake",
        verbose=False,
        experiments_dir=str(tmp_path / "experiments"),
        memory_service=MemoryService(tmp_path / "memory"),
        enable_llm_advisor=True,
    )
    monkeypatch.setattr(
        agent,
        "_planning_proposal",
        lambda *a, **k: StrategyProposal(action="keep_strategy"),
    )
    monkeypatch.setattr(agent, "_runtime_strategy_reviewer", lambda *a: None)
    calls = []
    original = runner.run_training

    def train(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "run_training", train)
    request = AgentTaskRequest(
        action="optimize_hyperparameters",
        objective="campaign control",
        context={
            "data_folder": str(dataset_dir),
            "sampler": "random_search",
            "pruner": "none",
            "controller_mode": "llm",
            "search_space": {
                "parameters": [
                    {
                        "name": "lr",
                        "parameter_type": "float",
                        "low": 0.0001,
                        "high": 0.003,
                    }
                ]
            },
            "budgets": [{"stage": "full", "epochs": 1, "data_fraction": 1.0}],
            "runtime_options": {
                "verification_config": str(minimal_config),
                "validation_pairs": str(pairs),
                "training_exclusion_pairs": str(pairs),
            },
        },
        budget={
            "max_training_runs": 4,
            "max_total_training_runs": 12,
            "max_studies": 3,
            "campaign_patience": 3,
        },
    )
    return agent, request, calls


def test_llm_compact_and_stop_affect_execution_and_survive_resume(
    campaign_run, monkeypatch
):
    agent, request, training = campaign_run
    reviews = []

    def choose(prompt):
        context = json.loads(prompt)["context"]
        reviews.append(context)
        return {
            "plan_id": "compact" if len(reviews) == 1 else "stop",
            "evidence_study_ids": [s["study_id"] for s in context["studies"]],
            "reason": "no confirmed improvement",
        }

    monkeypatch.setattr(agent, "_request_campaign_decision", choose)
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    campaign = result.summary["campaign"]
    assert [s["training_runs"] for s in campaign["study_summaries"]] == [4, 2]
    assert len(training) == 6 and len(reviews) == 2
    assert campaign["stop_reason"] == "controller_stop"
    decision = campaign["study_summaries"][0]["continuation_decision"]
    assert (
        decision["applied"]
        and decision["actual_plan"]["max_training_runs"] == 2
    )
    resumed = agent.execute_task(
        AgentTaskRequest(
            action="optimize_hyperparameters",
            objective="resume stopped campaign",
            context={
                "resume_experiment_id": campaign["study_summaries"][-1][
                    "experiment_id"
                ]
            },
        )
    )
    assert resumed.status == "success", resumed.error
    assert not resumed.summary["campaign_continuation_pending"]
    assert len(training) == 6 and len(reviews) == 2


@pytest.mark.parametrize("mode", ["fixed", "rule"])
def test_non_llm_modes_never_call_campaign_model(
    campaign_run, monkeypatch, mode
):
    agent, request, training = campaign_run
    request.context["controller_mode"] = mode
    monkeypatch.setattr(
        agent, "_request_campaign_decision", lambda _: pytest.fail("LLM called")
    )
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert len(result.summary["campaign"]["study_summaries"]) == 3
    if mode == "fixed":
        assert len(training) == 12
        assert all(
            "continuation_decision" not in s
            for s in result.summary["campaign"]["study_summaries"]
        )


def test_invalid_campaign_advice_falls_back_to_bounded_rule(
    campaign_run, monkeypatch
):
    agent, request, training = campaign_run
    monkeypatch.setattr(
        agent,
        "_request_campaign_decision",
        lambda _: {"plan_id": "stop", "max_training_runs": 999},
    )
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert len(training) <= 12
    decision = result.summary["campaign"]["study_summaries"][0][
        "continuation_decision"
    ]
    assert decision["source"] == "rule" and decision["error"]


def test_interrupted_campaign_review_retries_without_retraining(
    campaign_run, monkeypatch
):
    agent, request, training = campaign_run

    def interrupt(_):
        raise KeyboardInterrupt()

    monkeypatch.setattr(agent, "_request_campaign_decision", interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.execute_task(request)
    eid = agent._resource_experiment_ids[-1]
    monkeypatch.setattr(
        agent,
        "_request_campaign_decision",
        lambda prompt: {"plan_id": "continue", "reason": "resume consultation",
                        "evidence_study_ids": [json.loads(prompt)["context"]["studies"][-1]["study_id"]]},
    )
    result = agent.execute_task(
        AgentTaskRequest(
            action="optimize_hyperparameters",
            objective="resume",
            context={"resume_experiment_id": eid},
        )
    )
    assert result.status == "success", result.error
    assert len(training) == 4
    decision = result.summary["campaign"]["study_summaries"][-1][
        "continuation_decision"
    ]
    assert decision["status"] == "decided" and decision["source"] == "llm"
    assert decision["consultation"]["attempts"] == 2


@pytest.mark.parametrize("interrupt_after_reservation", [False, True])
def test_resume_campaign_from_first_study_consumes_saved_decision_once(
    campaign_run, monkeypatch, interrupt_after_reservation
):
    agent, request, training = campaign_run
    calls = []

    def choose(prompt):
        evidence = json.loads(prompt)["context"]["studies"]
        calls.append(evidence[-1]["study_id"])
        return {"plan_id": "compact" if len(evidence) == 1 else "stop",
                "reason": "retain confirmation within budget", "evidence_study_ids": [calls[-1]]}

    monkeypatch.setattr(agent, "_request_campaign_decision", choose)
    create = agent._create_study_record

    def interrupt(tracker, campaign, index, *args):
        if index == 1:
            if interrupt_after_reservation:
                create(tracker, campaign, index, *args)
            raise KeyboardInterrupt()
        return create(tracker, campaign, index, *args)

    monkeypatch.setattr(agent, "_create_study_record", interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.execute_task(request)
    first_id = agent._resource_experiment_ids[0]
    assert len(training) == 4 and len(calls) == 1
    monkeypatch.setattr(agent, "_create_study_record", create)
    resume = AgentTaskRequest(agent.action, "recover Campaign",
                              context={"resume_experiment_id": first_id, "resume_campaign": True})
    for _ in range(2):
        result = agent.execute_task(resume)
        assert result.status == "success", result.error
        summaries = result.summary["campaign"]["study_summaries"]
        assert [s["training_runs"] for s in summaries] == [4, 2]
        assert summaries[0]["continuation_decision"]["applied_experiment_id"] == summaries[1]["experiment_id"]
        assert result.summary["campaign"]["stop_reason"] == "controller_stop"
        assert len(training) == 6 and len(calls) == 2


def test_initial_campaign_reservation_replays_frozen_plan_without_planning_again(campaign_run, monkeypatch):
    agent, request, training = campaign_run
    request.context.update(controller_mode="fixed")
    request.budget.update(max_studies=2, max_training_runs=2, max_total_training_runs=4)
    create = agent._create_study_record
    reserved = []
    def interrupt(*args):
        reserved.append(create(*args))
        raise KeyboardInterrupt()
    monkeypatch.setattr(agent, "_create_study_record", interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.execute_task(request)
    monkeypatch.setattr(agent, "_create_study_record", create)
    result = agent.execute_task(AgentTaskRequest(agent.action, "recover first launch",
        context={"resume_experiment_id": reserved[0], "resume_campaign": True}))
    assert result.status == "success", result.error
    assert result.experiment_ids["campaign"][0] == reserved[0]
    assert len(training) == 4


@pytest.mark.parametrize("exhaust_first", [False, True])
def test_controller_comparison_executes_and_accounts_for_invalid_model_replies(
    tmp_path, minimal_config, dataset_dir, monkeypatch, exhaust_first
):
    from types import SimpleNamespace
    from scripts.experiments.run_hpo_optimization_comparison import main
    monkeypatch.setitem(RUNNER_ADAPTERS, "fake", FakeRunnerAdapter())
    class TestAgent(HPOAgent):
        def __init__(self, **kwargs):
            super().__init__(runner="fake", verbose=False, **kwargs)
            self._llm = SimpleNamespace(invoke=lambda _: SimpleNamespace(
                content="invalid", usage_metadata={"total_tokens": 9}))
        def _bind_resource_budget(self, request, campaign, **kwargs):
            super()._bind_resource_budget(request, campaign, **kwargs)
            if exhaust_first and request.context["controller_mode"] == "fixed":
                self._resource_budget.data["deadline_epoch"] = self._resource_budget.clock() - 1
                self._resource_budget.check()
    monkeypatch.setattr("agent.agents.hpo_agent.HPOAgent", TestAgent)
    pairs = tmp_path / "validation.txt"
    pairs.write_text("1 val1/a.wav val1/b.wav\n0 val1/a.wav val2/a.wav\n")
    request = {
        "comparison": "controllers", "seeds": [11], "config_path": str(minimal_config),
        "context": {"sampler": "random_search", "pruner": "none", "data_folder": str(dataset_dir),
                    "runtime_options": {"device": "cpu", "verification_config": str(minimal_config),
                                        "validation_pairs": str(pairs), "training_exclusion_pairs": str(pairs)}},
        "budget": {"max_training_runs": 1, "max_gpu_hours": 1},
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    output = tmp_path / "comparison"
    assert main(["--request", str(path), "--output", str(output), "--execute"]) == int(exhaust_first)
    rows = json.loads((output / "comparison.json").read_text())["arms"]
    assert [row["controller_mode"] for row in rows] == ["fixed", "rule", "llm"]
    assert all(row["status"] == "success" and row["gpu_hours"] == 0 for row in rows[1:])
    assert rows[0]["budget_exhausted"] == exhaust_first
    assert [row["advisor_attempt_count"] for row in rows[:2]] == [0, 0]
    assert rows[-1]["advisor_attempt_count"] > 0 and rows[-1]["advisor_usage_complete"]
    assert rows[-1]["advisor_observed_tokens"] == 9 * rows[-1]["advisor_attempt_count"]


@pytest.mark.parametrize("total,decisions,expected", [
    (26, None, [13, 11]), (23, None, [13]), (26, [], [13, 13]),
])
def test_cross_stage_campaign_reserves_complete_promotion_brackets(
    campaign_run, monkeypatch, total, decisions, expected
):
    agent, request, training = campaign_run
    request.context.update(
        sampler="tpe",
        pruner="successive_halving",
        cross_stage_probes=True,
        cross_stage_decisions=decisions,
        budgets=[
            {"stage": str(n), "epochs": n, "data_fraction": 1.0}
            for n in (1, 2, 3)
        ],
    )
    request.budget.update(
        max_training_runs=13,
        max_total_training_runs=total,
        max_studies=2,
        initial_trial_count=9,
        promotion_limits=[3, 1],
        candidate_batch_size=3,
    )
    monkeypatch.setattr(
        agent,
        "_request_cross_stage_proposal",
        lambda _: pytest.fail("tied scores have no ranking contrast"),
    )

    def compact(prompt):
        assert decisions is None, "ablated Campaign boundary requested advice"
        context = json.loads(prompt)["context"]
        return {
            "plan_id": "compact",
            "reason": "retain full confirmation at lower cost",
            "evidence_study_ids": [context["studies"][-1]["study_id"]],
        }

    monkeypatch.setattr(agent, "_request_campaign_decision", compact)
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert [
        s["training_runs"]
        for s in result.summary["campaign"]["study_summaries"]
    ] == expected
    assert len(training) == sum(expected)
    if decisions == []:
        assert result.summary["campaign"]["study_summaries"][0]["continuation_decision"]["source"] == "rule"
    if total == 23:
        assert (
            result.summary["campaign"]["stop_reason"]
            == "no_feasible_next_study"
        )
