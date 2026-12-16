from dataclasses import replace

from agent.agents.automl_confirmation import (
    comparable_candidates,
    confirm_and_deliver,
    evaluate_locked_test,
)
from agent.agents.experiment_planning import ExperimentWorkflow
from agent.core.experiment_budget import ExperimentBudget
from agent.core.experiment_plan import ComparisonProtocol, ExperimentPlan
from tests.unit.test_automl_workflow import Executor


def test_zero_training_delivery_is_not_a_multiseed_result(tmp_path):
    protocol = ComparisonProtocol("data", "pairs", "config")
    plan = ExperimentPlan("pretrained", protocol.signature, adaptation_mode="pretrained_eval", initialization={"fixed": True})
    budget = ExperimentBudget(tmp_path / "budget.json", limits=dict(max_actions=5, max_training_runs=0,
        max_evaluations=2, max_gpu_hours=1, max_wall_seconds=100))
    executor = Executor()
    workflow = ExperimentWorkflow(tmp_path, [plan], protocol, budget, executor)
    try:
        workflow.run()
        confirmation = confirm_and_deliver(workflow)
        assert confirmation["status"] == "complete"
        summary = confirmation["candidates"][0]
        assert summary["statistical_sample_count"] == 0
        assert summary["independent_training_seeds"] == []
        assert budget.snapshot()["training_runs"] == 0
        assert (tmp_path / "delivery.json").exists()
        assert evaluate_locked_test(workflow, confirmation)["status"] == "not_run"
        before = len(executor.calls)
        confirm_and_deliver(workflow)
        assert len(executor.calls) == before
    finally:
        budget.close()


def test_incomplete_confirmation_does_not_lock_delivery(tmp_path):
    protocol = ComparisonProtocol("data", "pairs", "config")
    plan = ExperimentPlan("train", protocol.signature, training={"parameters": {"seed": 11}})
    budget = ExperimentBudget(tmp_path / "budget.json", limits=dict(max_actions=5, max_training_runs=2,
        max_evaluations=5, max_gpu_hours=1, max_wall_seconds=100))
    workflow = ExperimentWorkflow(tmp_path, [plan], protocol, budget, Executor())
    try:
        workflow.run()
        confirmation = confirm_and_deliver(workflow)
        assert confirmation["status"] == "incomplete"
        assert not (tmp_path / "delivery.json").exists()
        assert confirmation["candidates"][0]["successful_evaluations"] == 1
    finally:
        budget.close()


def test_comparison_requires_same_protocol_and_honors_objective(tmp_path):
    protocol = ComparisonProtocol("data", "pairs", "config", primary_metric="min_dcf")
    plan = ExperimentPlan("a", protocol.signature)
    budget = ExperimentBudget(tmp_path / "budget.json", limits=dict(max_actions=8, max_training_runs=5,
        max_evaluations=5, max_gpu_hours=1, max_wall_seconds=100))
    workflow = ExperimentWorkflow(tmp_path, [plan, replace(plan, plan_id="b", training={"seed": 2})], protocol, budget, Executor())
    try:
        workflow.run()
        a, b = workflow.state["records"]
        a["result"]["metrics"] = {"eer": .01, "min_dcf": 20}
        b["result"]["metrics"] = {"eer": .1, "min_dcf": 10}
        assert comparable_candidates(workflow)[0] is b
        workflow.state["records"].append({"action": {"action_id": "replica", "plan_id": "b",
                                                      "kind": "replicate", "seed": 30011},
            "result": {**b["result"], "metrics": {"eer": .1, "min_dcf": 40}}})
        assert comparable_candidates(workflow)[0] is a  # b averages 25 across the two seeds
        workflow.state["records"].pop()
        b["result"]["protocol_signature"] = "incompatible_units"
        assert comparable_candidates(workflow) == [a]
    finally:
        budget.close()
