from dataclasses import replace

import pytest

from agent.core.deadlines import ResourceBudgetExhausted
from agent.core.experiment_budget import ExperimentBudget
from agent.core.experiment_plan import ComparisonProtocol, ExperimentPlan


def test_plan_identity_defaults_and_protocol():
    protocol = ComparisonProtocol("dataset", "pairs", "config")
    plan = ExperimentPlan.from_dict({"plan_id": "legacy", "protocol_signature": protocol.signature})
    assert plan.adaptation_mode == "scratch"
    assert replace(plan, plan_id="other", decision={"reason": "new"}).execution_fingerprint == plan.execution_fingerprint
    assert replace(plan, training={"seed": 3}).execution_fingerprint != plan.execution_fingerprint
    assert replace(protocol, primary_metric="min_dcf").signature != protocol.signature
    with pytest.raises(ValueError, match="fractional"):
        replace(plan, data={"policy": "random_half"}, training={"data_fraction": 0.5})
    with pytest.raises(ValueError, match="initialization"):
        replace(plan, adaptation_mode="full_finetune")
    with pytest.raises(ValueError, match="safe"):
        plan.operation_context("../trial")


def test_budget_reserves_confirmation_and_settles_once(tmp_path):
    limits = dict(max_gpu_hours=1, max_wall_seconds=1000, max_training_runs=3, max_evaluations=5, max_actions=6)
    reserve = dict(training_runs=2, evaluations=2, actions=2, gpu_seconds=1800, wall_seconds=200)
    budget = ExperimentBudget(tmp_path / "budget.json", limits=limits, confirmation_reserve=reserve, clock=lambda: 100)
    try:
        grant = dict(training_runs=1, evaluations=1, actions=1, gpu_seconds=1000, wall_seconds=100)
        budget.reserve("train1", grant)
        with pytest.raises(ResourceBudgetExhausted):
            budget.reserve("train2", grant)
        budget.settle("train1", {**grant, "gpu_seconds": 100}, status="failed")
        budget.settle("train1", grant)
        assert budget.snapshot()["gpu_seconds"] == 100
        assert budget.available()["training_runs"] == 0
        budget.reserve("confirm", {**grant, "training_runs": 2}, confirmation=True)
    finally:
        budget.close()
    resumed = ExperimentBudget(tmp_path / "budget.json", limits=limits, confirmation_reserve=reserve,
                               resume=True, clock=lambda: 110)
    assert resumed.snapshot()["gpu_seconds"] == 1100
    assert resumed.snapshot()["cost_may_be_incomplete"]
    assert resumed.available(confirmation=True)["training_runs"] == 0
    resumed.close()
    again = ExperimentBudget(tmp_path / "budget.json", limits=limits, confirmation_reserve=reserve, resume=True, clock=lambda: 111)
    assert again.snapshot()["gpu_seconds"] == 1100
    with pytest.raises(ValueError, match="already journaled"):
        again.reserve("confirm", grant)
    again.close()


def test_zero_training_evaluation_still_has_limits(tmp_path):
    limits = dict(max_gpu_hours=1, max_wall_seconds=60, max_training_runs=0, max_evaluations=1, max_actions=3)
    budget = ExperimentBudget(tmp_path / "budget.json", limits=limits)
    try:
        grant = dict(evaluations=1, actions=1, wall_seconds=10)
        budget.reserve("eval", grant)
        budget.settle("eval", grant)
        with pytest.raises(ResourceBudgetExhausted):
            budget.reserve("eval2", grant)
    finally:
        budget.close()


def test_recovery_uses_durable_actual_cost_before_ledger_commit(tmp_path):
    from agent.utils.atomic_json import write_json_atomic
    limits = dict(max_gpu_hours=1, max_wall_seconds=100, max_training_runs=1, max_evaluations=1, max_actions=2)
    budget = ExperimentBudget(tmp_path / "budget.json", limits=limits)
    budget.reserve("action", dict(actions=1, training_runs=1, evaluations=1, wall_seconds=50, gpu_seconds=50))
    write_json_atomic(tmp_path / "actions/action/result.json", {"status": "success",
        "cost": dict(actions=1, training_runs=1, evaluations=1, wall_seconds=5, gpu_seconds=3)})
    budget.close()
    resumed = ExperimentBudget(tmp_path / "budget.json", limits=limits, resume=True)
    try:
        assert resumed.snapshot()["gpu_seconds"] == 3
        assert not resumed.snapshot()["cost_may_be_incomplete"]
    finally:
        resumed.close()
