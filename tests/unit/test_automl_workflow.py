import json
from dataclasses import replace

import pytest

from agent.agents.experiment_planning import ExperimentWorkflow, choose_action
from agent.core.experiment_budget import ExperimentBudget
from agent.core.experiment_plan import ComparisonProtocol, ExperimentPlan
from agent.utils.atomic_json import write_json_atomic


class Executor:
    def __init__(self, *, fail=False, crash=False):
        self.calls = []
        self.fail, self.crash = fail, crash

    def estimate(self, action, plan):
        return {"actions": 1, "training_runs": int(action["kind"] in {"train_adapt", "confirm_train", "replicate"}),
                "evaluations": 1, "wall_seconds": 10, "gpu_seconds": 1}

    def execute(self, action, plan, folder, grant, **kwargs):
        self.calls.append(action["kind"])
        artifact = {"path": "simulated_checkpoint"}
        if self.crash:
            write_json_atomic(folder / "training.json", {"artifact": artifact})
            raise KeyboardInterrupt()
        failed = self.fail and action["kind"] != "replay_evaluation"
        return {"status": "failed" if failed else "success", "stage": "evaluation", "artifact": artifact,
                "error": "AttributeError: evaluation loader" if failed else None,
                "metrics": {"eer": .1, "min_dcf": 5}, "protocol_signature": plan.protocol_signature,
                "cost": self.estimate(action, plan)}


def make_workflow(tmp_path, executor, *, mode="rule", advisor=None, resume=False):
    protocol = ComparisonProtocol("dataset", "pairs", "config")
    plan = ExperimentPlan("scratch", protocol.signature)
    limits = dict(max_training_runs=5, max_evaluations=8, max_actions=10, max_gpu_hours=1, max_wall_seconds=1000)
    budget = ExperimentBudget(tmp_path / "budget.json", limits=limits, resume=resume)
    workflow = ExperimentWorkflow(tmp_path, [plan, replace(plan, plan_id="other", training={"seed": 2})],
        protocol, budget, executor, mode=mode, advisor=advisor, resume=resume)
    return workflow, budget


def test_decision_modes_and_strict_fallback():
    menu = [{"action_id": "run"}]
    def forbidden(*args, **kwargs):
        pytest.fail("fixed/rule must not call LLM")
    for mode in ("fixed", "rule"):
        assert choose_action(menu, [], mode, forbidden)["source"] == mode
    def bad(*args, **kwargs):
        return {"action_id": "delete"}
    assert choose_action(menu, [], "llm", bad)["source"] == "rule_fallback"
    def valid(*args, **kwargs):
        return {"action_id": "run", "evidence_refs": [], "reason": "test", "hypothesis": "test", "stop_condition": "budget"}
    assert choose_action(menu, [], "llm", valid)["action_id"] == choose_action(menu, [], "rule")["action_id"]


def test_checkpoint_replay_then_resume_does_not_retrain(tmp_path):
    executor = Executor(fail=True)
    workflow, budget = make_workflow(tmp_path, executor)
    try:
        state = workflow.run()
        assert executor.calls == ["train_adapt", "replay_evaluation", "train_adapt", "replay_evaluation"]
        assert any(f["issue"] == "checkpoint_evaluation_failure" for f in state["findings"])
    finally:
        budget.close()
    resumed, budget = make_workflow(tmp_path, Executor(), resume=True)
    try:
        resumed.run()
        assert not resumed.executor.calls
        assert budget.snapshot()["training_runs"] == 2
    finally:
        budget.close()


def test_interruption_after_training_replays_checkpoint_and_charges_once(tmp_path):
    workflow, budget = make_workflow(tmp_path, Executor(crash=True))
    with pytest.raises(KeyboardInterrupt):
        workflow.run()
    budget.close()
    resumed, budget = make_workflow(tmp_path, Executor(), resume=True)
    try:
        result = resumed.run()
        assert resumed.executor.calls[0] == "replay_evaluation"
        assert budget.snapshot()["training_runs"] == 2  # one interrupted, one new different plan
        assert budget.snapshot()["cost_may_be_incomplete"]
        assert result["records"][0]["result"]["stage"] == "evaluation"
        journal = json.loads((tmp_path / "workflow.json").read_text())
        assert len(journal["records"]) == 3
    finally:
        budget.close()
