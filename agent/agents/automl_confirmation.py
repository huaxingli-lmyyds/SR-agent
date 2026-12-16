"""Cross-plan confirmation uses common validation semantics, then locks delivery."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from statistics import mean, stdev

from agent.core.experiment_plan import file_fingerprint, fingerprint
from agent.tasks.speaker_verification import SpeakerVerificationTaskAdapter
from agent.utils.atomic_json import write_json_atomic


def comparable_candidates(workflow):
    protocol = workflow.protocol
    candidates = {}
    actions = {r["action"]["action_id"]: r["action"] for r in workflow.state["records"]}
    adapter = SpeakerVerificationTaskAdapter(primary_metric=protocol.primary_metric)
    for record in workflow.state["records"]:
        result = record.get("result", {})
        if record["action"].get("phase", "search") != "search" or result.get("status") != "success":
            continue
        if result.get("protocol_signature") != protocol.signature or not result.get("artifact"):
            continue
        adapter.validate_metrics(result["metrics"])
        plan = workflow.plans[record["action"]["plan_id"]]
        key = fingerprint({"plan": plan.execution_fingerprint, "parameters": result.get("best_parameters")})
        action = record["action"]
        if action["kind"] == "replay_evaluation":
            action = actions[action["parent_action_id"]]
        seed = action.get("seed", plan.training.get("parameters", {}).get("seed"))
        candidates.setdefault(key, {}).setdefault(seed, record)
    sign = 1 if protocol.metric_mode == "min" else -1
    ranked = []
    for observations in candidates.values():
        representative = next(iter(observations.values()))
        score = mean(r["result"]["metrics"][protocol.primary_metric] for r in observations.values())
        ranked.append((sign * score, representative))
    ranked.sort(key=lambda item: (item[0], item[1]["result"]["cost"].get("gpu_seconds", 0),
                                  item[1]["action"]["action_id"]))
    return [record for _, record in ranked]


def _execute(workflow, action, plan):
    existing = next((r for r in workflow.state["records"] if r["action"]["action_id"] == action["action_id"]), None)
    if existing is not None and existing["status"] != "planned":
        return existing
    action["budget"] = workflow.executor.estimate(action, plan)
    record = existing or {"action": action, "status": "planned", "decision": {"source": "frozen_confirmation_protocol"},
              "execution_fingerprint": plan.execution_fingerprint}
    if existing is None:
        workflow.state["records"].append(record)
    workflow._save()
    original = workflow.plans[plan.plan_id]
    workflow.plans[plan.plan_id] = plan
    try:
        workflow.current = record
        workflow._dispatch({})
    finally:
        workflow.plans[plan.plan_id] = original
    return record


def confirm_and_deliver(workflow):
    protocol = workflow.protocol
    path = workflow.root / "confirmation.json"
    if path.exists():
        confirmation = json.loads(path.read_text(encoding="utf-8"))
    else:
        chosen = comparable_candidates(workflow)[:protocol.confirmation.get("top_k", 1)]
        confirmation = {"status": "running", "protocol_signature": protocol.signature,
                        "candidate_actions": [r["action"]["action_id"] for r in chosen], "candidates": []}
        write_json_atomic(path, confirmation, allow_nan=False)
    if confirmation["protocol_signature"] != protocol.signature:
        raise ValueError("confirmation protocol changed")
    if confirmation["status"] in {"complete", "incomplete", "no_candidate"}:
        if confirmation["status"] == "complete":
            delivery_path = workflow.root / "delivery.json"
            if not delivery_path.exists() or fingerprint(json.loads(delivery_path.read_text(encoding="utf-8"))) != fingerprint(confirmation["delivery"]):
                raise ValueError("delivery lock changed or disappeared")
            for file in confirmation["delivery"]["artifact"].get("files", {}).values():
                if file_fingerprint(file["path"]) != file["sha256"]:
                    raise ValueError("locked model artifact changed")
        return confirmation
    summaries = []
    for index, source_id in enumerate(confirmation["candidate_actions"]):
        source = next(r for r in workflow.state["records"] if r["action"]["action_id"] == source_id)
        plan = workflow.plans[source["action"]["plan_id"]]
        if source["result"].get("best_parameters"):
            settings = deepcopy(plan.training)
            settings["parameters"].update(source["result"]["best_parameters"])
            plan = replace(plan, training=settings)
        pretrained = plan.adaptation_mode == "pretrained_eval"
        seeds = [None] if pretrained else protocol.confirmation["seeds"]
        search_seed = plan.training.get("parameters", {}).get("seed")
        if not pretrained and search_seed in seeds:
            raise ValueError("confirmation seeds must be independent of the selected search seed")
        records = []
        for seed in seeds:
            action = {"action_id": f"confirm_{index}_{seed if seed is not None else 'fixed'}", "plan_id": plan.plan_id,
                      "parent_action_id": source_id, "phase": "confirmation",
                      "kind": "confirm_pretrained" if pretrained else "confirm_train"}
            if seed is not None:
                action["seed"] = seed
            record = _execute(workflow, action, plan)
            result = record.get("result", {})
            if (result.get("status") == "failed" and result.get("stage") == "evaluation" and result.get("artifact")
                    and workflow.diagnostics):
                record = _execute(workflow, {"action_id": action["action_id"] + "_replay", "kind": "replay_evaluation",
                    "plan_id": plan.plan_id, "parent_action_id": action["action_id"], "phase": "confirmation"}, plan)
            records.append(record)
            if record["status"] == "budget_exhausted":
                break
        successful = [r for r in records if r.get("result", {}).get("status") == "success"]
        complete = len(successful) == len(seeds)
        measurements = {key: [r["result"]["metrics"][key] for r in successful
                              if r["result"]["metrics"].get(key) is not None] for key in ("eer", "min_dcf")}
        summaries.append({"source_action_id": source_id, "plan_id": plan.plan_id, "plan": plan.to_dict(),
            "status": "complete" if complete else "incomplete", "expected_evaluations": len(seeds),
            "successful_evaluations": len(successful), "independent_training_seeds": [] if pretrained else seeds,
            "statistical_sample_count": 0 if pretrained else len(successful),
            "metrics": {key: {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None}
                        for key, values in measurements.items() if values},
            "delivery_action_id": successful[0]["action"]["action_id"] if complete else None,
            "note": "fixed pretrained artifact; repetitions are not independent training samples" if pretrained
                    else "deliver the first predeclared confirmation seed; do not cherry-pick the best seed"})
        confirmation["candidates"] = summaries
        write_json_atomic(path, confirmation, allow_nan=False)
    complete = [c for c in summaries if c["status"] == "complete"]
    if not complete:
        confirmation["status"] = "incomplete" if summaries else "no_candidate"
        write_json_atomic(path, confirmation, allow_nan=False)
        return confirmation
    sign = 1 if protocol.metric_mode == "min" else -1
    winner = min(complete, key=lambda c: (sign * c["metrics"][protocol.primary_metric]["mean"], c["plan_id"]))
    selected = next(r for r in workflow.state["records"] if r["action"]["action_id"] == winner["delivery_action_id"])
    artifact = selected["result"]["artifact"]
    for file in artifact.get("files", {}).values():
        if file_fingerprint(file["path"]) != file["sha256"]:
            raise ValueError("confirmed model artifact changed before delivery lock")
    delivery = {"schema_version": 1, "status": "locked", "protocol_signature": protocol.signature,
                "plan": winner["plan"], "artifact": artifact, "confirmation_metrics": winner["metrics"],
                "delivery_action_id": winner["delivery_action_id"], "test_feedback_allowed": False}
    write_json_atomic(workflow.root / "delivery.json", delivery, allow_nan=False)
    confirmation.update(status="complete", winner_plan_id=winner["plan_id"], delivery=delivery)
    write_json_atomic(path, confirmation, allow_nan=False)
    return confirmation


def evaluate_locked_test(workflow, confirmation):
    if confirmation.get("status") != "complete":
        return {"status": "not_run", "reason": "confirmation_incomplete"}
    delivery = confirmation["delivery"]
    if not workflow.protocol.confirmation.get("evaluate_test", False):
        return {"status": "not_run", "reason": "final_test_not_requested"}
    plan = workflow.plans[delivery["plan"]["plan_id"]]
    record = _execute(workflow, {"action_id": "final_test", "kind": "final_test", "phase": "test",
        "plan_id": plan.plan_id, "parent_action_id": delivery["delivery_action_id"]}, plan)
    return {"status": record["status"], "result": record.get("result"),
            "test_pairs_sha256": file_fingerprint(workflow.executor.prepared["root"] + "/final_test_pairs.txt"),
            "feeds_controller": False}
