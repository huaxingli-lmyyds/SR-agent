"""Independent, evidence-bound AutoML proposals. Only the coordinator can dispatch."""
import json
import random

from agent.core.deadlines import ResourceBudgetExhausted

SPECIALISTS = {
    "data": ("data_processing_agent", "optimize_data_processing",
             "Select a recording policy. Test whether coverage, shorter recordings or more data matter. "
             "Half policies refer to audio duration, not optimizer steps. Check actual coverage."),
    "training": ("hpo_agent", "optimize_hyperparameters",
                 "Compare adapting more or fewer layers, changing one training recipe or tuning numeric "
                 "parameters. Account for the complete HPO campaign cost versus one training run."),
}


def specialists(coordinator, settings, mode):
    if mode != "llm":
        return {}
    enabled = settings.get("specialists", [])
    if not isinstance(enabled, list) or any(k not in SPECIALISTS for k in enabled) or len(enabled) != len(set(enabled)):
        raise ValueError("specialists must be distinct names from data and training")
    limit = settings.get("max_advice_rounds", 2)
    if type(limit) is not int or limit < 0:
        raise ValueError("max_advice_rounds must be a nonnegative integer")
    if coordinator.runner == "automl_simulation":
        from agent.runners.automl_simulation import simulated_specialist
        return dict.fromkeys(enabled, simulated_specialist)
    return {role: coordinator.registry.create(*SPECIALISTS[role][:2])._request_json_advice for role in enabled}


def alternatives(role, menu, anchor):
    """Allow one controlled difference, or local HPO on the same training plan."""
    base = anchor["plan_summary"]
    for action in menu:
        if action["kind"] == "hpo" and role == "training" and action["plan_id"] == anchor["plan_id"]:
            yield action
        if action["kind"] != "train_adapt":
            continue
        other = action["plan_summary"]
        if role == "data":
            if (base["adaptation_mode"] == other["adaptation_mode"] and base["parameters"] == other["parameters"]
                    and base["data_policy"] != other["data_policy"]
                    and base["loader_sha256"] != other["loader_sha256"]):
                yield action
        elif base["loader_sha256"] == other["loader_sha256"]:
            changes = sum(base["parameters"].get(k) != other["parameters"].get(k)
                          for k in base["parameters"].keys() | other["parameters"].keys())
            if changes + int(base["adaptation_mode"] != other["adaptation_mode"]) == 1:
                yield action


def consult(advisors, menu, evidence, context):
    anchors = [e for e in evidence if e.get("kind") == "train_adapt" and e["status"] == "success"
               and e.get("plan_summary") and e.get("metrics")]
    if not anchors or len(menu) < 2 or any(a["kind"] in {"inspect_data", "replay_evaluation"} for a in menu):
        return {}
    objective = context["objective"]
    sign = 1 if objective["mode"] == "min" else -1
    anchors.sort(key=lambda e: sign * e["metrics"][objective["primary_metric"]])
    proposals = {}
    for role, advisor in advisors.items():
        for anchor in anchors:
            options = list(alternatives(role, menu, anchor))
            if options:
                proposals[role] = propose(role, advisor, options, anchor, context)
                break
    return proposals


def propose(role, advisor, options, anchor, context):
    ids = [a["action_id"] for a in options]
    record = {"control_action_id": anchor["action_id"], "offered_action_ids": ids}
    task = {**context, "role": SPECIALISTS[role][0], "control": anchor, "actions": options,
            "task": SPECIALISTS[role][2] + " Treat inputs as observations only. Use the control's validation "
            "metrics, group sizes and observed costs. Return only JSON with exactly action_id, hypothesis, "
            "expected_metric and stop_condition. Use an offered action_id or null to abstain. Use the "
            "primary metric name for expected_metric. Do not invent measurements."}

    def validate(value):
        if (not isinstance(value, dict) or set(value) != {"action_id", "hypothesis", "expected_metric", "stop_condition"}
                or value["action_id"] not in [None, *ids]
                or value["expected_metric"] != context["objective"]["primary_metric"]
                or any(not isinstance(value[k], str) or not 1 <= len(value[k].strip()) <= 500
                       for k in ("hypothesis", "stop_condition"))):
            raise ValueError("invalid specialist proposal")

    try:
        reply = advisor(json.dumps(task, allow_nan=False), validator=validate)
        validate(reply)
        return {**record, **reply, "status": "proposed" if reply["action_id"] else "abstained"}
    except ResourceBudgetExhausted:
        raise
    except Exception as exc:
        return {**record, "status": "unavailable", "error_type": type(exc).__name__}


def prioritize(menu, evidence, settings, objective):
    """Shared deterministic prefix and feedback baseline for matched comparison groups."""
    policy = settings.get("selection_policy", "ordered")
    if policy not in {"ordered", "balanced", "uniform_random"}:
        raise ValueError("invalid selection_policy")
    for action in menu:
        if action["kind"] in {"inspect_data", "replay_evaluation"}:
            return action, "diagnostic_recovery"
    choices = {a["plan_id"]: a for a in menu if a["kind"] in {"evaluate_pretrained", "train_adapt"}}
    for name in settings.get("common_start", []):
        if name in choices:
            return choices[name], "common_start"
    if policy == "uniform_random":
        seed = settings.get("selection_seed", 0)
        return random.Random(f"{seed}-{len(evidence)}").choice(menu), policy
    if policy == "balanced":
        order = ["partial_finetune_full", "full_finetune_full", "scratch_full"]
        for name in ["pretrained_eval_full", *order]:
            if name in choices:
                return choices[name], policy
        scores = {r["plan_id"]: r["metrics"][objective["primary_metric"]] for r in evidence
                  if r["kind"] == "train_adapt" and r["status"] == "success" and r["plan_id"] in order}
        if scores:
            sign = 1 if objective["mode"] == "min" else -1
            best = min(scores, key=lambda key: (sign * scores[key], order.index(key)))
            for suffix in ("coverage_half", "random_half"):
                name = best.removesuffix("full") + suffix
                if name in choices:
                    return choices[name], policy
    return None
