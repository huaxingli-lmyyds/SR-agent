"""Evidence-driven domain and sampler changes at durable Campaign boundaries."""
from copy import deepcopy
import json
import math

from agent.core.metrics import is_finite_metric
from .campaign_protocol import within_envelope
from .history import budget_key


PROFILES = {
    "random": {"sampler": "random_search", "sampler_config": {}},
    "tpe": {"sampler": "tpe", "sampler_config": {"n_startup_trials": 5, "multivariate": False}},
    "tpe_multivariate": {"sampler": "tpe", "sampler_config": {"n_startup_trials": 5, "multivariate": True}},
    "gp": {"sampler": "gp", "sampler_config": {"n_startup_trials": 5}},
    "local": {"sampler": "adaptive_search", "sampler_config": {}},
}
DEFAULTS = {"min_observations": 5, "cooldown_studies": 1, "max_changed_parameters": 2,
            "min_width_fraction": 0.15, "max_width_factor": 2.0,
            "sampler_profiles": ["random", "tpe", "tpe_multivariate", "gp", "local"]}


def configure(value, service):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("campaign_adaptation must contain only supported policy fields")
    policy = {**deepcopy(DEFAULTS), **deepcopy(value)}
    for name in ("min_observations", "max_changed_parameters", "cooldown_studies"):
        if type(policy[name]) is not int or policy[name] < (0 if name == "cooldown_studies" else 1):
            raise ValueError(f"campaign_adaptation.{name} has an invalid count")
    for name, low, high in (("min_width_fraction", 0, 1), ("max_width_factor", 1, 4)):
        if not is_finite_metric(policy[name]) or not low < policy[name] <= high:
            raise ValueError(f"campaign_adaptation.{name} must be in ({low}, {high}]")
    profiles = policy["sampler_profiles"]
    if not isinstance(profiles, list) or not profiles or any(not isinstance(p, str) or p not in PROFILES for p in profiles) or len(set(profiles)) != len(profiles):
        raise ValueError("campaign_adaptation.sampler_profiles must name unique supported profiles")
    # Missing optional dependencies are reported, not silently replaced by TPE.
    policy["unavailable_profiles"] = [p for p in profiles if PROFILES[p]["sampler"] not in service.available_samplers()]
    return policy


def _coordinate(parameter, value):
    return math.log(value) if parameter.get("scale", "linear") == "log" else value


def _inside(parameters, space):
    for p in space["parameters"]:
        if any(parameters.get(k) != v for k, v in (p.get("condition") or {}).items()):
            continue
        value = parameters.get(p["name"])
        if p["parameter_type"] == "categorical":
            if not any(type(value) is type(c) and value == c for c in p["choices"]):
                return False
        elif not is_finite_metric(value) or not p["low"] <= value <= p["high"]:
            return False
    return True


def matching(observations, budget, space):
    unique = {}
    for row in observations:
        if budget_key(row["budget"]) == budget_key(budget) and _inside(row["parameters"], space):
            unique[json.dumps(row["parameters"], sort_keys=True)] = row
    return list(unique.values())


def evidence(service, study, campaign):
    policy = campaign.control_state.get("adaptation_policy")
    if policy is None:
        return None
    if study.scheduler_state.get("campaign_validation"):
        study = service.load_study(campaign.control_state["last_search_experiment_id"])
    observations = []
    for summary in campaign.study_summaries:
        for trial in service.list_trials(summary["experiment_id"]):
            if trial.status in {"completed", "promoted"} and is_finite_metric(trial.metrics.get(campaign.objective.metric)):
                observations.append({"trial_id": trial.trial_id, "study_id": summary["study_id"],
                    "parameters": trial.parameters, "budget": trial.budget.to_dict(),
                    "metric": trial.metrics[campaign.objective.metric]})
    space = study.search_space.to_dict()
    rows = matching(observations, study.budgets[0].to_dict(), space)
    rows.sort(key=lambda r: (1 if campaign.objective.mode == "min" else -1) * r["metric"])
    top = rows[:max(1, math.ceil(len(rows) / 4))]
    boundary = []
    for p in space["parameters"]:
        if p["parameter_type"] == "categorical" or p["low"] == p["high"]:
            continue
        low, high = (_coordinate(p, p[k]) for k in ("low", "high"))
        positions = [(_coordinate(p, r["parameters"][p["name"]]) - low) / (high - low)
                     for r in top if p["name"] in r["parameters"]]
        for edge, count in (("low", sum(v <= .1 for v in positions)), ("high", sum(v >= .9 for v in positions))):
            if count:
                boundary.append({"parameter": p["name"], "edge": edge, "top_hits": count, "top_count": len(positions)})
    searches = [s for s in campaign.study_summaries if not s.get("campaign_validation")]
    last_change = next((i for i in range(len(searches) - 1, -1, -1) if searches[i].get("adaptation_outcome")), None)
    elapsed = len(searches) - last_change - 1 if last_change is not None else None
    eligible = len(rows) >= policy["min_observations"] and (elapsed is None or elapsed >= policy["cooldown_studies"])
    return {"policy": policy, "eligible": eligible,
        "reason": "insufficient_same_budget_observations" if len(rows) < policy["min_observations"] else
                  "cooldown" if not eligible else "ready",
        "current_space": space, "allowed_space": campaign.control_state["original_search_space"],
        "current_sampler": study.candidate_strategy or study.sampler_strategy,
        "current_sampler_config": study.sampler_config,
        "current_budget": study.budgets[0].to_dict(), "observations": observations,
        "observation_count": len(rows), "top_trials": top,
        "completed_search_studies_since_change": elapsed,
        "signals": {"boundary_pressure": boundary,
            "plateau": len(searches) >= 2 and not any(s["improved"] for s in searches[-2:]),
            "latest_resources": campaign.study_summaries[-1].get("resource_summary", {}),
            "latest_feedback": campaign.study_summaries[-1].get("feedback_summary", {})},
        "profiles": {p: deepcopy(PROFILES[p]) for p in policy["sampler_profiles"] if p not in policy["unavailable_profiles"]}}


def _changed(plan, info):
    from .service import HPOService
    return (plan["search_space"] != info["current_space"] or plan["sampler"] != info["current_sampler"]
            or HPOService.validate_sampler_config(plan["sampler"], plan["sampler_config"]) !=
               HPOService.validate_sampler_config(info["current_sampler"], info["current_sampler_config"]))


def screen_plans(plans, info):
    """Cooldown also covers predefined global exploration; it cannot be bypassed."""
    if info is None or info["eligible"]:
        return {}
    blocked = {}
    for name, plan in list(plans.items()):
        if not plan.get("campaign_validation") and _changed(plan, info):
            blocked[name] = info["reason"]
            del plans[name]
    return blocked


def _edit_space(base, edits, info):
    if not isinstance(edits, dict) or len(edits) > info["policy"]["max_changed_parameters"]:
        raise ValueError("space_changes exceeds the parameter-change limit")
    result = deepcopy(base)
    current = {p["name"]: p for p in info["current_space"]["parameters"]}
    outer = {p["name"]: p for p in info["allowed_space"]["parameters"]}
    if set(edits) - set(current):
        raise ValueError("space_changes contains an undeclared parameter")
    for p in result["parameters"]:
        name = p["name"]
        if name not in edits:
            continue
        value, old = edits[name], current[name]
        fields = {"choices"} if p["parameter_type"] == "categorical" else {"low", "high"}
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError(f"space_changes.{name} must contain exactly {sorted(fields)}")
        p.update(deepcopy(value))
        if p["parameter_type"] == "categorical":
            if not isinstance(p["choices"], list) or not p["choices"] or len({json.dumps(c) for c in p["choices"]}) != len(p["choices"]):
                raise ValueError("categorical choices must be nonempty and unique")
            continue
        if any(not is_finite_metric(p[k]) for k in fields) or p["low"] >= p["high"]:
            raise ValueError("numeric bounds must be finite and increasing")
        if p["parameter_type"] == "int" and any(type(p[k]) is not int for k in fields):
            raise ValueError("integer bounds must remain integers")
        if p.get("scale") == "log" and p["low"] <= 0:
            raise ValueError("log bounds must be positive")
        width = _coordinate(p, p["high"]) - _coordinate(p, p["low"])
        prior = _coordinate(old, old["high"]) - _coordinate(old, old["low"])
        full = _coordinate(p, outer[name]["high"]) - _coordinate(p, outer[name]["low"])
        factor = info["policy"]["max_width_factor"]
        if width < max(full * info["policy"]["min_width_fraction"], prior / factor) - 1e-12 or width > prior * factor + 1e-12:
            raise ValueError("space change exceeds width limits in the declared sampling scale")
    if not within_envelope(result, info["allowed_space"]):
        raise ValueError("adapted space exceeds the frozen allowed domain")
    return result


def resolve(value, context):
    """Return a new executable plan; never mutate the persisted consultation evidence."""
    if value["plan_id"] == "stop":
        if value.get("adaptation") is not None:
            raise ValueError("stop cannot include adaptation")
        return None
    plan = deepcopy(context["plans"][value["plan_id"]])
    info, change = context.get("adaptation"), value.get("adaptation")
    if change is not None:
        required = {"sampler_profile", "space_changes", "evidence_trial_ids", "hypothesis", "expected_effect"}
        if info is None or not info["eligible"] or plan.get("campaign_validation"):
            raise ValueError("adaptation is unavailable for this boundary or validation plan")
        if not isinstance(change, dict) or set(change) != required:
            raise ValueError("adaptation must contain exactly the declared schema fields")
        for field in ("hypothesis", "expected_effect"):
            if not isinstance(change[field], str) or not change[field].strip():
                raise ValueError(f"adaptation.{field} must be nonempty")
        ids = change["evidence_trial_ids"]
        known = {r["trial_id"] for r in info["observations"]}
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in known for i in ids):
            raise ValueError("adaptation must cite observed trial IDs")
        plan["search_space"] = _edit_space(plan["search_space"], change["space_changes"], info)
        profile = change["sampler_profile"]
        if profile is not None:
            if not isinstance(profile, str) or profile not in info["profiles"]:
                raise ValueError("unknown or unavailable sampler_profile")
            plan.update(deepcopy(info["profiles"][profile]))
        if not _changed(plan, info):
            raise ValueError("adaptation must change the domain or sampler")
    if info is not None and not plan.get("campaign_validation"):
        if _changed(plan, info) and not info["eligible"]:
            raise ValueError("adaptation observation window or cooldown is not satisfied")
        if plan["sampler"] == "gp":
            available = matching(info["observations"], plan["budgets"][0], plan["search_space"])
            if len(available) < max(info["policy"]["min_observations"], plan["sampler_config"].get("n_startup_trials", 5)):
                raise ValueError("GP needs enough distinct same-budget observations inside the target domain")
            plan["candidate_batch_size"] = 1  # GPSampler has no constant-liar batch interface.
        if _changed(plan, info):
            plan["campaign_adaptation"] = {"source_best_value": context["best_value"],
                "previous_space": info["current_space"], "previous_sampler": info["current_sampler"],
                "previous_sampler_config": info["current_sampler_config"],
                "decision": deepcopy(change), "reason": value["reason"]}
            # Dedicated within-Study probe policies assume the original TPE plan.
            plan.update(cross_stage_probes=False, hypothesis_probes=False)
            if plan["search_space"] != info["current_space"] and "estimated_cost" in plan:
                plan["estimated_cost"].update(complete=False,
                    method="base-plan observed cost only; changed domain can change actual runtime")
    return plan


def recommend(context, plan_id):
    """The rule comparator has the same domain and sampler authority as the LLM."""
    response = {"plan_id": plan_id, "evidence_study_ids": [context["studies"][-1]["study_id"]],
                "reason": "deterministic Campaign feedback policy"}
    info = context.get("adaptation")
    if info is None or not info["eligible"] or plan_id == "stop" or context["plans"][plan_id].get("campaign_validation"):
        return response
    # Use the current-domain allocation when constructing coordinate edits.
    if "continue" in context["plans"] and info["signals"]["boundary_pressure"]:
        response["plan_id"] = "continue"
    edits = {}
    current = {p["name"]: p for p in info["current_space"]["parameters"]}
    outer = {p["name"]: p for p in info["allowed_space"]["parameters"]}
    for hit in info["signals"]["boundary_pressure"]:
        name = hit["parameter"]
        if name in edits or len(edits) >= info["policy"]["max_changed_parameters"]:
            continue
        p, bound = current[name], outer[name]
        low, high = (_coordinate(p, p[k]) for k in ("low", "high"))
        growth = (high - low) * min(.5, info["policy"]["max_width_factor"] - 1)
        low = max(_coordinate(p, bound["low"]), low - growth) if hit["edge"] == "low" else low
        high = min(_coordinate(p, bound["high"]), high + growth) if hit["edge"] == "high" else high
        values = {"low": math.exp(low) if p.get("scale") == "log" else low,
                  "high": math.exp(high) if p.get("scale") == "log" else high}
        values = {k: max(bound["low"], min(bound["high"], int(round(v)) if p["parameter_type"] == "int" else v)) for k, v in values.items()}
        if any(not math.isclose(values[k], p[k], rel_tol=1e-10, abs_tol=1e-15) for k in values):
            edits[name] = values
    profile = None
    if not edits and info["signals"]["plateau"]:
        profile = "gp" if info["current_sampler"] != "gp" and "gp" in info["profiles"] else "random"
    elif not edits and info["current_sampler"] == "tpe" and not info["current_sampler_config"].get("multivariate"):
        profile = "tpe_multivariate"
    if edits or profile in info["profiles"]:
        response["adaptation"] = {"sampler_profile": profile, "space_changes": edits,
            "evidence_trial_ids": [r["trial_id"] for r in info["top_trials"]],
            "hypothesis": "boundary concentration or stalled search warrants a different next search",
            "expected_effect": "improve the next Study's frozen-budget validation metric"}
        try:
            resolve(response, context)
        except (ValueError, KeyError, TypeError):
            response.pop("adaptation")
    return response


def record_outcome(summary, study, trials):
    change = study.scheduler_state.get("campaign_adaptation")
    if not change:
        return
    sign = 1 if study.objectives[0].mode == "min" else -1
    before, after = change.get("source_best_value"), summary.get("best_value")
    summary["adaptation_outcome"] = {"change": deepcopy(change),
        "actual_space": study.search_space.to_dict(), "actual_sampler": study.candidate_strategy or study.sampler_strategy,
        "actual_sampler_config": study.sampler_config, "training_runs": summary["training_runs"],
        "confirmed_improvement": sign * (before - after) if is_finite_metric(before) and is_finite_metric(after) else None,
        "trial_ids": [t.trial_id for t in trials], "interpretation": "observed Study outcome; not a causal or significance claim"}
