"""Bounded, executable next-Study plans and validation-only diagnostic trials."""

from copy import deepcopy
from dataclasses import replace
from math import ceil

from agent.core.metrics import is_finite_metric

from . import cross_stage
from .campaign import CampaignPolicy
from .records import search_space_from_dict
from .contracts import TrialBudget


def feedback_summary(feedback):
    return {key: feedback.get(key) for key in (
        "boundary_hits", "ranked_trials", "cross_budget_diagnostics", "parameter_observations")}


def record_validation(summary, study, trials):
    diagnostic = study.scheduler_state.get("campaign_validation")
    if not diagnostic:
        return
    summary["campaign_validation"] = deepcopy(diagnostic)
    metric = study.objectives[0].metric
    rows = [{"parameters": t.parameters, "metric": t.metrics.get(metric), "status": t.status}
            for t in trials if t.rung == 0]
    summary["validation_outcome"] = {"observations": rows,
        "status": "completed" if len(rows) == 2 and all(
            row["status"] in {"completed", "promoted"} and is_finite_metric(row["metric"]) for row in rows) else "incomplete",
        "interpretation": "paired configuration evidence at one seed; not statistical significance"}
    if summary["validation_outcome"]["status"] == "completed":
        challenger = next(r["metric"] for r in rows if r["parameters"] == diagnostic["challenger_parameters"])
        anchor = next(r["metric"] for r in rows if r["parameters"] != diagnostic["challenger_parameters"])
        summary["validation_outcome"]["challenger_minus_anchor"] = challenger - anchor


def options(service, study, campaign):
    state = campaign.control_state
    # A diagnostic Study must not turn the subsequent search into a candidate queue.
    if state.get("last_search_experiment_id") and study.scheduler_state.get("campaign_validation"):
        study = service.load_study(state["last_search_experiment_id"])
    remaining = CampaignPolicy.remaining_runs(campaign)
    cap = (
        min(state["per_study_limit"], remaining)
        if remaining is not None
        else state["per_study_limit"]
    )
    probe = bool(
        study.scheduler_state.get("hypothesis_probe_policy")
        or cross_stage.enabled(study)
    )
    sampler = (
        "tpe" if probe else study.candidate_strategy or study.sampler_strategy
    )
    # A finite candidate queue belongs to the old Study, not the new one.
    if sampler == "agent_proposal":
        sampler = (
            "tpe" if "tpe" in service.available_samplers() else "random_search"
        )
    configs = (
        study.sampler_config
        if sampler == (study.candidate_strategy or study.sampler_strategy)
        else {}
    )
    allocations = []
    matched = state.get("matched_study_allocation", False)
    initial_limit = (
        study.max_training_runs
        if study.pruner_strategy == "none"
        else study.initial_trial_count
    )
    for count in ([initial_limit] if matched else range(min(initial_limit, cap), 0, -1)):
        promotions = []
        current = count
        if study.pruner_strategy == "successive_halving":
            for limit in study.promotion_limits:
                current = min(ceil(current / study.reduction_factor), limit)
                promotions.append(current)
        required = count + sum(promotions)
        if promotions and any(
            n < study.min_completed_per_rung for n in [count, *promotions[:-1]]
        ):
            continue
        if required > cap or (
            len(study.budgets) > 1
            and (
                len(promotions) != len(study.budgets) - 1 or not all(promotions)
            )
        ):
            continue
        preview = replace(
            study,
            initial_trial_count=count,
            promotion_limits=promotions,
            max_training_runs=required,
            max_trials=required,
            sampler_strategy=sampler,
            candidate_strategy=sampler,
        )
        if cross_stage.enabled(study):
            try:
                cross_stage.validate_plan(preview)
            except ValueError:
                continue
        allocations.append(
            {
                "max_training_runs": required,
                "initial_trial_count": count,
                "promotion_limits": promotions,
            }
        )
    if not allocations:
        return _extra_plans(service, study, campaign, cap)
    base = {
        **allocations[0],
        "max_training_runs": cap if study.pruner_strategy != "none" else allocations[0]["max_training_runs"],
        "sampler": sampler,
        "sampler_config": configs,
        "search_space": study.search_space.to_dict(),
        "budgets": [b.to_dict() for b in study.budgets],
        "pruner": study.pruner_strategy,
        "reduction_factor": study.reduction_factor,
        "cross_stage_probes": cross_stage.enabled(study),
        "hypothesis_probes": bool(study.scheduler_state.get("hypothesis_probe_policy")),
    }
    proposed = {"continue": base}
    smaller = [
        a
        for a in allocations
        if a["initial_trial_count"] < base["initial_trial_count"]
    ]
    if smaller:
        compact = min(
            smaller,
            key=lambda a: abs(
                a["initial_trial_count"] - ceil(base["initial_trial_count"] / 2)
            ),
        )
        proposed["compact"] = {**base, **compact}
    exploratory = "tpe" if probe else "random_search"
    global_plan = {
        **base,
        "sampler": exploratory,
        "sampler_config": {},
        "search_space": state["original_search_space"],
    }
    if global_plan != base:
        proposed["global_explore"] = global_plan
    focus = study.scheduler_state.get("cross_stage_focus")
    outcome = cross_stage.focus_outcome(
        study, service.list_trials(study.experiment_id)
    )
    if (
        focus
        and outcome
        and outcome["status"] == "evaluated"
        and outcome.get("initial_budget_improvement_over_reference", 0) > 0
    ):
        space = deepcopy(study.search_space.to_dict())
        for parameter in space["parameters"]:
            if parameter["name"] in focus["bounds"]:
                parameter.update(focus["bounds"][parameter["name"]])
        proposed["supported_focus"] = {**base, "search_space": space}
    result = {}
    for name, plan in proposed.items():
        try:
            service.validate_study_plan(
                search_space_from_dict(plan["search_space"]),
                study.objectives,
                [TrialBudget(**b) for b in plan["budgets"]],
                sampler_strategy=plan["sampler"],
                pruner_strategy=study.pruner_strategy,
                sampler_config=plan["sampler_config"],
                reduction_factor=study.reduction_factor,
                max_training_runs=plan["max_training_runs"],
                initial_trial_count=plan["initial_trial_count"],
                promotion_limits=plan["promotion_limits"],
                candidate_batch_size=study.candidate_batch_size,
            )
        except (ValueError, KeyError):
            continue
        result[name] = deepcopy(plan)
    result.update(_extra_plans(service, study, campaign, cap))
    return result


def _extra_plans(service, study, campaign, cap):
    state = campaign.control_state
    result = {}
    for name, template in state.get("next_study_plans", {}).items():
        if template["max_training_runs"] <= cap:
            result[name] = {**deepcopy(template), "search_space": study.search_space.to_dict()}
    used = sum(s["training_runs"] for s in campaign.study_summaries if s.get("campaign_validation"))
    if state.get("validation_max_runs", 0) - used < 2 or cap < 2:
        return result
    # Compare two observed configurations at the frozen final budget. Missing late
    # evidence is the reason to run the experiment, not a reason to reject it.
    trials = service.list_trials(study.experiment_id)
    metric, mode = study.objectives[0].metric, study.objectives[0].mode
    observed = [t for t in trials if t.status in {"completed", "promoted"}
                and is_finite_metric(t.metrics.get(metric))]
    final = [t for t in observed if t.budget.to_dict() == study.budgets[-1].to_dict()]
    if not final:
        return result
    key = lambda t: ((1 if mode == "min" else -1) * t.metrics[metric], t.trial_id)
    anchor = min(final, key=key)
    confirmed = [t.parameters for t in final]
    candidates = sorted([t for t in observed if t.rung == 0 and t.parameters not in confirmed], key=key)
    previously_tested = [s["campaign_validation"].get("challenger_parameters")
                        for s in campaign.study_summaries if s.get("campaign_validation")]
    challenger = next((t for t in candidates if t.parameters not in previously_tested), None)
    if challenger is None:
        return result
    result["validate_pair"] = {
        "sampler": "agent_proposal", "sampler_config": {}, "pruner": "none",
        "reduction_factor": study.reduction_factor,
        "budgets": [study.budgets[-1].to_dict()], "max_training_runs": 2,
        "initial_trial_count": 2, "promotion_limits": [],
        "search_space": state["original_search_space"],
        "candidate_proposals": [{"parameters": t.parameters, "confidence": 1.0,
                                 "role": role, "rationale": "Observed configuration; paired full-budget validation"}
                                for t, role in ((anchor, "anchor"), (challenger, "challenger"))],
        "campaign_validation": {"source_experiment_id": study.experiment_id,
            "anchor_trial_id": anchor.trial_id, "challenger_trial_id": challenger.trial_id,
            "challenger_parameters": challenger.parameters,
            "reason": "missing_final_budget_evidence", "run_cap": 2},
    }
    return result


def context(service, study, campaign, plans, resource_budget):
    from . import campaign_adaptation
    adaptation = campaign_adaptation.evidence(service, study, campaign)
    blocked = campaign_adaptation.screen_plans(plans, adaptation)
    if adaptation is not None:
        for name, plan in list(plans.items()):
            count = len(campaign_adaptation.matching(
                adaptation["observations"], plan["budgets"][0], plan["search_space"]))
            plan["same_budget_observation_count"] = count
            if plan["sampler"] == "gp" and count < max(
                adaptation["policy"]["min_observations"], plan["sampler_config"].get("n_startup_trials", 5)
            ):
                blocked[name] = "insufficient_observations_for_gp"
                del plans[name]
    trials = service.list_trials(study.experiment_id)
    for plan in plans.values():
        estimates = {"gpu_hours": 0.0, "stage_seconds": 0.0}
        complete = True
        for rung, count in enumerate(
            [plan["initial_trial_count"], *plan["promotion_limits"]]
        ):
            samples = [
                cross_stage.observed_cost([t])
                for t in trials
                if t.budget.to_dict() == plan.get("budgets", [b.to_dict() for b in study.budgets])[rung]
                and t.status in {"completed", "promoted"}
            ]
            samples = [s for s in samples if not s["cost_may_be_incomplete"]]
            if not samples:
                complete = False
                continue
            estimates["gpu_hours"] += count * max(
                s["gpu_hours"] for s in samples
            )
            estimates["stage_seconds"] += count * max(
                s["training_seconds"] + s["evaluation_seconds"] for s in samples
            )
        plan["estimated_cost"] = {
            **estimates,
            "complete": complete,
            "method": "same-rung maximum observed cost; not a runtime guarantee",
        }
    screened = {}
    for name, plan in list(plans.items()):
        estimate = plan["estimated_cost"]
        for cost_key, remaining_key in (
            ("gpu_hours", "gpu_hours_remaining"),
            ("stage_seconds", "wall_seconds_remaining"),
        ):
            remaining = (resource_budget or {}).get(remaining_key)
            if (
                estimate["complete"]
                and is_finite_metric(remaining)
                and estimate[cost_key] > remaining
            ):
                screened[name] = {
                    "reason": "estimated_complete_bracket_exceeds_remaining_budget",
                    "estimated_cost": estimate,
                }
                del plans[name]
                break
    summaries = campaign.study_summaries
    return {
        "objective": campaign.objective.to_dict(),
        "best_value": campaign.best_value,
        "metric_units": study.history_context.get("metric_units", {}),
        "remaining_training_runs": CampaignPolicy.remaining_runs(campaign),
        "resource_budget": resource_budget or {},
        "plans": plans,
        "budget_screened_plans": screened,
        "stop_allowed": not campaign.control_state.get("matched_study_allocation") and len(summaries) >= 2 and not summaries[-1]["improved"],
        **({"search_design": "Matched brackets. Start broad, use repeated low- and full-budget evidence to focus later Studies on promising regions, and revisit wider ranges when evidence conflicts. Explain keeping or changing the domain."}
           if campaign.control_state.get("matched_study_allocation") else {}),
        "studies": [
            {
                key: item.get(key)
                for key in (
                    "study_id",
                    "best_value",
                    "improvement",
                    "improved",
                    "training_runs",
                    "resource_summary",
                    "learning_summary",
                    "campaign_validation",
                    "validation_outcome",
                    "feedback_summary",
                    "adaptation_outcome",
                )
            }
            for item in summaries
        ],
        "confirmation_budget": study.budgets[-1].to_dict(),
        "validation_max_runs": campaign.control_state.get("validation_max_runs", 0),
        "validation_runs_used": sum(s["training_runs"] for s in summaries if s.get("campaign_validation")),
        "adaptation": adaptation,
        "adaptation_screened_plans": blocked,
    }


def validate_response(value, evidence):
    required = {"plan_id", "evidence_study_ids", "reason"}
    allowed_fields = required | ({"adaptation"} if evidence.get("adaptation") is not None else set())
    if not isinstance(value, dict) or not required <= set(value) or set(value) - allowed_fields:
        raise ValueError(
            "return plan_id, evidence_study_ids and reason; adaptation is optional only when enabled"
        )
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("reason must be a nonempty string")
    allowed = set(evidence["plans"]) | (
        {"stop"} if evidence["stop_allowed"] else set()
    )
    if not isinstance(value["plan_id"], str) or value["plan_id"] not in allowed:
        raise ValueError("plan_id is not an allowed decision")
    ids = value["evidence_study_ids"]
    known = {s["study_id"] for s in evidence["studies"]}
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(s, str) for s in ids)
        or not set(ids) <= known
        or evidence["studies"][-1]["study_id"] not in ids
    ):
        raise ValueError(
            "cite observed Study IDs including the most recent Study"
        )
    resolve_response(value, evidence)


def resolve_response(value, evidence):
    from .campaign_adaptation import resolve
    plan = resolve(value, evidence)
    if plan is not None:
        from .service import HPOService
        from .contracts import Objective
        HPOService.validate_study_plan(search_space_from_dict(plan["search_space"]),
            [Objective(**evidence["objective"])], [TrialBudget(**b) for b in plan["budgets"]],
            sampler_strategy=plan["sampler"], pruner_strategy=plan["pruner"],
            sampler_config=plan["sampler_config"], reduction_factor=plan["reduction_factor"],
            max_training_runs=plan["max_training_runs"], initial_trial_count=plan["initial_trial_count"],
            promotion_limits=plan["promotion_limits"], candidate_batch_size=plan.get("candidate_batch_size", 1))
    return plan


def rule_response(evidence):
    from .campaign_adaptation import recommend
    choice = rule_choice(evidence) if evidence["plans"] else "stop"
    return recommend(evidence, choice)


def rule_choice(evidence):
    plans = evidence["plans"]
    latest = evidence["studies"][-1]
    outcome = latest.get("validation_outcome") or {}
    delta = outcome.get("challenger_minus_anchor")
    if is_finite_metric(delta) and delta * (1 if evidence["objective"]["mode"] == "min" else -1) < 0:
        # A previously unconfirmed candidate beat the anchor: spend more on the
        # early screen, when the predeclared menu contains an affordable option.
        current = plans.get("continue", {}).get("budgets", [{}])[0].get("epochs", 0)
        later = [name for name, p in plans.items() if name.startswith("plan_")
                 and p["pruner"] == "successive_halving" and p["budgets"][0]["epochs"] > current]
        if later:
            return min(later, key=lambda name: plans[name]["max_training_runs"])
    if (latest.get("feedback_summary") or {}).get("boundary_hits") and "global_explore" in plans:
        return "global_explore"
    if not latest["improved"] and "validate_pair" in plans:
        return "validate_pair"
    if not latest["improved"] and "compact" in plans:
        return "compact"
    # Resource screening has already removed unaffordable complete brackets.
    return next(
        (name for name in ("continue", "compact") if name in plans),
        next(iter(plans)),
    )
