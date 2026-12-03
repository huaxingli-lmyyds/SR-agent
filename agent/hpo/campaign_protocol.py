"""Frozen domains and user-declared Campaign actions shared by all controllers."""
from copy import deepcopy
import math

from .contracts import TrialBudget
from .records import search_space_from_dict


def within_envelope(proposed: dict, envelope: dict) -> bool:
    """Allow narrowing/re-expansion within the original domain, never new domains."""
    try:
        original = {p["name"]: p for p in envelope["parameters"]}
        params = proposed["parameters"]
        if len(params) != len(original) or {p["name"] for p in params} != set(
            original
        ):
            return False
        if proposed.get("constraints", []) != envelope.get("constraints", []):
            return False
        for p in params:
            base = original[p["name"]]
            if any(
                p.get(k, default) != base.get(k, default)
                for k, default in (
                    ("parameter_type", None),
                    ("scale", "linear"),
                    ("condition", {}),
                )
            ):
                return False
            if base["parameter_type"] == "categorical":
                if not p.get("choices") or any(
                    not any(
                        type(v) is type(b) and v == b for b in base["choices"]
                    )
                    for v in p["choices"]
                ):
                    return False
            else:
                low, high = p["low"], p["high"]
                if any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(v)
                    for v in (low, high)
                ):
                    return False
                if not base["low"] <= low <= high <= base["high"]:
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def configure(service, campaign, context, search_space, objectives, budgets, batch_size):
    """Validate the entire menu before spending any training budget."""
    state = campaign.control_state
    matched = context.get("matched_study_allocation", False)
    if type(matched) is not bool or (matched and (
        context.get("next_study_plans") or context.get("validation_max_runs")
    )):
        raise ValueError("matched_study_allocation requires a fixed Study bracket")
    if matched:
        state["matched_study_allocation"] = True
    from .campaign_adaptation import configure as configure_adaptation
    state["adaptation_policy"] = configure_adaptation(context.get("campaign_adaptation"), service)
    if state["adaptation_policy"] is not None and (context.get("cross_stage_probes") or context.get("hypothesis_probes")):
        raise ValueError("campaign_adaptation uses boundary decisions; disable dedicated within-Study probes")
    envelope = search_space_from_dict(context.get("allowed_search_space") or search_space.to_dict())
    if not within_envelope(search_space.to_dict(), envelope.to_dict()):
        raise ValueError("initial search_space must be inside allowed_search_space")
    service.validate_study_plan(envelope, objectives, [budgets[-1]],
                               sampler_strategy="random_search", pruner_strategy="none")
    state["original_search_space"] = envelope.to_dict()
    limit = context.get("validation_max_runs", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("validation_max_runs must be a nonnegative integer")
    if limit and limit < 2:
        raise ValueError("paired validation requires at least two runs")
    state["validation_max_runs"] = limit
    templates = context.get("next_study_plans") or {}
    if not isinstance(templates, dict):
        raise ValueError("next_study_plans must be a mapping")
    plans = {}
    allowed = {"budgets", "pruner", "sampler", "sampler_config", "initial_trial_count",
               "promotion_limits", "reduction_factor"}
    for name, raw in templates.items():
        if not isinstance(name, str) or not name.startswith("plan_") or not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError("next_study_plans require plan_ names and supported plan fields")
        trial_budgets = [TrialBudget(**b) for b in raw["budgets"]]
        if not trial_budgets or trial_budgets[-1].to_dict() != budgets[-1].to_dict():
            raise ValueError("next Study must preserve the frozen final confirmation budget")
        count, promotions = raw["initial_trial_count"], raw.get("promotion_limits", [])
        if type(count) is not int or count <= 0 or any(type(n) is not int or n <= 0 for n in promotions):
            raise ValueError("plan allocations must be positive integers")
        reduction = raw.get("reduction_factor", 3)
        if type(reduction) is not int or reduction < 2:
            raise ValueError("plan reduction_factor must be an integer >= 2")
        if len(promotions) != len(trial_budgets) - 1:
            raise ValueError("plan requires one explicit promotion limit per transition")
        previous = count
        for n in promotions:
            if n > math.ceil(previous / reduction):
                raise ValueError("plan promotion limit exceeds reduction capacity")
            previous = n
        previous_budget = (0, 0.0)
        stages = set()
        for b in trial_budgets:
            if type(b.epochs) is not int or b.epochs <= 0 or isinstance(b.data_fraction, bool) or not isinstance(b.data_fraction, (int, float)) or not math.isfinite(b.data_fraction) or not 0 < b.data_fraction <= 1:
                raise ValueError("plan requires positive integer epochs and a finite data_fraction in (0,1]")
            if b.epochs < previous_budget[0] or b.data_fraction < previous_budget[1] or not b.stage or b.stage in stages:
                raise ValueError("plan budgets must be nondecreasing with unique stage names")
            previous_budget = (b.epochs, b.data_fraction)
            stages.add(b.stage)
        runs = count + sum(promotions)
        if runs > state["per_study_limit"]:
            raise ValueError("next Study plan exceeds per-Study run cap")
        plan = {"sampler": raw.get("sampler", "tpe"), "sampler_config": raw.get("sampler_config", {}),
                "pruner": raw["pruner"], "reduction_factor": reduction,
                "budgets": [b.to_dict() for b in trial_budgets], "initial_trial_count": count,
                "promotion_limits": promotions, "max_training_runs": runs}
        if plan["sampler"] == "agent_proposal":
            raise ValueError("declared search plans cannot use a finite candidate queue")
        service.validate_study_plan(envelope, objectives, trial_budgets,
            sampler_strategy=plan["sampler"], pruner_strategy=plan["pruner"],
            sampler_config=plan["sampler_config"], reduction_factor=plan["reduction_factor"],
            max_training_runs=runs, initial_trial_count=count, promotion_limits=promotions,
            candidate_batch_size=batch_size)
        plans[name] = deepcopy(plan)
    state["next_study_plans"] = plans


def bound_proposal(proposal, envelope):
    """Keep both planning and runtime space edits inside the declared domain."""
    if proposal is None or not envelope or proposal.search_space is None:
        return proposal
    if within_envelope(proposal.search_space, envelope):
        return proposal
    value = proposal.to_dict()
    value["search_space"] = None
    value["evidence"] = {**value.get("evidence", {}), "campaign_rejected_search_space": "outside_allowed_domain"}
    from .contracts import StrategyProposal
    return StrategyProposal.from_dict(value, preserve_audit_fields=True)

