"""Translate one frozen AutoML training plan into a bounded HPO campaign."""
from __future__ import annotations

from .contracts import TrialBudget
from .service import HPOService

TUNABLE = {"lr", "weight_decay", "margin", "batch_size"}


def local_policy(training, outer_mode):
    """Legacy hpo_trials denotes a single flat Study unless a policy is supplied."""
    options = training.get("hpo", {})
    if not isinstance(options, dict):
        raise ValueError("training.hpo must be an object")
    unknown = set(options) - {
        "controller_mode", "max_studies", "initial_trial_count", "rung_updates",
        "candidate_batch_size", "reduction_factor", "sampler_config", "campaign_patience",
        "hpo_seed", "sampler", "gpus_per_trial",
    }
    if unknown:
        raise ValueError(f"unknown training.hpo fields: {sorted(unknown)}")
    if options and "hpo_trials" in training:
        raise ValueError("choose training.hpo or legacy hpo_trials")
    mode = options.get("controller_mode", "inherit")
    if mode == "inherit":
        mode = outer_mode
    if mode not in {"fixed", "rule", "llm"}:
        raise ValueError("invalid HPO controller_mode")
    if outer_mode == "fixed":
        mode = "fixed"
    if mode == "llm" and outer_mode != "llm":
        raise ValueError("LLM HPO requires an LLM-enabled AutoML controller")

    def number(name, default, minimum=1):
        value = options.get(name, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"invalid training.hpo.{name}")
        return value

    full = training["optimizer_updates"]
    legacy = "hpo_trials" in training
    default_rungs = [full] if legacy or full < 2 else [max(1, full // 4), full]
    updates = options.get("rung_updates", default_rungs)
    if (not isinstance(updates, list) or not updates or updates[-1] != full
            or any(type(u) is not int or u <= 0 for u in updates)
            or any(a >= b for a, b in zip(updates, updates[1:]))):
        raise ValueError("rung_updates must strictly increase to training.optimizer_updates")
    studies = number("max_studies", 1 if legacy else 2)
    initial = number("initial_trial_count", training.get("hpo_trials", 6))
    batch = number("candidate_batch_size", min(3, initial))
    factor = number("reduction_factor", 3, 2)
    if batch > initial:
        raise ValueError("candidate_batch_size exceeds initial_trial_count")
    promotions = []
    count = initial
    for _ in updates[1:]:
        count = (count + factor - 1) // factor
        promotions.append(count)
    sampler = options.get("sampler", training.get("sampler", "tpe"))
    if sampler != "auto" and sampler not in HPOService.available_samplers():
        raise ValueError(f"unavailable HPO sampler: {sampler}")
    config = HPOService.validate_sampler_config(sampler, options.get("sampler_config"))
    if sampler == "agent_proposal" and mode != "llm":
        raise ValueError("agent_proposal requires the LLM controller to supply candidates")
    if any(p.get("condition") for p in training["search_space"]["parameters"]):
        raise ValueError("local ECAPA numeric parameters must be active for every candidate")
    names = [item["name"] for item in training["search_space"]["parameters"]]
    if not names or len(names) != len(set(names)) or not set(names) <= TUNABLE:
        raise ValueError(f"local HPO requires distinct parameters from {sorted(TUNABLE)}")
    return {"controller_mode": mode, "max_studies": studies, "initial_trial_count": initial,
            "candidate_batch_size": batch, "reduction_factor": factor, "promotion_limits": promotions,
            "runs_per_study": initial + sum(promotions), "rung_updates": updates,
            "gpus_per_trial": number("gpus_per_trial", 1) if "gpus_per_trial" in options else None,
            "campaign_patience": number("campaign_patience", studies), "sampler": sampler,
            "sampler_config": config, "hpo_seed": number("hpo_seed", training["parameters"]["seed"], 0)}


def validate_batch_layout(training, runtime, policy):
    """Both the HPO worker and the independent confirmation must accept each global batch."""
    pool = runtime.get("ddp_devices") or []
    width = (policy or {}).get("gpus_per_trial")
    if width and (width > len(pool) or runtime.get("batch_size_semantics", "global") != "global"):
        raise ValueError("gpus_per_trial requires a sufficient global-batch DDP pool")
    if not pool or runtime.get("batch_size_semantics", "global") != "global":
        return
    batches = [training["parameters"]["batch_size"]]
    if policy:
        for param in training["search_space"]["parameters"]:
            if param["name"] == "batch_size":
                if param["parameter_type"] != "categorical" or not param.get("choices"):
                    raise ValueError("DDP batch_size search requires explicit categorical choices")
                batches.extend(param["choices"])
    if any(type(b) is not int or b <= 0 or b % len(pool) or b % (width or len(pool)) for b in batches):
        raise ValueError("each global batch_size must be divisible by the HPO and confirmation GPU counts")


def campaign_request(training, policy, granted_runs, training_seconds):
    per_study = policy["runs_per_study"]
    studies = min(policy["max_studies"], granted_runs // per_study)
    if studies < 1:
        raise ValueError("remaining grant cannot fund a complete Study")
    rungs = policy["rung_updates"]
    budgets = [TrialBudget("full" if u == rungs[-1] else f"screen_{i}", epochs=training["epochs"],
                           data_fraction=1.0, max_duration_seconds=training_seconds,
                           optimizer_updates=u).to_dict() for i, u in enumerate(rungs)]
    context = {key: policy[key] for key in ("controller_mode", "sampler", "hpo_seed", "sampler_config")}
    context.update(search_space=training["search_space"], budgets=budgets,
                   pruner="successive_halving" if len(rungs) > 1 else "none")
    budget = {key: policy[key] for key in ("initial_trial_count", "reduction_factor", "promotion_limits",
                                            "candidate_batch_size", "campaign_patience")}
    budget.update(max_training_runs=per_study, max_total_training_runs=studies * per_study,
                  max_studies=studies, max_retries=0, strategy_review_interval_trials=policy["candidate_batch_size"])
    return context, budget


def validate_local_proposal(proposal, contract):
    """Only the outer controller owns the data, training recipe and fidelity ladder."""
    if not contract:
        return
    if proposal.budgets is not None and proposal.budgets != contract["budgets"]:
        raise ValueError("local HPO cannot replace frozen update budgets")
    if proposal.requested_strategy == "successive_halving" and contract["pruner"] != "successive_halving":
        raise ValueError("local HPO cannot replace the frozen pruner")
    if proposal.requested_pruner not in (None, contract["pruner"]):
        raise ValueError("local HPO cannot replace the frozen pruner")
    if proposal.search_space is not None:
        names = [item["name"] for item in proposal.search_space["parameters"]]
        if sorted(names) != sorted(contract["tunable"]):
            raise ValueError("local HPO cannot change the declared tunable parameter names")
        for item in proposal.search_space["parameters"]:
            if item.get("condition"):
                raise ValueError("local HPO cannot disable declared tunable parameters")
            if item["name"] == "batch_size" and contract.get("batch_sizes"):
                if (item.get("parameter_type") != "categorical" or not item.get("choices")
                        or any(type(b) is not int or b not in contract["batch_sizes"] for b in item["choices"])):
                    raise ValueError("local HPO batch_size must use approved DDP choices")
