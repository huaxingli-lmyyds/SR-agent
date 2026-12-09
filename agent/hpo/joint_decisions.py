"""Matched one-factor experiments for Campaign decisions on data and training."""
from copy import deepcopy

from agent.core.metrics import is_finite_metric
from .diagnostics import diagnose_trials
from agent.data_processing.feedback import training_data_alternatives
from .costs import observed_cost


def joint_options(study, trials, base):
    objective = study.objectives[0]
    eligible = [t for t in trials if t.status in {"completed", "promoted"}
                and t.budget == study.budgets[-1] and is_finite_metric(t.metrics.get(objective.metric))]
    if not eligible:
        return {}
    anchor = sorted(eligible, key=lambda t: t.metrics[objective.metric],
                    reverse=objective.mode == "max")[0]
    observed = anchor.cost.get("training_observation") or {}
    recipe = observed.get("training_recipe") or {}
    selection = observed.get("training_selection") or {}
    if not selection or not recipe:
        return {}
    params = dict(anchor.parameters)
    params.update(training_data_policy=selection["policy"], sentence_len=recipe["sentence_len"],
                  augmentation_policy=recipe["augmentation_policy"])
    evidence = anchor.cost.get("duration_errors") or {}
    result = {}
    alternatives = training_data_alternatives(selection)
    alternatives.extend((
        ("short_crop", "sentence_len", 2.0, "hpo_agent", "short crops reduce short-pair false rejects"),
        ("noise", "augmentation_policy", "noise", "hpo_agent", "noise-only augmentation improves verification"),
        ("reverb", "augmentation_policy", "reverb", "hpo_agent", "reverb-only augmentation improves verification"),
    ))
    if type(recipe.get("seed")) is int:
        params["seed"] = recipe["seed"]
        alternatives.append(("replicate", "seed", (recipe["seed"] + 1) % 2**31, "coordinator",
                             "performance is reproducible with a fresh training seed"))
    for name, field, value, owner, hypothesis in alternatives:
        if params.get(field) == value:
            continue
        plan = deepcopy(base)
        candidate = {**params, field: value}
        plan.update(max_training_runs=1, initial_trial_count=1, promotion_limits=[],
                    sampler="grid_search", sampler_config={},
                    search_space={"parameters": [{"name": k, "parameter_type": "categorical", "choices": [v]}
                                                 for k, v in candidate.items()]},
                    hypothesis={"owner": owner, "statement": hypothesis, "field": field,
                                "before": params[field], "after": value, "source_trial_id": anchor.trial_id,
                                "control_parameters": params, "control_metrics": anchor.metrics,
                                "control_recipe": recipe, "control_selection": selection,
                                "control_cost": observed_cost([anchor]),
                                "control_duration_errors": evidence, "stop_after_runs": 1})
        result[name] = plan
    lr = recipe.get("lr")
    if is_finite_metric(lr) and lr > 0 and base["max_training_runs"] >= 3:
        space = [{"name": k, "parameter_type": "categorical", "choices": [v]}
                 for k, v in params.items() if k != "lr"]
        space.append({"name": "lr", "parameter_type": "float", "low": lr / 2, "high": lr * 2, "scale": "log"})
        result["refine_lr"] = {**base, "max_training_runs": 3, "initial_trial_count": 3,
                              "promotion_limits": [], "sampler": "tpe", "sampler_config": {"n_startup_trials": 1},
                              "search_space": {"parameters": space}, "source_trial_id": anchor.trial_id,
                              "purpose": "tune learning rate while retaining the observed data and training recipe"}
    return result


def assess_decision(decision, trial, objective):
    hypothesis = (decision.get("plan") or {}).get("hypothesis")
    if not hypothesis:
        return None
    observed = trial.cost.get("training_observation") or {}
    recipe = observed.get("training_recipe") or {}
    selection = observed.get("training_selection") or {}
    effective = {**recipe, "training_data_policy": selection.get("policy")}
    expected = {**hypothesis["control_parameters"], hypothesis["field"]: hypothesis["after"]}
    baseline = hypothesis["control_recipe"]
    checks = {key: effective.get(key) == expected[key] for key in expected}
    checks.update({key: recipe.get(key) is not None and recipe[key] == baseline.get(key)
                   for key in ("optimizer_updates", "step_size", "seed") if key != hypothesis["field"]})
    if hypothesis["field"] != "training_data_policy":
        checks["same_loader"] = bool(selection.get("loader_sha256") and
            selection["loader_sha256"] == hypothesis["control_selection"].get("loader_sha256"))
    control = hypothesis["control_metrics"].get(objective.metric)
    actual = trial.metrics.get(objective.metric)
    delta = actual - control if all(map(is_finite_metric, (actual, control))) else None
    verdict = "insufficient_evidence"
    if all(checks.values()) and delta is not None:
        favorable = delta < 0 if objective.mode == "min" else delta > 0
        verdict = "observed_improvement" if favorable else "observed_degradation" if delta else "unchanged"
    group_delta = None
    if hypothesis["field"] == "sentence_len":
        before = (hypothesis.get("control_duration_errors") or {}).get("groups", {}).get("short", {})
        after = (trial.cost.get("duration_errors") or {}).get("groups", {}).get("short", {})
        if (min(before.get("positive", 0), after.get("positive", 0)) >= 10
                and all(is_finite_metric(g.get("frr")) for g in (before, after))):
            group_delta = after["frr"] - before["frr"]
        else:
            verdict = "insufficient_evidence"
    return {"trial_id": trial.trial_id, "source_trial_id": hypothesis["source_trial_id"],
            "checks": checks, "objective_delta": delta, "observed_cost": observed_cost([trial]),
            "short_frr_delta": group_delta,
            "duration_errors": trial.cost.get("duration_errors"), "outcome": verdict}


def joint_evidence(trials, include_diagnostics):
    result = {"observed": [{"trial_id": t.trial_id, "metrics": t.metrics,
                            "duration_errors": t.cost.get("duration_errors")}
                           for t in trials if t.status in {"completed", "promoted"}]}
    if include_diagnostics:
        result["diagnostics"] = diagnose_trials(trials)
    return result
