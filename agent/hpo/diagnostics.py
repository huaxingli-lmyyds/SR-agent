"""Read-only findings from recorded execution evidence. Scheduling owns all actions."""
from collections import defaultdict
from agent.core.metrics import is_finite_metric


def diagnose_trials(trials):
    failures = defaultdict(list)
    findings = []
    for trial in trials:
        selection = (trial.cost.get("training_observation") or {}).get("training_selection") or {}
        expected = getattr(trial, "parameters", {}).get("training_data_policy")
        if expected and trial.status in {"completed", "promoted"} and selection.get("policy") != expected:
            findings.append({"issue": "unverified_training_policy", "trial_ids": [trial.trial_id],
                             "stage": "training", "next_check": "compare_loader_to_published_manifest"})
        groups = (trial.cost.get("duration_errors") or {}).get("groups") or {}
        short, regular = groups.get("short", {}), groups.get("regular", {})
        if (short.get("positive", 0) >= 10 and regular.get("positive", 0) >= 10
                and all(is_finite_metric(g.get("frr")) for g in (short, regular))
                and short["frr"] > regular["frr"]):
            findings.append({"issue": "higher_short_pair_false_reject_rate", "trial_ids": [trial.trial_id],
                             "stage": "evaluation", "next_check": "matched_short_crop_or_data_comparison"})
        if trial.status != "failed":
            continue
        cost = trial.cost
        if "training loader/manifest" in str(trial.stop_reason):
            findings.append({"issue": "loader_manifest_mismatch", "trial_ids": [trial.trial_id],
                             "stage": "training", "next_check": "compare_loader_to_published_manifest"})
        if (cost.get("failure_stage") == "evaluation" and cost.get("failure_fingerprint")
                and cost.get("evaluated_checkpoint")):
            failures[cost["failure_fingerprint"]].append(trial)
    for signature, group in failures.items():
        issue = "repeated_checkpoint_evaluation_failure" if len(group) >= 2 else "checkpoint_evaluation_failure"
        latest = max(group, key=lambda t: (getattr(t, "updated_at", ""), t.trial_id))
        findings.append({"issue": issue, "stage": "evaluation", "failure_fingerprint": signature,
                         "trial_ids": [t.trial_id for t in group],
                         "checkpoint": latest.cost["evaluated_checkpoint"],
                         "next_check": "replay_validation_from_checkpoint"})
    return findings


def campaign_findings(summaries, screened, findings):
    result = list(findings)
    if len(summaries) >= 2 and all(s.get("improved") is False for s in summaries[-2:]):
        result.append({"issue": "two_studies_without_improvement",
                       "study_ids": [s["study_id"] for s in summaries[-2:]],
                       "next_check": "compare_candidate_diversity_and_replicate_best"})
    if screened:
        result.append({"issue": "estimated_cost_exceeds_available_budget",
                       "plan_ids": sorted(screened), "next_check": "inspect_confirmation_reserve"})
    return result
