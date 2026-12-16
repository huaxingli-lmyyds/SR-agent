"""System effectiveness is reported separately from synthetic smoke-test scores."""
from __future__ import annotations


def proposal_outcomes(records, metric, mode):
    """Describe observed validation differences, including failures and unequal search cost."""
    search = {r["action"]["action_id"]: r for r in records if r["action"].get("phase", "search") == "search"}
    outcomes = []
    for aid, record in search.items():
        for role, proposal in record.get("decision", {}).get("context", {}).get("specialists", {}).items():
            if not proposal.get("selected"):
                continue
            control_id = proposal["control_action_id"]
            control = search[control_id]["result"]
            observed = record.get("result", {})
            item = {"role": role, "action_id": aid, "control_action_id": control_id, "status": record["status"],
                    "hypothesis": proposal["hypothesis"], "metric": metric, "scope": "observational_validation",
                    "gpu_seconds": observed.get("cost", {}).get("gpu_seconds"),
                    "control_gpu_seconds": control.get("cost", {}).get("gpu_seconds")}
            if (observed.get("status") == "success" and observed.get("protocol_signature")
                    and observed["protocol_signature"] == control.get("protocol_signature")):
                before, after = control["metrics"][metric], observed["metrics"][metric]
                item.update(control_value=before, observed_value=after,
                            improvement=(before - after) if mode == "min" else (after - before))
            outcomes.append(item)
    return outcomes


def summarize_run(result):
    protocol = result["protocol"]
    metric, mode = protocol["primary_metric"], protocol["metric_mode"]
    spent, first_target, curve, best = 0.0, None, [], None
    for record in result["records"]:
        observed = record.get("result", {})
        spent += observed.get("cost", {}).get("gpu_seconds", 0)
        if record["action"].get("phase", "search") != "search":
            continue
        value = observed.get("metrics", {}).get(metric) if observed.get("status") == "success" else None
        if value is not None:
            best = value if best is None else (min(best, value) if mode == "min" else max(best, value))
            if first_target is None and protocol.get("target") is not None:
                reached = value <= protocol["target"] if mode == "min" else value >= protocol["target"]
                if reached:
                    first_target = {"action_id": record["action"]["action_id"], "gpu_hours": spent / 3600,
                                    "scope": "search_validation_only"}
        curve.append({"action_id": record["action"]["action_id"], "best_validation_value": best,
                      "gpu_hours": spent / 3600})
    confirmation = result.get("confirmation", {})
    metrics = confirmation.get("delivery", {}).get("confirmation_metrics", {})
    records = result["records"]
    replays = [r for r in records if r["action"]["kind"] == "replay_evaluation"]
    decisions = result.get("decisions", [r.get("decision", {}) for r in records])
    recommendations = [(role, p) for d in decisions for role, p in d.get("context", {}).get("specialists", {}).items()]
    hpo = [r for r in records if r["action"]["kind"] == "hpo"]
    campaigns = [((r["result"].get("hpo_result") or {}).get("summary") or {}).get("campaign") or {} for r in hpo]
    studies = [study for campaign in campaigns for study in campaign.get("study_summaries", [])]
    final = result.get("final_test", {})
    test_metrics = (final.get("result") or {}).get("metrics", {}) if final.get("status") == "success" else {}
    return {"delivered": confirmation.get("status") == "complete", "final_test_status": result.get("final_test", {}).get("status"),
            "confirmed_eer": metrics.get("eer", {}).get("mean"),
            "confirmed_min_dcf": metrics.get("min_dcf", {}).get("mean"), "first_validation_target": first_target,
            "gpu_hours": result["resources"]["gpu_hours"], "wall_seconds": result["resources"]["wall_seconds"],
            "training_runs": result["resources"]["training_runs"], "evaluations": result["resources"]["evaluations"],
            "evaluation_replays": len(replays), "successful_evaluation_replays": sum(r["status"] == "success" for r in replays),
            "test_eer": test_metrics.get("eer"), "test_min_dcf": test_metrics.get("min_dcf"),
            "llm_decisions": sum(d.get("source") == "llm" for d in decisions),
            "llm_fallbacks": sum(d.get("source") == "rule_fallback" for d in decisions),
            "hpo_studies": len(studies), "hpo_failures": sum(r["status"] != "success" for r in hpo),
            "hpo_llm_boundary_decisions": sum((s.get("continuation_decision") or {}).get("source") == "llm" for s in studies),
            "proposal_outcomes": proposal_outcomes(records, metric, mode),
            "specialist_failures": sum(p["status"] == "unavailable" for _, p in recommendations),
            **{role + "_proposals": sum(name == role and p["status"] == "proposed" for name, p in recommendations)
               for role in ("data", "training")},
            **{role + "_selected": sum(name == role and p.get("selected", False) for name, p in recommendations)
               for role in ("data", "training")},
            "human_interventions": None, "human_interventions_note": "not instrumented; do not infer zero",
            "avoided_training_gpu_hours": None, "causal_effect_note": "replay counts are observed; saved GPU hours require a matched counterfactual",
            "cost_may_be_incomplete": result["resources"]["cost_may_be_incomplete"], "search_curve": curve}
