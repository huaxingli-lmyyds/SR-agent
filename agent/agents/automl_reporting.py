"""System effectiveness is reported separately from synthetic smoke-test scores."""
from __future__ import annotations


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
    return {"delivered": confirmation.get("status") == "complete", "final_test_status": result.get("final_test", {}).get("status"),
            "confirmed_eer": metrics.get("eer", {}).get("mean"),
            "confirmed_min_dcf": metrics.get("min_dcf", {}).get("mean"), "first_validation_target": first_target,
            "gpu_hours": result["resources"]["gpu_hours"], "wall_seconds": result["resources"]["wall_seconds"],
            "training_runs": result["resources"]["training_runs"], "evaluations": result["resources"]["evaluations"],
            "evaluation_replays": len(replays), "successful_evaluation_replays": sum(r["status"] == "success" for r in replays),
            "llm_decisions": sum(r.get("decision", {}).get("source") == "llm" for r in records),
            "llm_fallbacks": sum(r.get("decision", {}).get("source") == "rule_fallback" for r in records),
            "human_interventions": None, "human_interventions_note": "not instrumented; do not infer zero",
            "avoided_training_gpu_hours": None, "causal_effect_note": "replay counts are observed; saved GPU hours require a matched counterfactual",
            "cost_may_be_incomplete": result["resources"]["cost_may_be_incomplete"], "search_curve": curve}
