"""Delegate a local campaign, restore its original ledger and account for actual stages."""
import json
from pathlib import Path
import time

from agent.utils.atomic_json import write_json_atomic


def run_local_campaign(executor, action, plan, folder, grant, *, model_name):
    from agent.agents.communication import AgentTaskRequest, AgentTaskResult
    from agent.agents.hpo_agent import HPOAgent
    from agent.hpo.automl import campaign_request
    from agent.hpo.service import HPOService
    from agent.memory import MemoryService
    from agent.utils import ExperimentTracker

    settings = plan.training
    context, allowances = campaign_request(settings, executor.hpo_policy, grant["grant"]["training_runs"],
                                           executor.stage_limits["training_seconds"])
    names = [item["name"] for item in settings["search_space"]["parameters"]]
    fixed = {k: v for k, v in settings["parameters"].items() if k not in names and k != "seed"}
    runtime = {**executor.hpo_runtime, "prepared_data": executor.prepared, "training_selection_contract": plan.data["frozen_data"],
        "training_data_policy": plan.data["policy"], "data_selection_seed": plan.data["selection_seed"],
        "automl_fixed_parameters": fixed, "training_seed": settings["parameters"]["seed"],
        "model_adaptation": {"mode": plan.adaptation_mode, "initialization": plan.initialization,
            "unfreeze_modules": settings.get("unfreeze_modules", []), "plan_fingerprint": plan.execution_fingerprint},
        "verification_config": executor.verification_config, "managed_execution": True,
        "stage_max_seconds": {"training": executor.stage_limits["training_seconds"], "evaluation": executor.stage_limits["evaluation_seconds"]},
        "confirmation_enabled": False, "checkpoint_selection": "legacy"}
    hpo = HPOAgent(config_path=executor.train_config, experiments_dir=str(folder / "hpo"),
                   runner=executor.runner, enable_llm_advisor=context["controller_mode"] == "llm",
                   model_name=model_name, verbose=False, memory_service=MemoryService(folder / "memory"))
    if executor.runner == "automl_simulation":
        from agent.runners.automl_simulation import offline_hpo_advice
        offline_hpo_advice(hpo)
    evidence = {"adaptation_mode": plan.adaptation_mode, "data_policy": plan.data["policy"],
                "tunable": names, "budgets": context["budgets"], "pruner": context["pruner"],
                "baseline": action.get("baseline", {})}
    if executor.runtime.get("ddp_devices"):
        evidence["batch_sizes"] = next((p.get("choices") for p in settings["search_space"]["parameters"]
                                         if p["name"] == "batch_size"), None)
    request = AgentTaskRequest("optimize_hyperparameters", "Optimize numeric parameters within the selected AutoML plan",
        context={**context, "data_folder": executor.prepared["root"], "runtime_options": runtime,
                 "local_hpo_contract": evidence, "target_value": executor.protocol.target,
                 "primary_metric": executor.protocol.primary_metric, "metric_mode": executor.protocol.metric_mode},
        budget={**allowances, "max_wall_seconds": max(.001, grant["deadline_epoch"] - time.time()),
                "max_gpu_hours": max(grant["grant"]["gpu_seconds"] / 3600, 0.000001)})
    result_file = folder / "hpo_result.json"
    ledgers = list((folder / "hpo/campaign_resources").glob("*.json"))
    if result_file.exists():
        result = AgentTaskResult(**json.loads(result_file.read_text(encoding="utf-8")))
    else:
        if ledgers:
            tracker = ExperimentTracker(folder / "hpo")
            records = [tracker.get_experiment(r["experiment_id"]) for r in tracker.list_experiments()]
            first = [r for r in records if r and r.get("version", {}).get("study_index") == 1]
            if len(ledgers) != 1 or len(first) != 1 or first[0]["version"]["campaign_id"] != ledgers[0].stem:
                raise ValueError("cannot safely identify the interrupted AutoML campaign")
            # Resume under its original absolute deadline. Never grant a fresh slice.
            request.context.update(resume_campaign=True, resume_experiment_id=first[0]["experiment_id"])
            request.budget.update(json.loads(ledgers[0].read_text(encoding="utf-8"))["limits"])
        result = hpo.execute_task(request)
        write_json_atomic(result_file, result.to_dict(), allow_nan=False)
    campaign = result.summary.get("campaign") or {}
    resource = campaign.get("resource_budget") or {}
    ledger_path = resource.get("ledger_path")
    if not ledger_path:
        ledgers = list((folder / "hpo/campaign_resources").glob("*.json"))
        if len(ledgers) == 1:
            ledger_path = str(ledgers[0])
            saved = json.loads(ledgers[0].read_text(encoding="utf-8"))
            resource = {"gpu_seconds": saved["gpu_seconds"], "wall_seconds": time.time() - saved["started_at"]}
    stages = json.loads(Path(ledger_path).read_text(encoding="utf-8"))["stages"] if ledger_path else []
    cost = {"actions": 1, "training_runs": sum(s["stage"] == "training" for s in stages),
            "evaluations": sum(s["stage"] == "evaluation" for s in stages),
            "gpu_seconds": resource.get("gpu_seconds", grant["grant"]["gpu_seconds"]),
            "wall_seconds": resource.get("wall_seconds", grant["grant"]["wall_seconds"])}
    if not ledger_path:
        cost = grant["grant"]
    incomplete = not ledger_path or resource.get("cost_may_be_incomplete", False) or any(
        s.get("estimated") for s in stages)
    outcome = {"status": result.status, "error": result.error, "cost": cost, "cost_estimated": incomplete,
               "stage": "hpo", "protocol_signature": executor.protocol.signature, "hpo_result": result.to_dict()}
    if result.status == "success":
        service = HPOService(ExperimentTracker(folder / "hpo"))
        trial = service.load_trial(result.experiment_ids["hpo"], result.summary["best_trial_id"])
        raw = trial.cost.get("managed_training_result") or {}
        observation = (raw.get("extensions") or {}).get("speechbrain") or {}
        paths = [a["path"] for a in trial.artifacts if a["type"] == "checkpoint"]
        runtime = observation.get("runtime", {})
        if (trial.budget.optimizer_updates != settings["optimizer_updates"]
                or set(trial.parameters) != set(names)):
            raise ValueError("HPO winner does not match the full AutoML training contract")
        executor._verify_training(plan, runtime)
        outcome.update(artifact=executor._artifact({"model_paths": paths, "runtime": runtime}, folder, plan.initialization),
                       metrics=trial.metrics, effective=runtime, best_parameters=trial.parameters,
                       groups=trial.cost.get("duration_errors", {}))
    return outcome
