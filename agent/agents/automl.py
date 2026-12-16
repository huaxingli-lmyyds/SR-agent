"""Coordinator entry for a frozen, budget-constrained AutoML run."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from agent.agents.communication import AgentTaskRequest
from agent.agents.data_processing_agent import DataProcessingAgent
from agent.agents.experiment_planning import ExperimentWorkflow
from agent.core.deadlines import wall_deadline
from agent.core.experiment_budget import ExperimentBudget
from agent.core.experiment_plan import (
    ComparisonProtocol,
    file_fingerprint,
    fingerprint,
)
from agent.data_processing.experiment_plans import generate_plans
from agent.data_processing.preparation import (
    prepared_data_reference,
    validate_prepared_data,
)
from agent.hpo.resources import stage_gpu_count
from agent.runners.automl_execution import AutoMLExecutor
from agent.utils.atomic_json import write_json_atomic


def run_automl(coordinator, specification, *, resume=False, executor_factory=None):
    from filelock import FileLock
    if coordinator.output_dir is None:
        raise ValueError("AutoML requires an explicit output_dir")
    root = coordinator.output_dir / "automl"
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".run.lock"), timeout=0):
        return _run_locked(coordinator, specification, resume=resume, executor_factory=executor_factory)


def _run_locked(coordinator, specification, *, resume=False, executor_factory=None):
    if coordinator.output_dir is None:
        raise ValueError("AutoML requires an explicit output_dir")
    root = coordinator.output_dir / "automl"
    root.mkdir(parents=True, exist_ok=True)
    specification = json.loads(json.dumps(specification, allow_nan=False))
    if coordinator.runner == "speechbrain" and (specification.get("runtime_options") or {}).get("ddp_devices"):
        from agent.runners.speechbrain_distributed import (
            freeze_ddp_runtime_options,
        )
        specification["runtime_options"] = freeze_ddp_runtime_options(specification["runtime_options"])
    if specification.get("controller_mode", "rule") not in {"fixed", "rule", "llm"}:
        raise ValueError("unknown AutoML controller mode")
    if specification.get("initialization"):
        from agent.models.adaptation import validate_adaptation
        validate_adaptation({"mode": "pretrained_eval", "initialization": specification["initialization"]})
        if specification["initialization"]["overlap_check"] == "overlap":
            raise ValueError("known pretrained/held-out data overlap prevents an independent AutoML comparison")
    from agent.hpo.automl import local_policy, validate_batch_layout
    mode = specification.get("controller_mode", "rule")
    settings = specification.get("decision_settings") or {}
    if settings.get("enable_replication"):
        settings.setdefault("replication_seed", specification["training"]["parameters"]["seed"] + 30000)
    if mode == "llm" and not coordinator.enable_llm_advisor:
        raise ValueError("LLM AutoML requires enable_llm_advisor=True")
    from agent.agents.automl_advice import specialists
    advisors = specialists(coordinator, settings, mode)
    training = specification["training"]
    hpo_policy = None
    if settings.get("enable_hpo") and training.get("search_space") and specification.get("modes") != ["pretrained_eval"]:
        hpo_policy = local_policy(training, mode)
    if specification.get("modes") != ["pretrained_eval"]:
        validate_batch_layout(training, specification.get("runtime_options") or {}, hpo_policy)
    short = (specification.get("runtime_options") or {}).get("validation_short_seconds")
    if short is not None and (type(short) not in (int, float) or not 0 < short < float("inf")):
        raise ValueError("validation_short_seconds must be finite and positive")
    verify_config = str(Path(specification["verification_config"]).resolve())
    binding = {"specification": specification, "train_config_sha256": file_fingerprint(coordinator.config_path),
               "verification_config_sha256": file_fingerprint(verify_config), "runner": coordinator.runner}
    run_path = root / "run.json"
    if run_path.exists():
        if not resume:
            raise ValueError("AutoML run exists; use resume")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run["binding"] != fingerprint(binding):
            raise ValueError("cannot change frozen AutoML inputs on resume")
        coordinator._manage_experiment_id = run["manage_experiment_id"]
        result_path = root / "result.json"
        if result_path.exists():
            saved_result = json.loads(result_path.read_text(encoding="utf-8"))
            if saved_result.get("status") == "success":
                delivery = saved_result["confirmation"]["delivery"]
                if fingerprint(json.loads((root / "delivery.json").read_text(encoding="utf-8"))) != fingerprint(delivery):
                    raise ValueError("delivery lock changed")
                for item in delivery["artifact"].get("files", {}).values():
                    if file_fingerprint(item["path"]) != item["sha256"]:
                        raise ValueError("locked model artifact changed")
                prepared = json.loads((root / "data_result.json").read_text(encoding="utf-8"))["prepared_data"]
                validate_prepared_data(prepared)
                return saved_result  # Read-only recovery must not extend a completed run's wall cost.
    else:
        coordinator._manage_experiment_id = coordinator.manage_tracker.create_orchestration_experiment(
            config_path=coordinator.config_path, data_folder=specification["data_folder"],
            output_folder=str(root), description="Budget-constrained AutoML",
            task={"type": "speaker_verification", "dataset": specification["data_folder"]},
            model={"family": coordinator.model_family, "implementation": "langgraph"},
            execution={"runner": coordinator.runner})
        write_json_atomic(run_path, {"binding": fingerprint(binding), **binding,
                                   "manage_experiment_id": coordinator._manage_experiment_id}, allow_nan=False)
    confirmation_settings = {"seeds": [41, 43], "top_k": 1, **specification.get("confirmation", {})}
    pretrained_only = specification.get("modes") == ["pretrained_eval"]
    confirmation_runs = 0 if pretrained_only else len(confirmation_settings["seeds"]) * confirmation_settings["top_k"]
    confirmation_evaluations = (confirmation_settings["top_k"] if pretrained_only else confirmation_runs) + int(confirmation_settings.get("evaluate_test", False))
    ceilings = specification.get("stage_limits") or {"training_seconds": 3600, "evaluation_seconds": 600}
    runtime = specification.get("runtime_options") or {"device": "cpu"}
    required_reserve = {"actions": confirmation_evaluations, "training_runs": confirmation_runs,
        "evaluations": confirmation_evaluations,
        "wall_seconds": confirmation_runs * ceilings["training_seconds"] + confirmation_evaluations * ceilings["evaluation_seconds"],
        "gpu_seconds": confirmation_runs * ceilings["training_seconds"] * stage_gpu_count(runtime, coordinator.runner)
                       + confirmation_evaluations * ceilings["evaluation_seconds"] * stage_gpu_count(runtime, coordinator.runner, evaluation=True)}
    reserve = specification.get("confirmation_reserve", required_reserve)
    if any(reserve.get(key, 0) < value for key, value in required_reserve.items()):
        raise ValueError("confirmation_reserve cannot be smaller than the frozen confirmation/test ceilings")
    budget_path = root / "budget.json"
    budget = ExperimentBudget(budget_path, limits=specification["limits"],
                              confirmation_reserve=reserve, resume=budget_path.exists())
    token = wall_deadline.set(budget.data["deadline_epoch"])
    try:
        data_path = root / "data_result.json"
        if data_path.exists():
            data_result = json.loads(data_path.read_text(encoding="utf-8"))
            prepared = data_result["prepared_data"]
            validate_prepared_data(prepared, verify_audio=True)
            if data_result.get("augmentation_overrides"):
                from scripts.experiments.run_hpo_benchmark import prepare_assets
                current_assets = prepare_assets({"frozen_inputs": {"train_config": coordinator.config_path},
                    "data_folder": specification.get("augmentation_folder", specification["data_folder"])}, root / "shared_assets")
                if current_assets != data_result["augmentation_overrides"]:
                    raise ValueError("frozen augmentation assets changed")
        else:
            aid = "prepare_data_" + str(budget.snapshot()["actions"])
            free = budget.available()
            preparation_seconds = min(specification.get("preparation_seconds", 3600), free["wall_seconds"])
            budget.reserve(aid, {"actions": 1, "wall_seconds": preparation_seconds})
            preparation_token = wall_deadline.set(min(budget.data["deadline_epoch"], time.time() + preparation_seconds))
            start = time.time()
            try:
                if specification.get("prepared_data"):
                    prepared = prepared_data_reference(specification["prepared_data"], verify_audio=True)
                    data_result = {"prepared_data": prepared, "source": "existing_publication"}
                else:
                    agent = DataProcessingAgent(config_path=coordinator.config_path,
                        experiments_dir=coordinator.data_experiments_dir, memory_service=coordinator.memory_service,
                        runner=coordinator.runner, enable_llm_advisor=False)
                    result = agent.execute_task(AgentTaskRequest(agent.action, "Publish frozen speaker-disjoint AutoML data",
                        context={"data_folder": specification["data_folder"],
                                 "data_processing": {"prepare": {"seed": 2025, **(specification.get("preparation") or {})}}},
                        budget={"max_runs": coordinator.data_iterations, "max_wall_seconds": preparation_seconds}))
                    if result.status != "success":
                        raise ValueError(result.error or "dataset preparation failed")
                    prepared = result.summary["data_handoff"]["prepared_data"]
                    data_result = {"prepared_data": prepared, "agent_result": result.to_dict()}
                if coordinator.runner == "speechbrain":
                    from scripts.experiments.run_hpo_benchmark import (
                        prepare_assets,
                    )
                    assets_root = root / "shared_assets"
                    assets_root.mkdir(exist_ok=True)
                    data_result["augmentation_overrides"] = prepare_assets(
                        {"frozen_inputs": {"train_config": coordinator.config_path},
                         "data_folder": specification.get("augmentation_folder", specification["data_folder"])}, assets_root)
                write_json_atomic(data_path, data_result, allow_nan=False)
            except Exception:
                budget.settle(aid, {"actions": 1, "wall_seconds": time.time() - start}, status="failed")
                raise
            else:
                budget.settle(aid, {"actions": 1, "wall_seconds": time.time() - start})
            finally:
                wall_deadline.reset(preparation_token)
        dataset_root = Path(prepared["root"])
        protocol = ComparisonProtocol(prepared["protocol_sha256"], file_fingerprint(dataset_root / "validation_pairs.txt"),
            binding["verification_config_sha256"], primary_metric=specification.get("primary_metric", "eer"),
            metric_mode=specification.get("metric_mode", "min"), target=specification.get("target"),
            confirmation=confirmation_settings, resource_limits=specification["limits"],
            scoring={"validation_short_seconds": short} if short else {})
        write_json_atomic(root / "comparison_protocol.json", asdict(protocol), allow_nan=False)
        search_seeds = {specification["training"].get("parameters", {}).get("seed"),
                        (specification.get("decision_settings") or {}).get("replication_seed")}
        if search_seeds.intersection(protocol.confirmation["seeds"]):
            raise ValueError("confirmation seeds must be independent of search/replication seeds")
        training = {**specification["training"], "parameters": {
            **specification["training"].get("parameters", {}), **data_result.get("augmentation_overrides", {})}}
        plans, rejected = generate_plans(prepared, protocol, root / "plans", training=training,
            initialization=specification.get("initialization"), modes=specification.get("modes"),
            policies=specification.get("data_policies", ["full", "random_half", "coverage_half"]),
            selection_seed=specification.get("selection_seed", 2025), unfreeze_modules=specification.get("unfreeze_modules", ["fc"]),
            recipe_variants=specification.get("recipe_variants"), coverage=specification.get("coverage"))
        executor = (executor_factory or AutoMLExecutor)(coordinator.config_path, verify_config, prepared, protocol,
            runner=coordinator.runner, runtime=specification.get("runtime_options"), stage_limits=specification.get("stage_limits"))
        if hpo_policy and isinstance(executor, AutoMLExecutor):
            from functools import partial
            from agent.agents.automl_campaign import run_local_campaign
            executor.configure_hpo(hpo_policy, partial(run_local_campaign, model_name=coordinator.model_name))
        workflow = ExperimentWorkflow(root, plans, protocol, budget, executor, mode=mode,
            advisor=coordinator._request_json_advice if coordinator.enable_llm_advisor else None, specialists=advisors,
            diagnostics=specification.get("diagnostics", True), settings=specification.get("decision_settings"), resume=resume)
        with coordinator._account_advisor_calls(root / "advisor_costs.json"):
            state = workflow.run()
        from agent.agents.automl_confirmation import (
            confirm_and_deliver,
            evaluate_locked_test,
        )
        confirmation = confirm_and_deliver(workflow)
        final_test = evaluate_locked_test(workflow, confirmation)
        result = {"schema_version": 1, "manage_experiment_id": coordinator._manage_experiment_id,
                  "status": "success" if confirmation["status"] == "complete" and final_test["status"] in {"success", "not_run"} else "incomplete",
                  "stop_reason": state["stop_reason"], "records": state["records"], "decisions": state["decisions"],
                  "confirmation": confirmation, "final_test": final_test,
                  "protocol": asdict(protocol), "resources": budget.snapshot(), "rejected_plans": rejected}
        from agent.agents.automl_reporting import summarize_run
        result["summary"] = summarize_run(result)
        write_json_atomic(root / "result.json", result, allow_nan=False)
        coordinator.manage_tracker.update_orchestration_experiment(coordinator._manage_experiment_id,
            status=result["status"], duration=budget.snapshot()["wall_seconds"],
            extensions={"automl": {"result_path": str(root / "result.json"), "status": result["status"]}})
        return result
    except Exception as exc:
        coordinator.manage_tracker.update_orchestration_experiment(coordinator._manage_experiment_id,
            status="failed", error=f"{type(exc).__name__}: {exc}", duration=budget.snapshot()["wall_seconds"])
        raise
    finally:
        wall_deadline.reset(token)
        budget.close()
