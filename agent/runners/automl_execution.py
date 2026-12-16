"""AutoML actions reuse runner isolation, metrics, manifests and HPO entry points."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from agent.core.deadlines import ResourceBudgetExhausted
from agent.core.experiment_plan import file_fingerprint
from agent.data_processing.preparation import (
    prepared_training_overrides,
    validate_prepared_data,
)
from agent.hpo.resources import stage_gpu_count
from agent.runners import collect_training_result
from agent.runners.registry import get_runner_adapter
from agent.runners.stage_pool import _worker, identity, terminate_owned
from agent.runners.stages import StageExecution
from agent.tasks.speaker_verification import SpeakerVerificationTaskAdapter
from agent.utils.atomic_json import write_json_atomic


def bounded_stage(request, path, deadline, attach):
    """Persist ownership before releasing the worker; reuse durable stage output."""
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if deadline <= time.time():
        raise ResourceBudgetExhausted("action deadline expired before dispatch")
    context = mp.get_context("spawn")
    parent_gate, child_gate = context.Pipe()
    token = str(path.resolve())
    process = context.Process(target=_worker, args=(request, str(path), child_gate, identity(os.getpid()), token, []))
    started = time.time()
    owner = None
    try:
        process.start()
        child_gate.close()
        owner = {**identity(process.pid), "token": token, "children_path": str(path) + ".children.json", "result_path": str(path)}
        attach(owner)
        parent_gate.send("start")
        process.join(max(0, deadline - time.time()))
        timed_out = process.is_alive()
        terminate_owned(owner)
        process.join(timeout=1)
        if path.exists():
            outcome = json.loads(path.read_text(encoding="utf-8"))
        else:
            outcome = {"raw": {"status": "failed", "error": "TimeoutError: action deadline" if timed_out else "RuntimeError: worker exited without result"}}
        outcome.update(seconds=time.time() - started, finished_at=time.time())
        write_json_atomic(path, outcome, allow_nan=False)
        return outcome
    finally:
        if owner is not None:
            terminate_owned(owner)
        elif process.pid is not None:
            process.terminate()
        parent_gate.close()
        child_gate.close()


class AutoMLExecutor:
    def __init__(self, train_config, verification_config, prepared, protocol, *, runner="speechbrain", runtime=None,
                 stage_limits=None, stage_runner=None):
        self.train_config, self.verification_config = str(train_config), str(verification_config)
        self.prepared, self.protocol, self.runner = prepared, protocol, runner
        self.runtime = dict(runtime or {"device": "cpu"})
        self.stage_limits = stage_limits or {"training_seconds": 3600, "evaluation_seconds": 600}
        for key in ("training_seconds", "evaluation_seconds"):
            from agent.core.deadlines import positive_limit
            if positive_limit(self.stage_limits.get(key), key) is None:
                raise ValueError(f"{key} is required")
        self.stage_runner = stage_runner or bounded_stage
        self.hpo_policy = None

    def configure_hpo(self, policy, run_campaign):
        self.hpo_policy = policy
        self.run_campaign = run_campaign
        self.hpo_runtime = dict(self.runtime)
        width = policy.get("gpus_per_trial")
        if width:
            pool = self.runtime.get("ddp_devices") or []
            if not pool or width > len(pool) or self.runtime.get("batch_size_semantics", "global") != "global":
                raise ValueError("concurrent AutoML HPO requires a sufficient global-batch DDP pool")
            for key in ("ddp_devices", "ddp_plan", "distributed_world_size"):
                self.hpo_runtime.pop(key, None)
            self.hpo_runtime.update(gpu_pool=pool, gpus_per_trial=width, device="cuda:0",
                                    max_concurrent_trials=min(len(pool) // width, policy["candidate_batch_size"]))

    def estimate(self, action, plan):
        if action["kind"] == "inspect_data":
            return {"actions": 1, "training_runs": 0, "evaluations": 0, "gpu_seconds": 0,
                    "wall_seconds": self.stage_limits["evaluation_seconds"]}
        runs = int(action["kind"] in {"train_adapt", "replicate", "confirm_train"})
        if action["kind"] == "hpo":
            runs = self.hpo_policy["runs_per_study"] * action.get("studies", self.hpo_policy["max_studies"])
        evaluations = max(1, runs)
        train_time = runs * self.stage_limits["training_seconds"]
        eval_time = evaluations * self.stage_limits["evaluation_seconds"]
        cards = stage_gpu_count(self.runtime, self.runner)
        if action["kind"] == "hpo" and self.hpo_policy.get("gpus_per_trial"):
            cards = self.hpo_policy["gpus_per_trial"]
        return {"actions": 1, "training_runs": runs, "evaluations": evaluations,
                "wall_seconds": train_time + eval_time,
                "gpu_seconds": train_time * cards
                               + eval_time * stage_gpu_count(self.runtime, self.runner, evaluation=True)}

    def _stage(self, action, phase, config, payload, folder, grant, budget, cost):
        seconds = self.stage_limits[f"{phase}_seconds"]
        deadline = min(grant["deadline_epoch"], time.time() + seconds)
        gpu_count = stage_gpu_count(self.runtime, self.runner, evaluation=phase == "evaluation")
        if gpu_count:
            deadline = min(deadline, time.time() + max(0, grant["grant"]["gpu_seconds"] - cost["gpu_seconds"]) / gpu_count)
        payload["overrides"]["_hpo_max_duration_seconds"] = max(0.001, deadline - time.time())
        request = StageExecution.prepare_execution(phase, self.runner, config, **payload)
        cost["training_runs" if phase == "training" else "evaluations"] += 1
        start = time.time()
        try:
            outcome = self.stage_runner(request, folder / f"{phase}_raw.json", deadline,
                                        lambda owner: budget.attach_action_worker(action["action_id"], owner))
        except Exception:
            cost["gpu_seconds"] += (time.time() - start) * gpu_count
            raise
        cost["gpu_seconds"] += outcome["seconds"] * gpu_count
        return outcome["raw"]

    @staticmethod
    def _verify_training(plan, effective):
        actual = effective.get("model_adaptation") or {}
        if (actual.get("mode") != plan.adaptation_mode
                or actual.get("plan_fingerprint") != plan.execution_fingerprint
                or (effective.get("training_selection") or {}).get("loader_sha256") != plan.data["selection"]["loader_sha256"]
                or (effective.get("training_recipe") or {}).get("optimizer_updates") != plan.training["optimizer_updates"]):
            raise ValueError("actual model/data/update execution differs from the frozen AutoML plan")

    def recover_training(self, plan, folder):
        """Materialize a durable worker result after a crash before controller commit."""
        source = folder / "training_raw.json"
        if not source.is_file():
            return
        raw = json.loads(source.read_text(encoding="utf-8"))["raw"]
        if raw.get("status") != "success":
            return
        collected = collect_training_result(get_runner_adapter(self.runner), raw, folder / "training", folder)
        self._verify_training(plan, collected.get("runtime") or {})
        artifact = self._artifact(collected, folder, plan.initialization)
        write_json_atomic(folder / "training.json", {"artifact": artifact, "effective": collected.get("runtime", {})}, allow_nan=False)

    def _artifact(self, raw, folder, initialization=None):
        paths = raw.get("model_paths") or []
        if not paths:
            raise ValueError("missing checkpoint artifact from current training attempt")
        checkpoint = Path(paths[0])
        inference = raw.get("runtime", {}).get("model_adaptation", {}).get("inference_spec")
        if not inference:
            raise ValueError("training did not publish actual inference feature/normalization evidence")
        from agent.models.adaptation import checkpoint_artifact
        return checkpoint_artifact(checkpoint, inference, source=str(folder),
                                   overlap_check=(initialization or {}).get("overlap_check", "disjoint"))

    def execute(self, action, plan, folder, grant, *, parent=None, budget):
        if action["kind"] == "inspect_data":
            started = time.time()
            try:
                validate_prepared_data(self.prepared, verify_audio=True)
                result = {"status": "success", "finding": "frozen data and splits remain intact"}
            except Exception as exc:
                result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            return {**result, "stage": "data_inspection", "cost": {"actions": 1, "training_runs": 0,
                "evaluations": 0, "gpu_seconds": 0, "wall_seconds": time.time() - started}}
        if action["kind"] == "hpo":
            return self.run_campaign(self, action, plan, folder, grant)
        started = time.time()
        cost = dict(actions=1, training_runs=0, evaluations=0, gpu_seconds=0, wall_seconds=0)
        artifact = None
        stage = "training"
        effective = {}
        try:
            validate_prepared_data(self.prepared)
            if file_fingerprint(self.verification_config) != self.protocol.evaluation_config_sha256:
                raise ValueError("frozen verification configuration changed")
            if file_fingerprint(plan.data["selection"]["manifest"]) != plan.data["manifest_sha256"]:
                raise ValueError("published training selection changed")
            if action["kind"] in {"train_adapt", "replicate", "confirm_train"}:
                settings = plan.training
                parameters = dict(settings.get("parameters") or {})
                if "seed" in action:
                    parameters["seed"] = action["seed"]
                augmentation = parameters.pop("augmentation_policy", "recipe")
                adaptation = {"mode": plan.adaptation_mode, "initialization": plan.initialization,
                              "unfreeze_modules": settings.get("unfreeze_modules", []),
                              "plan_fingerprint": plan.execution_fingerprint}
                overrides = {**parameters, **prepared_training_overrides(self.prepared),
                    "output_folder": str(folder / "training"), "number_of_epochs": settings["epochs"],
                    "_prepared_data": self.prepared, "_training_data_policy": plan.data["policy"],
                    "_data_selection_seed": plan.data["selection_seed"], "_model_adaptation": adaptation,
                    "_required_optimizer_updates": settings["optimizer_updates"], "_augmentation_policy": augmentation,
                    "_expected_loader_sha256": plan.data["selection"]["loader_sha256"],
                    "_run_opts": {k: v for k, v in self.runtime.items() if k != "validation_short_seconds"}}
                raw = self._stage(action, "training", self.train_config, {"overrides": overrides}, folder, grant, budget, cost)
                raw = collect_training_result(get_runner_adapter(self.runner), raw, folder / "training", folder)
                effective = raw.get("runtime") or {}
                if raw["status"] != "success":
                    raise RuntimeError(raw.get("error") or "training failed")
                self._verify_training(plan, effective)
                artifact = self._artifact(raw, folder, plan.initialization)
                write_json_atomic(folder / "training.json", {"artifact": artifact, "effective": effective,
                                                            "cost": cost}, allow_nan=False)
            elif action["kind"] in {"replay_evaluation", "final_test"}:
                artifact = parent["artifact"]
            else:
                artifact = plan.initialization
            stage = "evaluation"
            for item in artifact["files"].values():
                if file_fingerprint(item["path"]) != item["sha256"]:
                    raise ValueError("model artifact changed before evaluation")
            runtime = {key: value for key, value in self.runtime.items()
                       if key in {"device", "precision", "eval_precision"}}
            overrides = {"output_folder": str(folder / "evaluation"), "_run_opts": runtime,
                "verification_file": str(Path(self.prepared["root"]) /
                                         ("final_test_pairs.txt" if action["kind"] == "final_test" else "validation_pairs.txt")),
                "_cohort_exclusions": str(Path(self.prepared["root"]) / "training_exclusion_pairs.txt"),
                "_prepared_data": self.prepared, "_model_initialization": artifact}
            if action["kind"] != "final_test" and self.runtime.get("validation_short_seconds"):
                overrides["_validation_short_seconds"] = self.runtime["validation_short_seconds"]
            raw = self._stage(action, stage, self.verification_config,
                              {"model_path": None, "data_path": self.prepared["root"], "overrides": overrides},
                              folder, grant, budget, cost)
            if raw["status"] != "success":
                raise RuntimeError(raw.get("error") or "evaluation failed")
            adapter = SpeakerVerificationTaskAdapter(primary_metric=self.protocol.primary_metric)
            metrics = adapter.resolve_evaluation_metrics(raw)
            adapter.validate_metrics(metrics)
            result = {"status": "success", "metrics": metrics, "groups": raw.get("duration_errors", {}),
                      "protocol_signature": self.protocol.signature}
        except Exception as exc:
            result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        cost["wall_seconds"] = time.time() - started
        return {**result, "stage": stage, "artifact": artifact, "effective": effective,
                "requested": plan.to_dict(), "cost": cost}
