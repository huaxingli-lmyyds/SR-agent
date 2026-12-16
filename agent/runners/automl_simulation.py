"""Deterministic CPU-only protocol simulator; scores are NOT model performance."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from agent.core.experiment_plan import file_fingerprint
from agent.data_processing.training_selection import training_selection
from agent.runners.speechbrain import SpeechBrainRunnerAdapter
from agent.utils.atomic_json import write_json_atomic

SIMULATED_INFERENCE = {"sample_rate": 16000, "features": "SIMULATED_ONLY", "feature_options": {},
                       "normalization": {"class": "simulation", "norm_type": "sentence", "mean_norm": True, "std_norm": False}}


def simulation_artifact(folder):
    path = Path(folder) / "embedding_model.ckpt"
    if not path.exists():
        write_json_atomic(path, {"mode": "pretrained_eval", "seed": 0, "lr": .001})
    return {"model_family": "ecapa_tdnn", "source": "synthetic-smoke-test", "overlap_check": "disjoint",
            "inference_spec": SIMULATED_INFERENCE,
            "files": {"embedding_model": {"path": str(path.resolve()), "sha256": file_fingerprint(path)}}}


def simulated_specialist(prompt, validator=None):
    context = json.loads(prompt)
    response = {"action_id": context["actions"][0]["action_id"], "expected_metric": context["objective"]["primary_metric"],
                "hypothesis": "synthetic controlled comparison", "stop_condition": "one simulated action"}
    if validator:
        validator(response)
    return response


def offline_hpo_advice(hpo):
    from agent.hpo.contracts import StrategyProposal

    def strategy(*args, **kwargs):
        proposal = StrategyProposal(action="keep_strategy", confidence=.5).to_dict()
        return SimpleNamespace(content=json.dumps({k: proposal[k] for k in StrategyProposal.LLM_FIELDS}))

    def boundary(prompt):
        context = json.loads(prompt)["context"]
        return {"plan_id": next(iter(context["plans"])), "reason": "synthetic continuation",
                "evidence_study_ids": [context["studies"][-1]["study_id"]]}

    hpo._invoke_strategy_model = strategy
    hpo._request_campaign_decision = boundary


@dataclass
class SimulatedAutoMLRunner(SpeechBrainRunnerAdapter):
    runner: str = "automl_simulation"

    def run_training(self, config_path, overrides):
        root = Path(overrides["data_folder"])
        output = Path(overrides["output_folder"])
        annotation = Path(overrides.get("train_annotation", root / "train.csv"))
        with annotation.open(encoding="utf-8", newline="") as stream:
            data = {r["ID"]: {**r, "wav": r["wav"].replace("$data_root", str(root)), "duration": float(r["duration"])}
                    for r in csv.DictReader(stream)}
        _, selection = training_selection(SimpleNamespace(data_ids=list(data), data=data), annotation, root,
            overrides.get("_training_data_policy", "full"), overrides.get("_data_selection_seed", 2025), 1, output)
        if overrides.get("_expected_loader_sha256", selection["loader_sha256"]) != selection["loader_sha256"]:
            return {"status": "failed", "error": "ValueError: simulated loader mismatch"}
        adaptation = overrides.get("_model_adaptation", {"mode": "scratch"})
        checkpoint = output / "save" / "CKPT+simulation"
        write_json_atomic(checkpoint / "embedding_model.ckpt", {"mode": adaptation["mode"],
            "seed": overrides.get("seed", 11), "lr": overrides.get("lr", .001),
            "policy": selection["policy"], "fail_evaluation_once": overrides.get("simulation_fail_evaluation_once", False)})
        return {"status": "success", "synthetic": True, "model_paths": [str(checkpoint)],
                "metrics": {"valid_error_rate": .2}, "output_folder": str(output),
                "runtime": {"model_adaptation": {**adaptation, "plan_fingerprint": adaptation.get("plan_fingerprint"), "inference_spec": SIMULATED_INFERENCE},
                    "training_selection": selection, "training_recipe": {"optimizer_updates": overrides.get("_required_optimizer_updates")},
                    "training_manifests": {key: {"path": str(path), "sha256": file_fingerprint(path)}
                        for key, path in (("train_annotation", annotation), ("valid_annotation", root / "dev.csv"))}}}

    def collect_training_result(self, raw, output_folder, experiment_dir):
        return raw

    def run_evaluation(self, config_path, model_path, data_path, overrides):
        artifact = overrides.get("_model_initialization")
        path = Path(artifact["files"]["embedding_model"]["path"]) if artifact else Path(model_path) / "embedding_model.ckpt"
        weights = json.loads(path.read_text(encoding="utf-8"))
        marker = path.parent / "simulated_evaluation_failure_once"
        if weights.get("fail_evaluation_once") and not marker.exists():
            marker.write_text("synthetic fault injection", encoding="utf-8")
            return {"status": "failed", "synthetic": True, "error": "AttributeError: simulated evaluation loader fault"}
        mode = weights["mode"]
        eer = {"pretrained_eval": .15, "scratch": .11, "full_finetune": .08, "partial_finetune": .09}[mode]
        eer += abs(math.log10(weights.get("lr", .001) / .001)) * .01 + (weights.get("seed", 0) % 7) * .001
        return {"status": "success", "synthetic": True, "metrics": {"eer": eer, "min_dcf": 100 * eer},
                "output_folder": overrides["output_folder"]}
