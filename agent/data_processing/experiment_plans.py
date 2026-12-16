"""Publish finite data/training alternatives before any expensive Trial runs."""
from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from agent.core.experiment_plan import (
    ExperimentPlan,
    file_fingerprint,
    fingerprint,
)
from agent.data_processing.preparation import validate_prepared_data
from agent.data_processing.training_selection import training_selection
from agent.utils.atomic_json import write_json_atomic


def publish_selection(prepared, output, policy, seed, *, coverage=None):
    validate_prepared_data(prepared)
    root = Path(prepared["root"])
    annotation = root / "train.csv"
    with annotation.open(encoding="utf-8-sig", newline="") as handle:
        records = {row["ID"]: {**row, "wav": row["wav"].replace("$data_root", str(root)),
                              "duration": float(row["duration"])} for row in csv.DictReader(handle)}
    dataset = SimpleNamespace(data_ids=list(records), data=records)
    _, selection = training_selection(dataset, annotation, root, policy, seed, 1, output)
    coverage = dict(coverage or {})
    if set(coverage) - {"speaker_fraction", "session_fraction"}:
        raise ValueError("unsupported coverage requirement")
    failures = []
    for requirement, count in (("speaker_fraction", "speakers"), ("session_fraction", "sessions")):
        minimum = coverage.get(requirement, 0)
        if isinstance(minimum, bool) or not isinstance(minimum, int | float) or not 0 <= minimum <= 1:
            raise ValueError("coverage fractions must be in [0, 1]")
        if selection[count] < minimum * selection[f"eligible_{count}"]:
            failures.append(f"{requirement}: {selection[count]}/{selection[f'eligible_{count}']} < {minimum}")
    target = selection["eligible_audio_seconds"] * (1 if policy == "full" else 0.5)
    selection.update(target_audio_seconds=target, duration_error_seconds=selection["audio_seconds"] - target,
                     coverage_requirements=coverage, feasible=not failures, infeasible_reasons=failures)
    return {"prepared_data": deepcopy(prepared), "policy": policy, "selection_seed": seed,
            "selection": selection, "manifest_sha256": file_fingerprint(selection["manifest"]),
            "frozen_data": {"loader_sha256": selection["loader_sha256"],
                            **{key: {"path": str(root / file), "sha256": file_fingerprint(root / file)}
                               for key, file in (("train_annotation", "train.csv"), ("valid_annotation", "dev.csv"))}}}


def generate_plans(prepared, protocol, output, *, training, initialization=None,
                   modes=None, policies=("full", "random_half", "coverage_half"),
                   selection_seed=2025, unfreeze_modules=("fc",), recipe_variants=None,
                   coverage=None):
    """The menu is finite and frozen. LLM decisions choose entries, never write YAML.

    Recipe alternatives vary one factor against the same-data control. Data
    policies retain identical update limits and LR schedule, not identical epochs.
    """
    if prepared["protocol_sha256"] != protocol.dataset_fingerprint:
        raise ValueError("prepared data differs from comparison protocol")
    if type(training.get("optimizer_updates")) is not int or training["optimizer_updates"] < 1:
        raise ValueError("joint data comparisons require an explicit optimizer_updates budget")
    if "step_size" not in training.get("parameters", {}):
        raise ValueError("joint data comparisons require an explicit shared step_size")
    if type(training.get("epochs")) is not int or training["epochs"] < 1:
        raise ValueError("training requires a positive epoch ceiling sufficient for optimizer_updates")
    modes = list(modes or (["pretrained_eval", "full_finetune", "partial_finetune", "scratch"] if initialization else ["scratch"]))
    if len(set(modes)) != len(modes) or len(set(policies)) != len(policies):
        raise ValueError("duplicate modes or data policies")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selections = {policy: publish_selection(prepared, output / "manifests", policy, selection_seed,
                                           coverage=(coverage or {"speaker_fraction": 1, "session_fraction": 1})
                                           if policy in {"coverage_half", "short_half"} else None) for policy in policies}
    plans, rejected = [], []
    for mode in modes:
        for policy in (["full"] if mode == "pretrained_eval" else policies):
            data = selections.get(policy)
            if data is None:
                data = publish_selection(prepared, output / "manifests", policy, selection_seed)
            if not data["selection"]["feasible"]:
                rejected.append({"mode": mode, "policy": policy, "reasons": data["selection"]["infeasible_reasons"]})
                continue
            settings = deepcopy(training) if mode != "pretrained_eval" else {}
            if mode == "partial_finetune":
                settings["unfreeze_modules"] = list(unfreeze_modules)
            plan = ExperimentPlan(f"{mode}_{policy}", protocol.signature, adaptation_mode=mode,
                                  initialization=deepcopy(initialization or {}) if mode != "scratch" else {},
                                  data=data, training=settings,
                                  decision={"source": "declared_menu", "scope": "one_plan", "evidence_refs": [prepared["protocol_sha256"]],
                                            "hypothesis": "compare model adaptation and training coverage under a common resource allowance"})
            plans.append(plan)
            if mode == "pretrained_eval":
                continue
            for index, variant in enumerate(recipe_variants or []):
                if len(variant) != 1 or set(variant) - {"sentence_len", "augmentation_policy"}:
                    raise ValueError("recipe variants must change exactly one declared factor")
                if "sentence_len" in variant and variant["sentence_len"] not in {2.0, 3.0, 4.0}:
                    raise ValueError("supported crop lengths are 2, 3 and 4 seconds")
                if "augmentation_policy" in variant and variant["augmentation_policy"] not in {"recipe", "noise", "reverb"}:
                    raise ValueError("unsupported augmentation policy")
                altered = deepcopy(settings)
                altered["parameters"].update(variant)
                candidate = ExperimentPlan(f"{mode}_{policy}_recipe{index}", protocol.signature,
                    adaptation_mode=mode, initialization=plan.initialization, data=data, training=altered,
                    decision={**plan.decision, "control_plan_id": plan.plan_id,
                              "hypothesis": {"changed": variant, "fixed": ["initialization", "data", "seed", "optimizer_updates", "step_size"]}})
                if candidate.execution_fingerprint != plan.execution_fingerprint:
                    plans.append(candidate)
    result = {"schema_version": 1, "protocol_signature": protocol.signature,
              "plans": [plan.to_dict() for plan in plans], "rejected": rejected}
    path = output / "plans.json"
    if path.exists():
        import json
        if fingerprint(json.loads(path.read_text(encoding="utf-8"))) != fingerprint(result):
            raise ValueError("cannot replace a frozen AutoML plan menu")
    else:
        write_json_atomic(path, result, allow_nan=False)
    return plans, rejected
