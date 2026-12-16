#!/usr/bin/env python3
"""Run whole-system AutoML baselines through CoordinatorAgent (or a CPU simulator)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.agents.orchestrator import CoordinatorAgent  # noqa: E402
from agent.core.experiment_plan import fingerprint  # noqa: E402
from agent.utils.atomic_json import write_json_atomic  # noqa: E402

GROUPS = ("pretrained", "expert_fixed", "expanded_fixed", "expanded_agent", "expanded_agent_no_diagnosis")
ABLATIONS = {"agent_coordinator": [], "agent_data": ["data"], "agent_training": ["training"]}
ALL_GROUPS = (*GROUPS, "balanced_rule", "uniform_random", *ABLATIONS)


def synthetic_inputs(output):
    import numpy as np
    import soundfile as sf

    from agent.runners.automl_simulation import simulation_artifact

    raw = output / "synthetic_audio"
    for speaker in range(16):
        for session in range(3):
            for clip in range(2):
                path = raw / "wav" / f"id{speaker:04d}" / f"session{session}" / f"{clip}.wav"
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    audio = .1 * np.sin(np.arange(4800) * (100 + 11 * speaker + 3 * session + clip) / 160)
                    sf.write(path, audio, 16000)
    config = output / "synthetic.yaml"
    if not config.exists():
        config.write_text("embedding_model: simulated\nclassifier: simulated\noutput_folder: unused\n", encoding="utf-8")
    return raw, config, simulation_artifact(output / "synthetic_pretrained")


def simulated_advisor(prompt, validator=None):
    value = json.loads(prompt)
    proposal = {"action_id": value["actions"][0]["action_id"], "evidence_refs": [],
                "reason": "synthetic protocol smoke test", "hypothesis": "exercise the constrained action interface",
                "stop_condition": "frozen action budget"}
    if validator:
        validator(proposal)
    return proposal


def group_specification(base, group, seed):
    spec = deepcopy(base)
    spec["training"]["parameters"]["seed"] = seed
    spec["confirmation"] = {**spec.get("confirmation", {}), "seeds": [seed + 10000, seed + 20000]}
    spec["controller_mode"] = "llm" if "agent" in group else "fixed"
    settings = spec.setdefault("decision_settings", {})
    if group in ABLATIONS:
        settings["specialists"] = list(ABLATIONS[group])
        if "training" not in ABLATIONS[group]:
            training = spec["training"]
            if "hpo_trials" in training:
                training["hpo"] = {"max_studies": 1, "initial_trial_count": training.pop("hpo_trials"),
                                   "rung_updates": [training["optimizer_updates"]]}
            training.setdefault("hpo", {})["controller_mode"] = "fixed"
    if group in {"balanced_rule", "uniform_random"}:
        settings.update(selection_policy="balanced" if group == "balanced_rule" else "uniform_random",
                        selection_seed=seed, allow_early_stop=False)
    spec["diagnostics"] = group != "expanded_agent_no_diagnosis"
    if group == "pretrained":
        spec.update(modes=["pretrained_eval"], data_policies=["full"], recipe_variants=[], decision_settings={})
    elif group == "expert_fixed":
        spec.update(modes=["full_finetune"], data_policies=["full"], recipe_variants=[])
        spec["decision_settings"] = {"enable_hpo": False}
    return spec


def write_results(output, rows):
    write_json_atomic(output / "results.json", rows, allow_nan=False)
    fields = ["run_id", "group", "seed", "status", "synthetic", "delivered", "confirmed_eer", "confirmed_min_dcf",
              "gpu_hours", "wall_seconds", "training_runs", "evaluations", "llm_decisions", "llm_fallbacks",
              "final_test_status", "test_eer", "test_min_dcf", "hpo_studies", "data_proposals", "training_proposals",
              "hpo_failures", "hpo_llm_boundary_decisions", "data_selected", "training_selected", "specialist_failures",
              "successful_evaluation_replays", "cost_may_be_incomplete", "result_path", "error"]
    temporary = output / "results.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "results.csv")


def run_benchmark(config, output, *, simulate=False, resume=False, groups=GROUPS, seeds=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    groups = list(groups)
    seeds = list(seeds or config.get("seeds", [11, 17, 23]))
    if not groups or set(groups) - set(ALL_GROUPS) or len(set(groups)) != len(groups):
        raise ValueError("invalid or duplicate benchmark groups")
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    base = deepcopy(config["automl"])
    train_config = str((ROOT / config["train_config"]).resolve())
    runner = "speechbrain"
    if simulate:
        from agent.runners import RUNNER_ADAPTERS
        from agent.runners.automl_simulation import SimulatedAutoMLRunner
        RUNNER_ADAPTERS["automl_simulation"] = SimulatedAutoMLRunner()
        raw, yaml, initialization = synthetic_inputs(output)
        base.update(data_folder=str(raw), verification_config=str(yaml), initialization=initialization,
                    stage_limits={"training_seconds": 60, "evaluation_seconds": 60}, runtime_options={"device": "cpu"},
                    limits={"max_actions": 20, "max_training_runs": 13, "max_evaluations": 16,
                            "max_wall_seconds": 2400, "max_gpu_hours": 1}, preparation_seconds=120)
        base.pop("prepared_data", None)
        base["training"].update(epochs=5, optimizer_updates=2)
        base["training"]["parameters"].update(step_size=1)
        if base.get("decision_settings", {}).get("enable_hpo") and "hpo" in base["training"]:
            policy = base["training"]["hpo"]
            policy.pop("gpus_per_trial", None)
            rungs = policy.get("rung_updates", [1, 2])
            policy["rung_updates"] = list(range(1, len(rungs) + 1))
            base["training"]["optimizer_updates"] = len(rungs)
        train_config, runner = str(yaml), "automl_simulation"
    else:
        base["data_folder"] = str((ROOT / base["data_folder"]).resolve())
        base["verification_config"] = str((ROOT / base["verification_config"]).resolve())
        if config.get("initialization_manifest"):
            base["initialization"] = json.loads((ROOT / config["initialization_manifest"]).read_text(encoding="utf-8"))
    binding = fingerprint({"base": base, "train_config": train_config, "runner": runner, "groups": groups, "seeds": seeds})
    descriptor = output / "benchmark.json"
    if descriptor.exists():
        if not resume or json.loads(descriptor.read_text())["binding"] != binding:
            raise ValueError("benchmark already exists or inputs changed; use matching --resume")
    else:
        write_json_atomic(descriptor, {"schema_version": 1, "binding": binding, "synthetic": simulate,
            "groups": groups, "seeds": seeds, "score_interpretation": "synthetic: NOT performance evidence" if simulate else "measured",
            "resource_convention": "same total limits and declared resources; baselines deliberately restrict their action menus"})
    rows = [{"run_id": f"{group}_seed_{seed}", "group": group, "seed": seed, "status": "not_run", "synthetic": simulate}
            for group in groups for seed in seeds]
    write_results(output, rows)
    for row in rows:
        group, seed = row["group"], row["seed"]
        run_dir = output / "runs" / row["run_id"]
        print(f"Running {row['run_id']} ({'SIMULATED' if simulate else 'measured'})", flush=True)
        try:
            if not base.get("initialization") and group in {"pretrained", "expert_fixed"}:
                row["error"] = "pretrained initialization artifact not supplied"
                continue
            coordinator = CoordinatorAgent(config_path=train_config, output_dir=str(run_dir), runner=runner,
                model_name=config.get("model_name", "GLM-4.7"), enable_llm_advisor=not simulate and "agent" in group,
                verbose=False)
            if simulate and "agent" in group:
                coordinator.enable_llm_advisor = True
                coordinator._request_json_advice = simulated_advisor
            result = coordinator.run_automl(group_specification(base, group, seed), resume=resume)
            manifest = json.loads(descriptor.read_text(encoding="utf-8"))
            comparisons = manifest.setdefault("comparison_signatures", {})
            signature = fingerprint(result["protocol"])
            if str(seed) in comparisons and comparisons[str(seed)] != signature:
                raise ValueError("benchmark groups have different frozen data/evaluation/resource protocols")
            comparisons[str(seed)] = signature
            write_json_atomic(descriptor, manifest, allow_nan=False)
            row.update(result["summary"], status=result["status"], result_path=str(run_dir / "automl/result.json"))
            row["controller_backend"] = "simulated_advisor" if simulate and "agent" in group else "configured"
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            write_results(output, rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/experiments/automl_ecapa.json"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-folder")
    parser.add_argument("--prepared-data", help="Reuse a published speaker dataset")
    parser.add_argument("--gpus", help="Training GPU count, visible, rule or agent")
    parser.add_argument("--gpu-goal", choices=("gpu_hours", "seconds"), default="gpu_hours")
    parser.add_argument("--gpu-profiles", nargs="+", type=Path, default=[], help="Comparable expert run automl/ folders")
    parser.add_argument("--hpo-gpus-per-trial", type=int, help="Partition the DDP pool for concurrent HPO Trials")
    parser.add_argument("--groups", nargs="+", choices=ALL_GROUPS, default=list(GROUPS))
    parser.add_argument("--matched", action="store_true", help="Use the same initial observations and disable optional stopping")
    parser.add_argument("--no-local-hpo", action="store_true", help="Compare outer decisions without numeric HPO")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--simulate", action="store_true", help="CPU synthetic data/models/advisor; scores do not measure performance")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.data_folder:
        config["automl"]["data_folder"] = args.data_folder
    if args.prepared_data:
        config["automl"]["prepared_data"] = str(Path(args.prepared_data).resolve())
    if args.hpo_gpus_per_trial is not None:
        config["automl"]["training"].setdefault("hpo", {})["gpus_per_trial"] = args.hpo_gpus_per_trial
    if args.simulate and (args.gpus or args.hpo_gpus_per_trial is not None):
        parser.error("--simulate runs offline on CPU, omit GPU flags")
    if args.gpu_profiles and not args.gpus:
        parser.error("--gpu-profiles requires --gpus rule or agent")
    if args.no_local_hpo:
        config["automl"].setdefault("decision_settings", {})["enable_hpo"] = False
    if args.matched:
        config["automl"].setdefault("decision_settings", {}).update(
            common_start=["pretrained_eval_full", "partial_finetune_full"], allow_early_stop=False)
        config["automl"]["target"] = None
    try:
        if args.gpus:
            from agent.runners.automl_resources import select_resources
            config = select_resources(config, args.output_dir, selector=args.gpus, goal=args.gpu_goal,
                                      roots=args.gpu_profiles, resume=args.resume, controller_factory=CoordinatorAgent)
        rows = run_benchmark(config, args.output_dir, simulate=args.simulate, resume=args.resume,
                             groups=args.groups, seeds=args.seeds)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"AutoML benchmark error: {exc}\n")
    print(f"AutoML results: {Path(args.output_dir).resolve() / 'results.csv'}", flush=True)
    return int(any(r["status"] != "success" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
