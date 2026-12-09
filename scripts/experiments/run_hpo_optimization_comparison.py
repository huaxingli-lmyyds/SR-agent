"""Preview or run isolated execution-protocol or controller comparisons."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def plans(request, *, ablations=False):
    from agent.agents.hpo_preview import preview_plan
    arms = {}
    if ablations and (request.get("comparison") != "controllers"
                      or request.get("context", {}).get("cross_stage_probes") is not True):
        raise ValueError("ablations requires a controller comparison with cross_stage_probes enabled")
    if request.get("comparison") in {"controllers", "system"}:
        seeds = request.get("seeds")
        if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("controller comparison requires a list of distinct nonnegative integer seeds")
        from agent.hpo.cross_stage import DECISIONS
        variants = (
            [(name, "llm", list(DECISIONS[:i])) for i, name in enumerate(
                ("merit_only", "promotion", "promotion_region", "promotion_region_boundary"))]
            if ablations else [(mode, mode, None) for mode in ("fixed", "rule", "llm")]
        )
        system = request["comparison"] == "system"
        if system:
            threshold = request.get("report_target_eer")
            if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
                raise ValueError("system comparison requires report_target_eer in [0,1]")
            variants = [(p, "fixed", None) for p in ("full", "random_half", "coverage_half")]
            variants += [("joint_rule", "rule", None), ("joint_llm", "llm", None),
                         ("joint_llm_without_diagnosis", "llm", None)]
        for seed in seeds:
            for name, mode, decisions in variants:
                arm = deepcopy(request)
                context = arm["context"]
                context.update(controller_mode=mode, hpo_seed=seed)
                context.setdefault("runtime_options", {})["training_seed"] = seed
                if system:
                    context["runtime_options"]["data_selection_seed"] = seed
                    context.update(cross_stage_probes=False, hypothesis_probes=False)
                    context["joint_decisions"] = mode != "fixed"
                    context["diagnostic_advice"] = name != "joint_llm_without_diagnosis"
                    if mode == "fixed":
                        arm["budget"]["max_studies"] = 1
                        arm["budget"]["max_training_runs"] = 1
                    policy = next(p for p in context["search_space"]["parameters"] if p["name"] == "training_data_policy")
                    policy["choices"] = [name if mode == "fixed" else "full"]
                if mode != "llm":
                    context.update(cross_stage_probes=False, hypothesis_probes=False)
                    context.pop("cross_stage_decisions", None)
                if decisions is not None:
                    context["cross_stage_decisions"] = decisions
                arm["enable_llm_advisor"] = mode == "llm"
                arms[f"{name}_seed_{seed}"] = {"request": arm, "preview": preview_plan(context, arm["budget"])}
        return arms
    if request.get("comparison", "execution") != "execution":
        raise ValueError("comparison must be execution or controllers")
    for name in ("legacy", "p0", "full"):
        arm = deepcopy(request)
        context = arm.setdefault("context", {})
        runtime = context.setdefault("runtime_options", {})
        runtime.update(managed_execution=False, max_concurrent_trials=1, gpu_pool=None,
                       promotion_training="restart", confirmation_enabled=False,
                       decision_opportunities=False, checkpoint_selection="legacy")
        if name != "legacy":
            runtime.update(decision_opportunities=True, checkpoint_selection="validation_topk")
        if name == "full":
            runtime.update(managed_execution=True, promotion_training="resume_if_compatible",
                           confirmation_enabled=True)
            runtime.update(request.get("full_execution_options", {}))
        arms[name] = {"request": arm, "preview": preview_plan(context, arm.get("budget", {}))}
    return arms


def comparison_row(name, arm, result):
    context = arm["context"]
    campaign = result.summary.get("campaign") or {}
    resources = result.summary.get("resource_budget") or campaign.get("resource_budget") or {}
    confirmation = campaign.get("control_state", {}).get("confirmation") or {}
    row = {
        "arm": name, "controller_mode": context.get("controller_mode"), "seed": context.get("hpo_seed"),
        "status": result.status, "error": result.error, "objective": campaign.get("objective"),
        "budget_exhausted": campaign.get("status") == "cancelled" and
                            str(campaign.get("stop_reason", "")).startswith("resource_budget_exhausted:"),
        "search_best": campaign.get("best_value"), "confirmation_status": confirmation.get("status"),
        "confirmed_mean": (confirmation.get("confirmed_best") or {}).get("mean"),
        "confirmed_metric_means": (confirmation.get("confirmed_best") or {}).get("metric_means") or {},
        "gpu_hours": resources.get("gpu_hours"), "wall_seconds": resources.get("wall_seconds"),
        "stage_cost_may_be_incomplete": resources.get("cost_may_be_incomplete", True),
        "ledger_path": resources.get("ledger_path"),
    }
    if row["ledger_path"]:
        ledger = json.loads(Path(row["ledger_path"]).read_text(encoding="utf-8"))
        attempts = ledger.get("advisor_attempts", [])
        usage = [call.get("usage") or {} for call in attempts]
        row.update(
            training_seconds=sum(s["seconds"] for s in ledger["stages"] if s["stage"] == "training"),
            evaluation_seconds=sum(s["seconds"] for s in ledger["stages"] if s["stage"] != "training"),
            advisor_attempt_count=len(attempts), advisor_observed_tokens=sum(u.get("total_tokens", 0) for u in usage),
            advisor_usage_complete=("advisor_attempts" in ledger and not ledger.get("advisor_history_incomplete")
                                    and all("total_tokens" in u for u in usage)),
        )
    if arm.get("comparison") == "system":
        threshold = arm.get("report_target_eer")
        summaries = campaign.get("study_summaries", [])
        reached = next((s for s in summaries if s.get("best_metrics", {}).get("eer") is not None
                        and s["best_metrics"]["eer"] <= threshold), None)
        row.update(report_target_eer=threshold, target_reached=reached is not None,
                   gpu_hours_to_target_at_study_end=(reached or {}).get("cost_at_completion", {}).get("gpu_hours"),
                   decisions=[s["continuation_decision"] for s in summaries if "continuation_decision" in s])
    return row


def system_summary(rows):
    """Summarize per-seed results, retaining failures and unreached targets."""
    from statistics import mean, stdev
    groups = {}
    for row in rows:
        variant, seed = row["arm"].rsplit("_seed_", 1)
        groups.setdefault(variant, {})[seed] = row
    summaries = {}
    for variant, by_seed in groups.items():
        metric_rows = {}
        for field in ("confirmed_mean", "min_dcf", "gpu_hours", "wall_seconds", "gpu_hours_to_target_at_study_end"):
            values = {}
            for seed, row in by_seed.items():
                if field in {"gpu_hours", "gpu_hours_to_target_at_study_end"} and row["stage_cost_may_be_incomplete"]:
                    continue
                value = row["confirmed_metric_means"].get("min_dcf") if field == "min_dcf" else row.get(field)
                if value is not None:
                    values[seed] = value
            metric_rows[field] = {"per_seed": values, "n": len(values),
                                  "mean": mean(values.values()) if values else None,
                                  "sd": stdev(values.values()) if len(values) > 1 else None}
        summaries[variant] = {"metrics": metric_rows,
                              "status_by_seed": {s: r["status"] for s, r in by_seed.items()},
                              "unreached_target_seeds": [s for s, r in by_seed.items() if not r["target_reached"]]}
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path,
                        help="JSON: config_path, context, budget; optional full_execution_options")
    parser.add_argument("--output", type=Path, help="new comparison directory (required for execution)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-inputs", action="store_true", help="verify the frozen inputs and budget without training")
    parser.add_argument("--ablations", action="store_true",
                        help="compare merit-only, paired promotion, temporary focus and Campaign control cumulatively")
    args = parser.parse_args(argv)
    if args.execute and args.output is None:
        parser.error("--execute requires --output")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    arms = plans(request, ablations=args.ablations)
    if not (args.execute or args.check_inputs):
        print(json.dumps(arms, ensure_ascii=False, indent=2))
        return 0
    from agent.hpo.protocol import file_sha256, resolve_hpo_validation_protocol, validate_training_exclusions
    from agent.hpo.resources import positive_limit
    if not positive_limit(request.get("budget", {}).get("max_gpu_hours"), "max_gpu_hours"):
        parser.error("execution requires one explicit max_gpu_hours limit shared by all arms")
    context = request["context"]
    heldout = request.get("heldout_test_pairs")
    if request.get("comparison") == "system" and not heldout:
        parser.error("system comparison requires heldout_test_pairs to verify training exclusions")
    runtime = resolve_hpo_validation_protocol(context.get("runtime_options"), require_explicit=True)
    if request.get("comparison") == "system":
        from recipes.voxceleb.speaker_inventory import excluded_speaker_ids
        excluded_speaker_ids(runtime["validation_pairs"], check_labels=True)
    config = Path(request["config_path"]).resolve()
    if not config.is_file():
        parser.error(f"missing training config: {config}")
    frozen = {str(config): file_sha256(config)}
    for field in ("verification_config", "validation_pairs", "training_exclusion_pairs"):
        frozen[runtime[field]] = runtime[field + "_sha256"]
    if heldout is not None:
        path = Path(heldout).resolve()
        if not path.is_file():
            parser.error(f"missing held-out speaker protocol: {path}")
        validate_training_exclusions(Path(runtime["validation_pairs"]), Path(runtime["training_exclusion_pairs"]),
                                     heldout_pairs=path)
        frozen[str(path)] = file_sha256(path)
    if not Path(context["data_folder"]).is_dir():
        parser.error("data_folder must exist")
    if args.check_inputs:
        print(json.dumps({"arms": len(arms), "max_gpu_hours_per_arm": request["budget"]["max_gpu_hours"],
                          "data_folder": str(Path(context["data_folder"]).resolve()), "input_hashes": frozen}, indent=2))
        return 0
    from agent.hpo.records import _write_json_atomic
    from agent.agents.hpo_agent import HPOAgent
    from agent.agents.communication import AgentTaskRequest
    from agent.memory import MemoryService
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps({"arms": arms, "input_hashes": frozen}, indent=2), encoding="utf-8")
    rows = []
    for name, arm in arms.items():
        if any(file_sha256(Path(path)) != digest for path, digest in frozen.items()):
            raise ValueError("frozen comparison input changed")
        folder = args.output / name
        agent = HPOAgent(config_path=request["config_path"], experiments_dir=str(folder / "experiments"),
                         memory_service=MemoryService(folder / "memory"),
                         model_name=request.get("model_name", "GLM-4.7"), temperature=request.get("temperature", 0.0),
                         enable_llm_advisor=arm["request"].get("enable_llm_advisor", False))
        result = agent.execute_task(AgentTaskRequest(action=agent.action, objective="Optimize the frozen validation objective within the Campaign budget",
            context=arm["request"]["context"], budget=arm["request"]["budget"]))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        row = comparison_row(name, arm["request"], result)
        rows.append(row)
        report = {"arms": rows}
        if request.get("comparison") == "system":
            report["by_variant"] = system_summary(rows)
        _write_json_atomic(args.output / "comparison.json", report)
        if result.status != "success" and not row["budget_exhausted"]:
            return 1
    return int(any(row["status"] != "success" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
