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
    if request.get("comparison") == "controllers":
        seeds = request.get("seeds")
        if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("controller comparison requires a list of distinct nonnegative integer seeds")
        from agent.hpo.cross_stage import DECISIONS
        variants = (
            [(name, "llm", list(DECISIONS[:i])) for i, name in enumerate(
                ("merit_only", "promotion", "promotion_region", "promotion_region_boundary"))]
            if ablations else [(mode, mode, None) for mode in ("fixed", "rule", "llm")]
        )
        for seed in seeds:
            for name, mode, decisions in variants:
                arm = deepcopy(request)
                context = arm["context"]
                context.update(controller_mode=mode, hpo_seed=seed)
                context.setdefault("runtime_options", {})["training_seed"] = seed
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
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path,
                        help="JSON: config_path, context, budget; optional full_execution_options")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--ablations", action="store_true",
                        help="compare merit-only, paired promotion, temporary focus and Campaign control cumulatively")
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    arms = plans(request, ablations=args.ablations)
    if not args.execute:
        print(json.dumps(arms, ensure_ascii=False, indent=2))
        return 0
    from agent.hpo.protocol import file_sha256, validate_training_exclusions
    from agent.hpo.records import _write_json_atomic
    from agent.agents.hpo_agent import HPOAgent
    from agent.agents.communication import AgentTaskRequest
    from agent.memory import MemoryService
    from agent.hpo.resources import positive_limit
    if not positive_limit(request.get("budget", {}).get("max_gpu_hours"), "max_gpu_hours"):
        parser.error("execution requires one explicit max_gpu_hours limit shared by all arms")
    context = request["context"]
    runtime = context["runtime_options"]
    frozen = {}
    if not runtime.get("training_exclusion_pairs"):
        parser.error("training_exclusion_pairs must cover validation and final test speakers")
    for value in (request["config_path"], runtime["verification_config"], runtime["validation_pairs"],
                  runtime["training_exclusion_pairs"]):
        path = Path(value).resolve()
        if not path.is_file():
            parser.error(f"missing frozen input: {path}")
        frozen[str(path)] = file_sha256(path)
    heldout = request.get("heldout_test_pairs")
    if heldout is not None:
        path = Path(heldout).resolve()
        if not path.is_file():
            parser.error(f"missing held-out speaker protocol: {path}")
        validate_training_exclusions(Path(runtime["validation_pairs"]), Path(runtime["training_exclusion_pairs"]),
                                     heldout_pairs=path)
        frozen[str(path)] = file_sha256(path)
    if not Path(context["data_folder"]).is_dir():
        parser.error("data_folder must exist")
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
        _write_json_atomic(args.output / "comparison.json", {"arms": rows})
        if result.status != "success" and not row["budget_exhausted"]:
            return 1
    return int(any(row["status"] != "success" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
