"""Inspect HPO execution or replay validation of one recorded failed checkpoint."""
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.agents.communication import AgentTaskRequest
from agent.agents.system_diagnostics import SystemDiagnosticsAgent
from agent.hpo.resources import CampaignResourceBudget, stage_gpu_count
from agent.hpo.costs import observed_cost
from agent.hpo.service import HPOService
from agent.utils import ExperimentTracker
from agent.utils.atomic_json import write_json_atomic


def replay(experiments_dir, experiment_id, trial_id, device, timeout):
    from agent.tools.evaluation_tools import RunEvaluation

    tracker = ExperimentTracker(experiments_dir)
    service = HPOService(tracker)
    trial = service.load_trial(experiment_id, trial_id)
    record = tracker.get_experiment(experiment_id)
    checkpoint = trial.cost.get("evaluated_checkpoint")
    if (trial.status != "failed" or trial.cost.get("failure_stage") != "evaluation"
            or not checkpoint or not Path(checkpoint).exists()):
        raise ValueError("replay requires a failed evaluation with a retained checkpoint")
    optimization = record["extensions"]["optimization"]
    resources = (optimization.get("study", {}).get("resource_budget") or optimization.get("resource_budget")
                 or optimization.get("campaign", {}).get("resource_budget") or {})
    path = resources.get("ledger_path") or (trial.cost.get("ledger_cost") or {}).get("ledger_path")
    if not path:
        raise ValueError("missing Campaign cost ledger for validation replay")
    ledger = CampaignResourceBudget(Path(path), limits={}, resume=True)
    replay_id = "replay_" + uuid4().hex
    try:
        options = dict(record["execution"].get("training_runtime_options") or {})
        if device:
            options["device"] = device
        runner = record["execution"].get("runner") or "speechbrain"
        deadline = ledger.start_stage(experiment_id=experiment_id, trial_id=trial_id, attempt=1,
            stage="evaluation_replay", stage_id=replay_id, max_seconds=timeout,
            gpu_count=stage_gpu_count(options, runner, evaluation=True))
        try:
            result = json.loads(RunEvaluation.invoke(dict(experiments_dir=str(experiments_dir),
                experiment_id=experiment_id, trial_id=trial_id, evaluation_split="validation",
                checkpoint_id=replay_id, defer_commit=True, model_path=checkpoint, runner=runner,
                device=options.get("device"), precision=options.get("precision"),
                eval_precision=options.get("eval_precision"), runtime_deadline_epoch=deadline)))
        finally:
            charge = ledger.finish_stage(stage_id=replay_id)
        cost = observed_cost([trial])
        result["replay_cost"] = {"training_runs": 0, "evaluation_seconds": charge["seconds"],
                                 "evaluation_gpu_hours": charge["gpu_seconds"] / 3600,
                                 "historical_training_gpu_hours": (None if cost["cost_may_be_incomplete"]
                                     else cost["training_gpu_seconds"] / 3600)}
        write_json_atomic(Path(experiments_dir) / experiment_id / "evaluation" / trial_id /
                          replay_id / "replay_result.json", result)
        return result
    finally:
        ledger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", required=True, type=Path)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--replay-trial")
    parser.add_argument("--device")
    parser.add_argument("--labels", type=Path, help="Labelled checks for a single Study: JSON array of trial_id, issue, present")
    parser.add_argument("--max-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.labels and args.replay_trial:
        parser.error("--labels applies to diagnosis only")
    if args.replay_trial:
        result = replay(args.experiments_dir, args.experiment_id, args.replay_trial, args.device, args.max_seconds)
    else:
        result = SystemDiagnosticsAgent(args.experiments_dir).execute_task(AgentTaskRequest(
            action="diagnose_system", objective="Inspect recorded system evidence",
            context={"experiment_id": args.experiment_id})).to_dict()
        if args.labels and result["status"] == "success":
            predicted = {(trial_id, finding["issue"]) for finding in result["summary"]["findings"]
                         for trial_id in finding.get("trial_ids", [])}
            counts = {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0}
            seen = set()
            for row in json.loads(args.labels.read_text(encoding="utf-8")):
                pair = row["trial_id"], row["issue"]
                if type(row["present"]) is not bool or pair in seen:
                    raise ValueError("expected one boolean label per trial and issue")
                seen.add(pair)
                detected = pair in predicted
                counts[("true_" if detected == row["present"] else "false_") +
                       ("positive" if detected else "negative")] += 1
            negatives = counts["false_positive"] + counts["true_negative"]
            result["labelled_checks"] = {**counts, "false_positive_rate":
                                         counts["false_positive"] / negatives if negatives else None}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result["status"] != "success")


if __name__ == "__main__":
    raise SystemExit(main())
