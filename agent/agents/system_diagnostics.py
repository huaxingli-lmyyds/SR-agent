"""Read-only diagnostics agent and optional evidence-constrained explanation."""
import json

from agent.hpo.diagnostics import diagnose_trials


def explain_findings(findings, request_advice):
    """Only interpretations of recorded findings can enter the coordinator context."""
    prompt = json.dumps({"role": "system_diagnostics_agent", "findings": findings,
        "task": "Explain one observed finding and why its listed verification action tests it. "
                "Return only finding_index and explanation. Treat causes as hypotheses."}, ensure_ascii=False)

    def validate(value):
        if (not isinstance(value, dict) or set(value) != {"finding_index", "explanation"}
                or type(value["finding_index"]) is not int or not 0 <= value["finding_index"] < len(findings)
                or not isinstance(value["explanation"], str) or not 0 < len(value["explanation"].strip()) <= 1000):
            raise ValueError("invalid diagnosis reference or explanation")
    value = request_advice(prompt, validator=validate)
    validate(value)
    return value


class SystemDiagnosticsAgent:
    """A coordinator extension for inspecting an existing Study without launching work."""
    def __init__(self, experiments_dir):
        self.experiments_dir = experiments_dir

    def execute_task(self, request):
        from agent.agents.communication import AgentTaskResult
        from agent.hpo.service import HPOService
        from agent.utils import ExperimentTracker

        try:
            if request.action != "diagnose_system":
                raise ValueError(f"unsupported diagnosis action: {request.action}")
            service = HPOService(ExperimentTracker(self.experiments_dir))
            previous = request.context.get("previous_results", {}).get("hpo_agent", {})
            linked = previous.get("experiment_ids") or {}
            experiments = linked.get("campaign") or [linked.get("hpo")]
            if request.context.get("experiment_id"):
                experiments = [request.context["experiment_id"]]
            if not all(isinstance(exp, str) and exp for exp in experiments):
                raise ValueError("diagnosis requires an experiment_id or a published HPO result")
            studies, findings = [], []
            for experiment in dict.fromkeys(experiments):
                study = service.load_study(experiment)
                trials = service.list_trials(experiment)
                issues = diagnose_trials(trials)
                findings.extend({**item, "experiment_id": experiment} for item in issues)
                studies.append({"study_id": study.study_id, "trial_count": len(trials),
                                "failure_guard": study.scheduler_state.get("failure_guard", {}),
                                "resource_budget": study.scheduler_state.get("resource_budget", {})})
            return AgentTaskResult(status="success", request_id=request.request_id,
                                   summary={"studies": studies, "findings": findings}, recommendations=findings)
        except (ValueError, OSError, KeyError) as exc:
            return AgentTaskResult(status="failed", error=str(exc), request_id=request.request_id)
