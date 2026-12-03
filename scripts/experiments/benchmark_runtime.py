"""Execution-only support for the five-group benchmark (no import in dry-run)."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any

from agent.agents.hpo_agent import HPOAgent
from agent.prompt import render_prompt
from agent.agents.advisory_response import exception_diagnostics
from agent.hpo import StrategyProposal
from agent.hpo.campaign_protocol import within_envelope


ALLOWED_SAMPLERS = {"random_search", "tpe", "adaptive_search"}
LOCKED_FIELDS = (
    "budgets",
    "max_training_runs",
    "initial_trial_count",
    "promotion_limits",
    "reduction_factor",
    "requested_pruner",
)


def constrain_proposal(
    proposal: StrategyProposal | None, envelope: dict, *, allow_hypothesis_probes: bool = False
) -> StrategyProposal:
    """An explicit keep response avoids the service's implicit rule controller."""
    if proposal is None:
        return StrategyProposal(
            action="keep_strategy", reason_codes=["benchmark_no_proposal"]
        )
    value = proposal.to_dict()
    blocked = []
    for name in LOCKED_FIELDS:
        if value.get(name) is not None:
            blocked.append(name)
            value[name] = None
    allowed = ALLOWED_SAMPLERS | ({"agent_proposal"} if allow_hypothesis_probes else set())
    for name in ("requested_sampler", "requested_strategy"):
        if value.get(name) is not None and value[name] not in allowed:
            blocked.append(name)
            value[name] = None
    if not allow_hypothesis_probes:
        if value.get("candidate_proposals"):
            blocked.append("candidate_proposals")
        value["candidate_proposals"] = []
    if value.get("search_space") is not None and not within_envelope(
        value["search_space"], envelope
    ):
        blocked.append("search_space")
        value["search_space"] = None
    value["evidence"] = {
        **value.get("evidence", {}),
        "benchmark_blocked_fields": blocked,
    }
    return StrategyProposal.from_dict(value, preserve_audit_fields=True)


class BenchmarkHPOAgent(HPOAgent):
    """Use the real HPO workflow, with benchmark-only execution restrictions."""

    def __init__(
        self,
        *,
        variant: str,
        envelope: dict,
        event_sink,
        hypothesis_probes: bool = False,
        campaign_mode: bool = False,
        **kwargs,
    ):
        super().__init__(enable_llm_advisor=variant == "system", **kwargs)
        self.variant = variant
        self.envelope = envelope
        self.event_sink = event_sink
        self.hypothesis_probes = hypothesis_probes and variant == "system"
        self.campaign_mode = campaign_mode

    def _planning_proposal(self, *args, **kwargs):
        if self.campaign_mode:
            return StrategyProposal(action="keep_strategy", reason_codes=["shared_initial_campaign_plan"])
        raw = super()._planning_proposal(*args, **kwargs)
        restricted = constrain_proposal(raw, self.envelope, allow_hypothesis_probes=self.hypothesis_probes)
        self.event_sink(
            "proposals",
            {
                "phase": "planning",
                "raw": raw.to_dict(),
                "restricted": restricted.to_dict(),
                "format_attempts": list(getattr(self, "_advisor_format_events", [])),
                "origin": getattr(self, "_last_strategy_advice_source", "llm"),
            },
        )
        return restricted

    def _runtime_strategy_reviewer(self, request, campaign):
        if self.variant != "system" or self.campaign_mode:
            return lambda study, feedback: StrategyProposal(
                action="keep_strategy",
                reason_codes=["benchmark_fixed_baseline"],
            )
        reviewer = super()._runtime_strategy_reviewer(request, campaign)

        def review(study, feedback):
            raw = reviewer(study, feedback)
            restricted = constrain_proposal(raw, self.envelope, allow_hypothesis_probes=self.hypothesis_probes)
            self.event_sink(
                "proposals",
                {
                    "phase": "runtime",
                    "study_id": study.study_id,
                    "raw": raw.to_dict() if raw else None,
                    "restricted": restricted.to_dict(),
                    "format_attempts": list(getattr(self, "_advisor_format_events", [])),
                    "origin": getattr(self, "_last_strategy_advice_source", "llm"),
                },
            )
            return restricted

        return review

    def _request_campaign_decision(self, prompt):
        started = perf_counter()
        event = {"kind": "campaign", "prompt": prompt}
        try:
            response = super()._request_campaign_decision(prompt)
            event.update(status="success", response=response)
            return response
        except KeyboardInterrupt:
            event.update(status="interrupted", error="controller interrupted during Campaign consultation")
            raise
        except Exception as exc:
            event.update(status="failed", **exception_diagnostics(exc))
            raise
        finally:
            event["duration_seconds"] = perf_counter() - started
            event["transport_attempts"] = list(getattr(self, "_advisor_transport_events", []))
            self.event_sink("advisor", event)
            self.event_sink("proposals", {"kind": "campaign", "origin": "llm",
                "raw": event.get("response") or {"advice_error": event.get("error", "failed")}})

    def _request_cross_stage_proposal(self, prompt):
        with self._advisory_session():
            started = perf_counter()
            phase = json.loads(prompt)["context"]["phase"]
            event = {"prompt": prompt, "kind": "cross_stage", "phase": phase}
            result = None
            try:
                result = super()._request_cross_stage_proposal(prompt)
                event["status"] = "failed" if result.get("advice_error") else "success"
                if result.get("advice_error"):
                    event["error"] = result["advice_error"]
                return result
            except Exception as exc:
                event.update(status="failed", **exception_diagnostics(exc))
                raise
            finally:
                event["duration_seconds"] = perf_counter() - started
                event["transport_attempts"] = list(getattr(self, "_advisor_transport_events", []))
                self.event_sink("advisor", event)
                self.event_sink("proposals", {"kind": "cross_stage", "origin": "llm", "phase": phase,
                    "raw": result or {"advice_error": event.get("error", "failed")},
                    "format_attempts": list(getattr(self, "_advisor_format_events", []))})

    def _invoke_strategy_model(self, prompt: str, **objective: Any) -> Any:
        started = perf_counter()
        transport_start = len(getattr(self, "_advisor_transport_events", []))
        payload = json.loads(prompt)
        context = dict(payload.get("context") or {})
        context["execution_constraints"] = {
            "allowed_samplers": sorted(ALLOWED_SAMPLERS | ({"agent_proposal"} if self.hypothesis_probes else set())),
            "agent_proposal_allowed": self.hypothesis_probes,
            "locked_fields": list(LOCKED_FIELDS),
            "search_space_must_stay_within_original_envelope": True,
        }
        payload["context"] = context
        restricted_prompt = render_prompt(
            "hpo_strategy_proposal", context=context,
            **({"response_correction": payload["response_correction"]}
               if "response_correction" in payload else {}),
        )
        event = {
            "prompt": restricted_prompt,
            "allowed_samplers": sorted(ALLOWED_SAMPLERS | ({"agent_proposal"} if self.hypothesis_probes else set())),
        }
        try:
            response = super()._invoke_strategy_model(
                restricted_prompt,
                **objective,
            )
            event.update(
                {
                    "status": "success",
                    "response": self._extract_message_content(response),
                    "final_response_usage": getattr(
                        response, "usage_metadata", None
                    ),
                }
            )
            return response
        except Exception as exc:
            event.update(
                {"status": "failed", **exception_diagnostics(exc)}
            )
            raise
        finally:
            event["transport_attempts"] = list(getattr(self, "_advisor_transport_events", []))[transport_start:]
            event["duration_seconds"] = perf_counter() - started
            self.event_sink("advisor", event)

    def _trial_executor(
        self,
        experiment_id,
        data_folder,
        runtime_options=None,
        execution_context=None,
    ):
        execute = super()._trial_executor(
            experiment_id, data_folder, runtime_options, execution_context
        )

        def measured(trial, attempt):
            # Persist ownership before execution so --resume can reopen the same Study.
            event = {
                "experiment_id": experiment_id,
                "trial_id": trial.trial_id,
                "parent_trial_id": trial.parent_trial_id,
                "rung": trial.rung,
                "attempt": attempt,
                "parameters": trial.parameters,
                "budget": trial.budget.to_dict(),
                "search_phase": trial.search_phase,
            }
            self.event_sink("attempts", {**event, "event": "started"})
            started = perf_counter()
            try:
                result = execute(trial, attempt)
                event.update(
                    {
                        "status": result.get("status"),
                        "error": result.get("error"),
                    }
                )
                event["attempt_cost"] = result.get("cost") or {}
                return result
            except BaseException as exc:
                event.update(
                    {
                        "status": "interrupted"
                        if isinstance(exc, KeyboardInterrupt)
                        else "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise
            finally:
                event["duration_seconds"] = perf_counter() - started
                self.event_sink("attempts", {**event, "event": "finished"})

        return measured
