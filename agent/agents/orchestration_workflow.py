"""Registry-driven LangGraph workflow for coordinating specialized agents."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from agent.core.deadlines import workflow_window

from .communication import AgentTaskRequest
from .coordination import AgentRegistry, CompletionPolicy, TaskDispatcher, TaskExecutionRecord


RequestFactory = Callable[[Dict[str, Any], Dict[str, Any]], AgentTaskRequest]
CoordinationAdvisor = Callable[[List[Dict[str, Any]], Dict[str, Any]], Dict[str, Any]]


def _dependencies(registry, name, context):
    required = registry.get(name).requires
    if name == "hpo_agent" and context.get("resume_experiment_id"):
        # The scheduler validates the persisted data protocol on resume.
        return [item for item in required if item != "data_processing_agent"]
    return required


class OrchestrationGraphState(TypedDict, total=False):
    context: Dict[str, Any]
    budget: Dict[str, Any]
    pending_agents: List[str]
    current_agent: Optional[str]
    records: List[TaskExecutionRecord]
    latest_results: Dict[str, Dict[str, Any]]
    route: str
    completion: Dict[str, Any]
    advice: Dict[str, Any]


class OrchestrationDecisionPolicy:
    """Choose registered agents deterministically; registry additions are automatic."""

    def order(self, registry: AgentRegistry) -> List[str]:
        return registry.ordered(["data_processing_agent", "hpo_agent"])

    def order_for_context(
        self,
        registry: AgentRegistry,
        context: Dict[str, Any],
    ) -> List[str]:
        if context.get("resume_experiment_id"):
            ordered = self.order(registry)
            selected = {"hpo_agent"}
            for name in ordered:
                if set(registry.get(name).requires) & selected:
                    selected.add(name)
            for name in reversed(ordered):
                if name in selected:
                    selected.update(_dependencies(registry, name, context))
            return [name for name in ordered if name in selected]
        return self.order(registry)


class OrchestrationWorkflow:
    def __init__(
        self,
        registry: AgentRegistry,
        dispatcher: TaskDispatcher,
        completion_policy: CompletionPolicy,
        request_factory: RequestFactory,
        *,
        decision_policy: Optional[OrchestrationDecisionPolicy] = None,
        advisor: Optional[CoordinationAdvisor] = None,
    ) -> None:
        self.registry = registry
        self.dispatcher = dispatcher
        self.completion_policy = completion_policy
        self.request_factory = request_factory
        self.decision_policy = decision_policy or OrchestrationDecisionPolicy()
        self.advisor = advisor
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(OrchestrationGraphState)
        graph.add_node("plan", self._plan)
        graph.add_node("select_agent", self._select_agent)
        graph.add_node("dispatch", self._dispatch)
        graph.add_node("complete", self._complete)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "select_agent")
        graph.add_conditional_edges(
            "select_agent",
            lambda state: state["route"],
            {"dispatch": "dispatch", "complete": "complete"},
        )
        graph.add_edge("dispatch", "select_agent")
        graph.add_edge("complete", END)
        return graph.compile()

    def run(self, context: Dict[str, Any], budget: Dict[str, Any], *, started_at=None) -> OrchestrationGraphState:
        self.registry.ordered()  # Reject invalid graphs before advice or dispatch.
        with workflow_window(budget, context, started_at=started_at):
            return self.graph.invoke(
                {"context": context, "budget": budget, "records": [], "latest_results": {}},
                config={"recursion_limit": max(25, 2 * len(self.registry.describe()) + 5)},
            )

    def _plan(self, state: OrchestrationGraphState) -> Dict[str, Any]:
        context = state.get("context") or {}
        context_order = getattr(self.decision_policy, "order_for_context", None)
        pending_agents = (
            context_order(self.registry, context)
            if callable(context_order)
            else self.decision_policy.order(self.registry)
        )
        if not self.advisor:
            return {"pending_agents": pending_agents, "advice": {}}
        dependencies = {name: set(_dependencies(self.registry, name, context)) for name in pending_agents}
        if {"hpo_agent", "data_processing_agent"} <= dependencies.keys() and not context.get("resume_experiment_id"):
            dependencies["hpo_agent"].add("data_processing_agent")
        # A topological order is unique precisely when every adjacent pair has an edge.
        has_choice = any(a not in dependencies[b] for a, b in zip(pending_agents, pending_agents[1:]))
        if not has_choice or type(self.decision_policy) is not OrchestrationDecisionPolicy:
            return {"pending_agents": pending_agents, "advice": {"status": "no_scheduling_choice"}}
        plan_context = {**context, "default_order": pending_agents,
                        "dependencies": {k: sorted(v) for k, v in dependencies.items()}}
        try:
            advice = self.advisor(self.registry.describe(), plan_context)
            if not isinstance(advice, dict):
                raise ValueError("coordination advisor must return an object")
            proposed = advice.get("suggested_order", [])
            status = "keep_order"
            if not isinstance(proposed, list) or advice.get("advice_error"):
                status = "rejected"
            elif proposed and proposed != pending_agents:
                if (not all(isinstance(name, str) for name in proposed)
                        or sorted(proposed) != sorted(pending_agents)
                        or not advice.get("diagnostics")
                        or any(not dependencies[name].issubset(proposed[:idx]) for idx, name in enumerate(proposed))):
                    status = "rejected"
                else:
                    pending_agents = list(proposed)
                    status = "applied"
            advice = {**advice, "status": status, "effective_order": pending_agents}
        except Exception as exc:
            advice = {"status": "rejected", "advice_error": str(exc), "effective_order": pending_agents}
        return {"pending_agents": pending_agents, "advice": advice}

    @staticmethod
    def _select_agent(state: OrchestrationGraphState) -> Dict[str, Any]:
        pending = list(state.get("pending_agents") or [])
        if not pending:
            return {"route": "complete", "current_agent": None}
        return {
            "route": "dispatch",
            "current_agent": pending[0],
            "pending_agents": pending[1:],
        }

    def _dispatch(self, state: OrchestrationGraphState) -> Dict[str, Any]:
        agent_type = str(state["current_agent"])
        registration = self.registry.get(agent_type)
        action = registration.actions[0]
        request = self.request_factory(dict(state.get("context") or {}), dict(state.get("budget") or {}))
        request.action = action
        latest = dict(state.get("latest_results") or {})
        dependencies = _dependencies(self.registry, agent_type, state.get("context") or {})
        blocked = [name for name in dependencies if latest.get(name, {}).get("status") != "success"]
        if blocked:
            now = datetime.now().isoformat()
            record = TaskExecutionRecord(
                agent_type, action, request.to_dict(),
                {"status": "failed", "request_id": request.request_id,
                 "error": "upstream dependencies did not succeed",
                 "summary": {"dispatch_status": "blocked", "blocked_by": blocked}},
                now, now,
            )
        else:
            record = self.dispatcher.dispatch(agent_type, request)
        records = list(state.get("records") or [])
        records.append(record)
        latest[agent_type] = record.result
        context = dict(state.get("context") or {})
        context["previous_results"] = latest
        if record.status == "success" and agent_type in {"data_processing_agent", "hpo_agent"}:
            summary = record.result.get("summary") or {}
            if summary.get("data_handoff"):
                context["data_handoff"] = summary["data_handoff"]
            if agent_type == "hpo_agent" and summary.get("hpo_feedback"):
                context["hpo_feedback"] = summary["hpo_feedback"]
        return {"records": records, "latest_results": latest, "context": context}

    def _complete(self, state: OrchestrationGraphState) -> Dict[str, Any]:
        decision = self.completion_policy.evaluate(state.get("records") or [])
        return {"completion": decision.to_dict()}


__all__ = [
    "CoordinationAdvisor",
    "OrchestrationDecisionPolicy",
    "OrchestrationGraphState",
    "OrchestrationWorkflow",
    "RequestFactory",
]
