"""LangGraph workflow for deterministic dataset processing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from .contracts import QualityPolicy
from .feedback import consultation_opportunity, normalize_feedback
from .scope import bind_evaluation_scope
from .service import (
    build_processing_plan,
    execute_plan,
    infer_dataset_spec,
    profile_dataset,
    profile_from_dict,
    plan_from_dict,
    result_from_dict,
    publish_dataset_version,
)

DataStrategyAdvisor = Callable[[Dict[str, Any]], Dict[str, Any]]


class DataProcessingGraphState(TypedDict, total=False):
    training_exclusion_pairs: str
    dataset_uri: str
    dataset_type: str
    task_type: str
    target_goal: str
    output_path: str
    requested_operations: list[Dict[str, Any]]
    quality_policy: Dict[str, Any]
    profile: Dict[str, Any]
    advice: Dict[str, Any]
    hpo_feedback: Dict[str, Any]
    consultation_mode: str
    decision: Dict[str, Any]
    plan: Dict[str, Any]
    results: list[Dict[str, Any]]
    published_version: Dict[str, Any]
    status: str
    error: Optional[str]
    route: str


MAX_OPERATIONS = 20


def _requested_operations(
    state: DataProcessingGraphState,
) -> list[Dict[str, Any]]:
    """Bound and label explicit and LLM-advised operations."""

    explicit = [
        (item, False)
        for item in state.get("requested_operations") or []
        if isinstance(item, dict) and item.get("operation")
    ]
    advised = [
        (item, True)
        for item in (state.get("advice") or {}).get(
            "suggested_operations", []
        )
        if isinstance(item, dict) and item.get("operation")
    ]
    return [
        {
            "operation": str(item["operation"]),
            "parameters": dict(item.get("parameters") or {}),
            "reason": str(item.get("reason") or ""),
            "_advisory": advisory,
        }
        for item, advisory in (explicit + advised)[:MAX_OPERATIONS]
    ]


class DataProcessingWorkflow:
    """Inspect, plan, execute, validate, and publish through LangGraph."""

    def __init__(
        self,
        *,
        strategy_advisor: Optional[DataStrategyAdvisor] = None,
        preparation_cache: Optional[Path] = None,
    ) -> None:
        self.strategy_advisor = strategy_advisor
        self.preparation_cache = preparation_cache
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(DataProcessingGraphState)
        graph.add_node("inspect", self._inspect)
        graph.add_node("advise", self._advise)
        graph.add_node("plan", self._build_plan)
        graph.add_node("execute", self._execute)
        graph.add_node("publish", self._publish)
        graph.add_node("fail", self._fail)
        graph.add_edge(START, "inspect")
        graph.add_edge("inspect", "advise")
        graph.add_edge("advise", "plan")
        graph.add_edge("plan", "execute")
        graph.add_conditional_edges(
            "execute",
            lambda state: state["route"],
            {"publish": "publish", "fail": "fail"},
        )
        graph.add_edge("publish", END)
        graph.add_edge("fail", END)
        return graph.compile()

    def run(self, state: DataProcessingGraphState) -> DataProcessingGraphState:
        consultation_opportunity(state)  # Validate configuration before processing.
        return self.graph.invoke(state)

    def _inspect(self, state: DataProcessingGraphState) -> Dict[str, Any]:
        dataset = infer_dataset_spec(
            state["dataset_uri"],
            dataset_type=state.get("dataset_type", "auto"),
            task_type=state.get("task_type", "generic"),
        )
        policy = QualityPolicy.for_task(
            dataset.task_type, state.get("quality_policy")
        )
        exclusion_pairs = state.get("training_exclusion_pairs")
        protocol = Path(dataset.source_uri) / "prepared_protocol.json"
        if protocol.is_file():
            from .preparation import prepared_data_reference

            prepared = prepared_data_reference(dataset.source_uri)
            dataset.metadata["prepared_data"] = prepared
            exclusion_pairs = str(protocol.parent / "training_exclusion_pairs.txt")
            if "expected_sample_rates" not in (state.get("quality_policy") or {}):
                policy.expected_sample_rates = [prepared["sample_rate"]]
        bind_evaluation_scope(dataset, exclusion_pairs)
        preparation = next((item for item in state.get("requested_operations") or []
                            if item.get("operation") == "prepare_speaker_dataset"), None)
        if preparation:
            from .preparation import inspect_preparation
            from .scope import validate_mutation_scope

            validate_mutation_scope(dataset)
            dataset.metadata["preparation_inspection"] = inspect_preparation(
                dataset.source_uri, preparation.get("parameters"))
        return {"profile": profile_dataset(dataset, policy).to_dict(), "quality_policy": policy.to_dict(),
                "hpo_feedback": normalize_feedback(state.get("hpo_feedback"), state["dataset_uri"])}

    def _advise(self, state: DataProcessingGraphState) -> Dict[str, Any]:
        opportunity = consultation_opportunity(state)
        if self.strategy_advisor is None:
            return {"advice": {}, "decision": {**opportunity, "status": "disabled"}}
        if not opportunity["should_consult"]:
            return {"advice": {}, "decision": {**opportunity, "status": "skipped"}}
        try:
            advice = self.strategy_advisor(dict(state))
            if not isinstance(advice, dict):
                raise ValueError("data advisor must return an object")
        except Exception as exc:
            advice = {"advice_error": f"{type(exc).__name__}: {exc}"}
        return {"advice": dict(advice or {}), "decision": {
            **opportunity, "status": "failed" if "advice_error" in advice else "completed"}}

    def _build_plan(self, state: DataProcessingGraphState) -> Dict[str, Any]:
        requested = _requested_operations(state)
        plan = build_processing_plan(
            profile_from_dict(state["profile"]),
            state.get("target_goal", ""),
            requested,
            QualityPolicy.from_dict(state["quality_policy"]),
        )
        return {"plan": plan.to_dict()}

    def _execute(self, state: DataProcessingGraphState) -> Dict[str, Any]:
        output_root = Path(state["output_path"]).parent / "processed" / uuid4().hex
        results = execute_plan(
            plan_from_dict(state["plan"]),
            output_root=output_root,
            initial_profile=profile_from_dict(state["profile"]),
            preparation_cache=self.preparation_cache,
        )
        route = (
            "fail"
            if not results
            or any(item.status == "failed" for item in results)
            else "publish"
        )
        error = next(
            (item.error for item in results if item.status == "failed"),
            None,
        )
        return {
            "results": [item.to_dict() for item in results],
            "route": route,
            "error": error,
        }

    def _publish(self, state: DataProcessingGraphState) -> Dict[str, Any]:
        version = publish_dataset_version(
            plan_from_dict(state["plan"]).dataset,
            [result_from_dict(item) for item in state["results"]],
            Path(state["output_path"]),
        )
        return {
            "published_version": version.to_dict(),
            "status": "success",
            "error": None,
        }

    @staticmethod
    def _fail(state: DataProcessingGraphState) -> Dict[str, Any]:
        return {
            "status": "failed",
            "error": state.get("error") or "data processing failed",
        }


__all__ = [
    "DataProcessingGraphState",
    "DataProcessingWorkflow",
    "DataStrategyAdvisor",
]
