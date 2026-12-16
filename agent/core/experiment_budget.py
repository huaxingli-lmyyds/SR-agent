"""One persistent allowance for all AutoML actions, including failed evaluations."""
from __future__ import annotations

import json
import math

from agent.core.deadlines import ResourceBudgetExhausted
from agent.core.experiment_plan import safe_id
from agent.hpo.resources import CampaignResourceBudget

COUNTS = ("training_runs", "evaluations", "actions")
RESOURCES = (*COUNTS, "gpu_seconds", "wall_seconds")


def allocation(value: dict) -> dict:
    if set(value) - set(RESOURCES):
        raise ValueError("unknown resource allocation field")
    result = {key: value.get(key, 0) for key in RESOURCES}
    for key, number in result.items():
        if isinstance(number, bool) or not isinstance(number, int | float) or not math.isfinite(number) or number < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        if key in COUNTS and type(number) is not int:
            raise ValueError(f"{key} must be an integer")
    return result


class ExperimentBudget(CampaignResourceBudget):
    """The inherited OS lock protects both the action journal and the resource ledger.

    Child Campaign costs are settled here once, by event ID; reports must not add
    parent and child totals. Unknown interrupted costs consume their entire grant.
    Executors must enforce the returned wall/GPU slice while it is running.
    """

    def __init__(self, path, *, limits, confirmation_reserve=None, resume=False, clock=None):
        for key in ("max_training_runs", "max_evaluations", "max_actions"):
            number = limits.get(key)
            if type(number) is not int or number < (1 if key == "max_actions" else 0):
                raise ValueError(f"{key} requires an explicit nonnegative integer limit")
        reserve = allocation(confirmation_reserve or {})
        super().__init__(path, limits=limits, resume=resume, clock=clock)
        try:
            caps = {key: limits[f"max_{key}"] for key in COUNTS}
            caps["gpu_seconds"] = self.data["limits"]["max_gpu_hours"] * 3600 if self.data["limits"]["max_gpu_hours"] is not None else None
            caps["wall_seconds"] = self.data["limits"]["max_wall_seconds"]
            if caps["wall_seconds"] is None or caps["gpu_seconds"] is None:
                raise ValueError("AutoML requires explicit GPU-hour and wall-time limits")
            if any(reserve[k] > caps[k] for k in RESOURCES):
                raise ValueError("confirmation reserve exceeds total budget")
            if resume:
                if self.data["action_limits"] != caps or self.data["confirmation_reserve"] != reserve:
                    raise ValueError("cannot change AutoML budgets or confirmation reserve on resume")
                for event_id, event in list(self.data["actions"].items()):
                    if event["status"] == "running":
                        if event.get("worker"):
                            from agent.runners.stage_pool import terminate_owned
                            terminate_owned(event["worker"])
                        result_path = self.path.parent / "actions" / event_id / "result.json"
                        if result_path.is_file():
                            result = json.loads(result_path.read_text(encoding="utf-8"))
                            self.settle(event_id, result["cost"], status=result["status"], estimated=result.get("cost_estimated", False))
                        elif event.get("nested_campaign") and any((result_path.parent / "hpo" / "campaign_resources").glob("*.json")):
                            # The child has its own durable stage ledger. Retain the original
                            # grant and deadline until recovery settles this same action.
                            continue
                        else:
                            self.settle(event_id, event["grant"], status="interrupted", estimated=True)
            else:
                self.data.update(action_limits=caps, confirmation_reserve=reserve, actions={})
                self._save()
        except BaseException:
            self.close()
            raise

    def available(self, *, confirmation=False) -> dict:
        snapshot = self.snapshot()
        values = dict(self.data["action_limits"])
        for event in self.data["actions"].values():
            used = event["grant"] if event["status"] == "running" else event["cost"]
            for key in (*COUNTS, "gpu_seconds"):
                values[key] -= used[key]
        values["wall_seconds"] = snapshot["wall_seconds_remaining"]
        for key in RESOURCES:
            if not confirmation:
                values[key] -= self.data["confirmation_reserve"][key]
            values[key] = max(0, values[key])
        return values

    def reserve(self, event_id: str, requested: dict, *, confirmation=False, nested_campaign=False) -> dict:
        safe_id(event_id)
        if event_id in self.data["actions"]:
            raise ValueError("action already journaled; reuse its result or create a distinct retry")
        grant = allocation(requested)
        if grant["actions"] != 1 or grant["wall_seconds"] <= 0:
            raise ValueError("each action needs one action slot and a positive wall-time ceiling")
        self.check()
        free = self.available(confirmation=confirmation)
        exceeded = [key for key in RESOURCES if grant[key] > free[key]]
        if exceeded:
            raise ResourceBudgetExhausted(f"action exceeds remaining budget: {', '.join(exceeded)}")
        event = {"status": "running", "grant": grant, "started_at": self.clock(),
                 "confirmation": confirmation, "deadline_epoch": self.clock() + grant["wall_seconds"]}
        if nested_campaign:
            event["nested_campaign"] = True
        self.data["actions"][event_id] = event
        self._save()
        return dict(event)

    def settle(self, event_id: str, cost: dict, *, status="completed", estimated=False) -> dict:
        event = self.data["actions"][event_id]
        if event["status"] != "running":
            return dict(event)
        actual = allocation(cost)
        actual["actions"] = 1
        event.update(status=status, cost=actual, estimated=estimated, finished_at=self.clock(),
                     overrun=[key for key in RESOURCES if actual[key] > event["grant"][key]])
        self.data["gpu_seconds"] += actual["gpu_seconds"]
        self._save()
        return dict(event)

    def attach_action_worker(self, event_id, owner):
        self.data["actions"][event_id]["worker"] = owner
        self._save()

    def snapshot(self):
        result = super().snapshot()
        events = self.data.get("actions", {})
        result.update({key: sum((e.get("cost") or e["grant"])[key] for e in events.values()) for key in COUNTS})
        result["cost_may_be_incomplete"] |= any(e.get("estimated") for e in events.values())
        return result
