"""Share an absolute wall deadline across nested synchronous workflow calls."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time


class ResourceBudgetExhausted(RuntimeError):
    """The current resource allowance prevents further work."""


wall_deadline = ContextVar("workflow_wall_deadline", default=None)


def positive_limit(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


@contextmanager
def workflow_window(budget, context, *, started_at=None):
    profile = context.get("resource_profile") or {}
    limits = [positive_limit(budget.get("max_wall_seconds"), "max_wall_seconds")]
    limits.extend(positive_limit(profile.get(k), k) for k in ("max_wall_seconds", "wall_seconds", "wall_seconds_remaining"))
    seconds = min((n for n in limits if n is not None), default=None)
    deadline = wall_deadline.get()
    if seconds is not None:
        end = (time.time() if started_at is None else started_at) + seconds
        deadline = min(deadline, end) if deadline is not None else end
    token = wall_deadline.set(deadline)
    try:
        yield
    finally:
        wall_deadline.reset(token)


def remaining_wall_seconds():
    deadline = wall_deadline.get()
    if deadline is None:
        return None
    remaining = deadline - time.time()
    if remaining <= 0:
        raise ResourceBudgetExhausted("resource_budget_exhausted: max_wall_seconds_reached")
    return remaining
