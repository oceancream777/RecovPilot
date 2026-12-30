"""Autonomous recovery orchestration with deterministic audit output."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any, Protocol

from agents.router import HybridRouter, RoutingDecision
from agents.subagents import SafeNoActionAgent

logger = logging.getLogger(__name__)


class RecoveryRouter(Protocol):
    def route(self, payload: Mapping[str, Any]) -> RoutingDecision: ...


def process_webhook_autonomously(
    payload: Mapping[str, Any],
    *,
    router: RecoveryRouter | None = None,
) -> dict[str, Any]:
    """Classify a webhook and execute the isolated recovery decision agent."""
    active_router = router or HybridRouter()
    routing = active_router.route(payload)
    selected_agent = type(routing.agent).__name__
    try:
        result = routing.agent.execute(payload)
    except Exception as exc:
        logger.exception("Recovery sub-agent failed; action was suppressed.")
        result = SafeNoActionAgent().execute(payload)
        result["reason_codes"].append("SUBAGENT_EXECUTION_FAILED_SAFE_CLOSED")
        result["failed_agent"] = selected_agent
        result["diagnostic"] = type(exc).__name__
    action = str(result.get("final_action") or "no_action")
    expected_lift = float(result.get("expected_lift") or 0.0)
    audit_trail = (
        f"Router selected {selected_agent} via {routing.path}. "
        f"Agent executed action: {action} with Expected Lift: {expected_lift:.6f}."
    )
    response = {
        **result,
        "router_path": routing.path,
        "router_intent": routing.agent_intent,
        "router_confidence": routing.confidence,
        "router_rationale": routing.rationale,
        "audit_trail": audit_trail,
    }
    json.dumps(response, allow_nan=False)
    logger.info(audit_trail)
    return response
