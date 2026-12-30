"""Specialized recovery agents with isolated decision responsibilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, ClassVar
from uuid import uuid4

from app.guardrails import apply_policy_guard, enforce_merchant_action_veto
from app.learner import estimate_uplift
from app.models import RecoveryCase
from app.risk_engine import evaluate_execution_risk


def _mapping(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    return dict(value) if isinstance(value, Mapping) else {}


def _case_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    nested = payload.get("recovery_case")
    return _mapping(nested) if nested is not None else dict(payload)


def _constraints(payload: Mapping[str, Any]) -> dict[str, Any]:
    constraints = _mapping(payload.get("merchant_constraints"))
    constraints.setdefault("merchant_budget", 0.0)
    constraints.setdefault("merchant_budget_spent", 0.0)
    constraints.setdefault("merchant_budget_exhausted", False)
    constraints.setdefault("max_incentive", 0.0)
    constraints.setdefault("max_contacts", 1)
    constraints.setdefault("contacts_used", 0)
    constraints.setdefault("recovery_window_hours", 48.0)
    constraints.setdefault("offer_ladder", [0, 3, 5, 8, 10])
    constraints.setdefault(
        "allowed_actions",
        ["no_action", "retry", "payment_link", "incentive_link"],
    )
    return constraints


def _candidate_actions(
    payload: Mapping[str, Any],
    constraints: Mapping[str, Any],
) -> list[str]:
    candidates = payload.get("candidate_actions")
    if not isinstance(candidates, (list, tuple, set)):
        candidates = constraints.get("allowed_actions", [])
    return [str(action) for action in candidates]


def _recovery_case(payload: Mapping[str, Any]) -> RecoveryCase:
    case = _case_payload(payload)
    event_time = case.get("event_time")
    if not isinstance(event_time, datetime):
        event_time = datetime.now(timezone.utc)
    return RecoveryCase(
        case_id=str(case.get("case_id") or uuid4()),
        merchant_id=str(case.get("merchant_id") or "autonomous-router"),
        transaction_id=(
            str(case["transaction_id"]) if case.get("transaction_id") else None
        ),
        customer_id=str(case.get("customer_id") or "anonymous"),
        amount=max(float(case.get("amount") or 0.0), 0.0),
        case_age_hours=max(float(case.get("case_age_hours") or 0.0), 0.0),
        attempt_count=max(int(case.get("attempt_count") or 1), 1),
        payment_method=str(case.get("payment_method") or "card").lower(),
        error_code=str(case.get("error_code") or "NO_ATTEMPT"),
        error_source=str(case.get("error_source") or "NO_ATTEMPT"),
        error_reason=str(case.get("error_reason") or "NO_ATTEMPT"),
        failure_class=str(case.get("failure_class") or "network_timeout"),
        customer_segment=str(case.get("customer_segment") or "low_intent"),
        event_time=event_time,
    )


def _base_context(
    payload: Mapping[str, Any],
    case: RecoveryCase,
    constraints: dict[str, Any],
    permitted_actions: set[str],
) -> dict[str, Any]:
    return {
        "amount": float(case.amount),
        "case_age_hours": float(case.case_age_hours),
        "merchant_budget": float(constraints["merchant_budget"]),
        "error_code": case.error_code,
        "error_source": case.error_source,
        "error_reason": case.error_reason,
        "failure_class": case.failure_class,
        "customer_segment": case.customer_segment,
        "integrity_status": str(payload.get("integrity_status") or "TRUSTED").upper(),
        "merchant_constraints": constraints,
        "candidate_actions": sorted(permitted_actions),
        "permitted_actions": sorted(permitted_actions),
        "offer_ladder": list(constraints["offer_ladder"]),
        "max_incentive": float(constraints["max_incentive"]),
        "recovery_window_hours": float(constraints["recovery_window_hours"]),
    }


def _action_metrics(estimate: Mapping[str, Any], action: str) -> dict[str, Any]:
    actions = estimate.get("actions", {})
    metrics = actions.get(action, {}) if isinstance(actions, Mapping) else {}
    return dict(metrics) if isinstance(metrics, Mapping) else {}


class BaseRecoveryAgent(ABC):
    """Contract for one isolated recovery decision capability."""

    @abstractmethod
    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return a JSON-serializable, side-effect-free action recommendation."""


class SafeNoActionAgent(BaseRecoveryAgent):
    """Fail closed when routing or specialist execution cannot be trusted."""

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        del payload
        return {
            "agent": type(self).__name__,
            "recommended_action": "no_action",
            "final_action": "no_action",
            "expected_lift": 0.0,
            "expected_incremental_revenue": 0.0,
            "recommended_tier": 0,
            "discount_cost": 0.0,
            "execution_status": "not_executed",
            "reason_codes": ["AUTONOMOUS_ROUTING_FAILED_SAFE_CLOSED"],
        }


class IncentiveAgent(BaseRecoveryAgent):
    """Use causal lift and policy controls for price-sensitive recovery intent."""

    action_scope: ClassVar[frozenset[str]] = frozenset(
        {"no_action", "payment_link", "incentive_link"}
    )

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        case = _recovery_case(payload)
        constraints = _constraints(payload)
        candidates = set(_candidate_actions(payload, constraints))
        permitted = set(
            self.action_scope & set(constraints["allowed_actions"]) & candidates
        )
        permitted.add("no_action")
        context = _base_context(payload, case, constraints, permitted)

        try:
            estimate = estimate_uplift(context)
        except (RuntimeError, ValueError) as exc:
            return {
                "agent": type(self).__name__,
                "recommended_action": "no_action",
                "final_action": "no_action",
                "expected_lift": 0.0,
                "expected_incremental_revenue": 0.0,
                "recommended_tier": 0,
                "discount_cost": 0.0,
                "execution_status": "not_executed",
                "reason_codes": ["CAUSAL_MODEL_UNAVAILABLE_SAFE_FALLBACK"],
                "diagnostic": type(exc).__name__,
            }

        recommended_action = str(estimate.get("recommended_action") or "no_action")
        recommended_tier = int(estimate.get("recommended_tier") or 0)
        discount_cost = float(estimate.get("discount_cost") or 0.0)
        context.update(
            {
                "recommended_tier": recommended_tier,
                "discount_cost": discount_cost,
                "guardrail_reason_codes": [],
            }
        )
        integrity_status = str(context["integrity_status"])
        guarded_action = apply_policy_guard(
            recommended_action,
            case,
            integrity_status,
            context,
        )
        final_action = enforce_merchant_action_veto(
            guarded_action,
            constraints,
            permitted,
        )
        if final_action != "incentive_link":
            recommended_tier = 0
            discount_cost = 0.0

        selected_metrics = _action_metrics(estimate, final_action)
        expected_lift = float(selected_metrics.get("causal_lift") or 0.0)
        expected_revenue = float(
            selected_metrics.get("expected_incremental_revenue") or 0.0
        )
        if final_action == "no_action":
            expected_lift = 0.0
            expected_revenue = 0.0

        risk = evaluate_execution_risk(
            case,
            incentive_amount=discount_cost,
            merchant_budget=float(constraints["merchant_budget"]),
            integrity_status=integrity_status,
            scenario_id=None,
        )
        reasons = list(context["guardrail_reason_codes"])
        reasons.extend(code for code in risk.reason_codes if code not in reasons)
        return {
            "agent": type(self).__name__,
            "recommended_action": recommended_action,
            "final_action": final_action,
            "expected_lift": expected_lift,
            "expected_incremental_revenue": max(expected_revenue, 0.0),
            "recommended_tier": recommended_tier,
            "discount_cost": discount_cost,
            "execution_status": (
                "pending_human_review"
                if risk.requires_human_review and final_action != "no_action"
                else "ready_for_execution"
                if final_action not in {"no_action", "suppress"}
                else "not_executed"
            ),
            "reason_codes": reasons,
        }


class SmartRetryAgent(BaseRecoveryAgent):
    """Route infrastructure failures to a deterministic zero-cost retry."""

    action_scope: ClassVar[frozenset[str]] = frozenset(
        {"no_action", "retry", "payment_link"}
    )

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        case = _recovery_case(payload)
        constraints = _constraints(payload)
        candidates = set(_candidate_actions(payload, constraints))
        permitted = set(
            self.action_scope & set(constraints["allowed_actions"]) & candidates
        )
        permitted.add("no_action")
        context = _base_context(payload, case, constraints, permitted)
        context.update(
            {
                "recommended_tier": 0,
                "discount_cost": 0.0,
                "guardrail_reason_codes": [],
            }
        )
        integrity_status = str(context["integrity_status"])
        guarded_action = apply_policy_guard("retry", case, integrity_status, context)
        final_action = enforce_merchant_action_veto(
            guarded_action,
            constraints,
            permitted,
        )
        reasons = list(context["guardrail_reason_codes"])
        if final_action == "retry":
            reasons.append("INFRASTRUCTURE_FAILURE_ZERO_COST_RETRY")
        return {
            "agent": type(self).__name__,
            "recommended_action": "retry",
            "final_action": final_action,
            "expected_lift": 0.0,
            "expected_incremental_revenue": 0.0,
            "recommended_tier": 0,
            "discount_cost": 0.0,
            "execution_status": (
                "ready_for_execution"
                if final_action not in {"no_action", "suppress"}
                else "not_executed"
            ),
            "reason_codes": reasons,
        }
