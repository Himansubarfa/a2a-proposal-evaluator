"""LangGraph state definition for the Student Project Proposal Evaluator."""

from typing import Any, Dict, List, Optional, TypedDict


class ProposalEvaluationState(TypedDict):
    """Persistent state tracked across all LangGraph nodes and HITL interrupts."""

    thread_id: str
    proposal: Dict[str, Any]
    a2a_budget_report: Optional[Dict[str, Any]]
    a2a_wire_trace: Optional[Dict[str, Any]]
    a2a_error: Optional[str]
    analyst_report: Optional[Dict[str, Any]]
    technical_report: Optional[Dict[str, Any]]
    synthesized_evaluation: Optional[Dict[str, Any]]
    escalation_reasons: List[str]
    requires_human_approval: bool
    mentor_decision: Optional[Dict[str, Any]]
    final_status: str
    n8n_dispatched: bool
