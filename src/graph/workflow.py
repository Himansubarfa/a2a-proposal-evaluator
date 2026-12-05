"""LangGraph stateful workflow with A2A delegation, CrewAI deliberation, and HITL."""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.a2a_budget_server.client import consult_budget_specialist_a2a
from src.agents.crew import run_evaluation_crew
from src.config.settings import get_settings
from src.graph.state import ProposalEvaluationState
from src.models.schemas import BudgetReport, MentorDecision, ProposalSubmission
from src.rag.store import CitationRAGStore

_rag_store: Optional[CitationRAGStore] = None
_compiled_graph: Optional[Any] = None


def _get_rag_store() -> CitationRAGStore:
    """Lazily initialize and return the singleton CitationRAGStore."""
    global _rag_store
    if _rag_store is None:
        _rag_store = CitationRAGStore()
    return _rag_store


def _run_async_coro(coro: Any) -> Any:
    """Execute an async coroutine safely whether or not an event loop is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def node_consult_a2a_budget(state: ProposalEvaluationState) -> Dict[str, Any]:
    """Call the standalone A2A Budget Specialist microservice with fault tolerance."""
    proposal = ProposalSubmission.model_validate(state["proposal"])

    try:
        budget_report, wire_trace = _run_async_coro(consult_budget_specialist_a2a(proposal))
        return {
            "a2a_budget_report": budget_report.model_dump(),
            "a2a_wire_trace": wire_trace,
            "a2a_error": None,
        }
    except Exception as exc:
        error_msg = str(exc)
        fallback_report = BudgetReport(
            verdict="REJECT",
            approved_budget_inr=0.0,
            requested_budget_inr=proposal.estimated_budget_inr,
            policy_violations=[
                f"A2A Budget Specialist unreachable or failed: {error_msg}"
            ],
            recommended_alternatives=[
                "Verify A2A Budget Specialist service on port 8001 or perform manual budget review."
            ],
            citations=[],
        )
        return {
            "a2a_budget_report": fallback_report.model_dump(),
            "a2a_wire_trace": None,
            "a2a_error": error_msg,
        }


def node_crewai_deliberation(state: ProposalEvaluationState) -> Dict[str, Any]:
    """Run the 3-agent CrewAI deliberation and compute deterministic escalation reasons."""
    proposal = ProposalSubmission.model_validate(state["proposal"])
    budget_report = BudgetReport.model_validate(state["a2a_budget_report"])
    rag = _get_rag_store()

    analyst_rep, tech_rep, synth_eval = run_evaluation_crew(proposal, budget_report, rag)

    escalation_reasons: List[str] = []
    if state.get("a2a_error"):
        escalation_reasons.append(
            f"A2A Budget Specialist error (fallback REJECT applied): {state['a2a_error']}"
        )
    if analyst_rep.missing_evidence:
        escalation_reasons.append(
            f"Missing evidence flagged: {', '.join(analyst_rep.missing_evidence)}"
        )
    if not analyst_rep.guideline_compliant:
        escalation_reasons.append("Proposal failed departmental guideline compliance.")
    if not analyst_rep.team_size_valid:
        escalation_reasons.append("Team size is outside the permitted 2-4 student limit.")
    if not analyst_rep.ethics_compliant:
        escalation_reasons.append("Data privacy or IEC ethics compliance issue detected.")
    if synth_eval.conflict_detected:
        escalation_reasons.append(
            f"Inter-agent conflict detected: {synth_eval.conflict_summary}"
        )
    if budget_report.verdict != tech_rep.verdict:
        escalation_reasons.append(
            f"Specialist verdict mismatch: Budget={budget_report.verdict} vs Technical={tech_rep.verdict}"
        )
    escalation_reasons.append("Mandatory human mentor sign-off required.")

    return {
        "analyst_report": analyst_rep.model_dump(),
        "technical_report": tech_rep.model_dump(),
        "synthesized_evaluation": synth_eval.model_dump(),
        "escalation_reasons": escalation_reasons,
        "requires_human_approval": True,
        "final_status": "AWAITING_MENTOR_APPROVAL",
    }


def node_human_mentor_gate(state: ProposalEvaluationState) -> Dict[str, Any]:
    """Side-effect-free HITL gate pausing execution in SQLite until mentor decision."""
    review_packet = {
        "thread_id": state["thread_id"],
        "proposal_id": state["proposal"].get("proposal_id"),
        "title": state["proposal"].get("title"),
        "escalation_reasons": state.get("escalation_reasons", []),
        "synthesized_evaluation": state.get("synthesized_evaluation"),
        "a2a_budget_report": state.get("a2a_budget_report"),
    }
    raw_decision = interrupt(review_packet)
    decision = MentorDecision.model_validate(raw_decision)

    return {
        "mentor_decision": decision.model_dump(),
        "requires_human_approval": False,
        "final_status": f"FINALIZED_{decision.decision}",
    }


def node_dispatch_to_n8n(state: ProposalEvaluationState) -> Dict[str, Any]:
    """Dispatch finalized evaluation and mentor decision to the n8n webhook."""
    settings = get_settings()
    webhook_url = settings.N8N_RESULT_WEBHOOK_URL

    synth_eval = state.get("synthesized_evaluation") or {}
    payload = {
        "thread_id": state["thread_id"],
        "final_status": state.get("final_status"),
        "proposal": state.get("proposal"),
        "synthesized_evaluation": synth_eval,
        "citations": synth_eval.get("all_citations", []),
        "mentor_decision": state.get("mentor_decision"),
    }

    dispatched = False
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(webhook_url, json=payload)
            dispatched = 200 <= resp.status_code < 300
    except Exception:
        dispatched = False

    return {"n8n_dispatched": dispatched}


def build_proposal_graph(db_path: Optional[str] = None) -> Any:
    """Build and compile the LangGraph StateGraph with SQLite checkpointing."""
    settings = get_settings()
    resolved_db = Path(db_path or settings.SQLITE_CHECKPOINT_DB)
    resolved_db.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(resolved_db), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()

    builder = StateGraph(ProposalEvaluationState)
    builder.add_node("consult_a2a_budget", node_consult_a2a_budget)
    builder.add_node("crewai_deliberation", node_crewai_deliberation)
    builder.add_node("human_mentor_gate", node_human_mentor_gate)
    builder.add_node("dispatch_to_n8n", node_dispatch_to_n8n)

    builder.add_edge(START, "consult_a2a_budget")
    builder.add_edge("consult_a2a_budget", "crewai_deliberation")
    builder.add_edge("crewai_deliberation", "human_mentor_gate")
    builder.add_edge("human_mentor_gate", "dispatch_to_n8n")
    builder.add_edge("dispatch_to_n8n", END)

    return builder.compile(checkpointer=checkpointer)


def get_compiled_graph() -> Any:
    """Return the singleton compiled LangGraph workflow."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_proposal_graph()
    return _compiled_graph
