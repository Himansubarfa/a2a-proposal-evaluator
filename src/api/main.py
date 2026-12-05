"""FastAPI Orchestrator exposing REST endpoints for proposal submission and HITL review."""

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from fastapi import FastAPI, HTTPException
from langgraph.types import Command

from src.config.settings import get_settings
from src.graph.workflow import get_compiled_graph
from src.models.schemas import MentorDecision, ProposalSubmission

app = FastAPI(
    title="Student Project Proposal Evaluator — Orchestrator",
    version="1.0.0",
)


def _get_index_conn() -> sqlite3.Connection:
    """Return a SQLite connection to the shared checkpoint DB and ensure proposal_index exists."""
    settings = get_settings()
    db_path = Path(settings.SQLITE_CHECKPOINT_DB)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS proposal_index (
            thread_id TEXT PRIMARY KEY,
            proposal_id TEXT NOT NULL,
            title TEXT NOT NULL,
            student_email TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _upsert_index(
    thread_id: str,
    proposal_id: str,
    title: str,
    student_email: str,
    status: str,
) -> None:
    """Insert or update a proposal thread entry in the SQLite index table."""
    now = datetime.now(timezone.utc).isoformat()
    with _get_index_conn() as conn:
        conn.execute(
            """
            INSERT INTO proposal_index (
                thread_id, proposal_id, title, student_email, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (thread_id, proposal_id, title, student_email, status, now, now),
        )
        conn.commit()


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Basic liveness probe."""
    return {"status": "ok"}


@app.post("/api/v1/proposals/submit")
def submit_proposal(proposal: ProposalSubmission) -> Dict[str, Any]:
    """Submit a student proposal and run the workflow until the HITL mentor gate."""
    thread_id = f"{proposal.proposal_id}-{uuid.uuid4().hex[:8]}"
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": thread_id}}

    _upsert_index(
        thread_id=thread_id,
        proposal_id=proposal.proposal_id,
        title=proposal.title,
        student_email=proposal.student_email,
        status="IN_PROGRESS",
    )

    initial_state: Dict[str, Any] = {
        "thread_id": thread_id,
        "proposal": proposal.model_dump(),
        "a2a_budget_report": None,
        "a2a_wire_trace": None,
        "a2a_error": None,
        "analyst_report": None,
        "technical_report": None,
        "synthesized_evaluation": None,
        "escalation_reasons": [],
        "requires_human_approval": False,
        "mentor_decision": None,
        "final_status": "IN_PROGRESS",
        "n8n_dispatched": False,
    }

    result = graph.invoke(initial_state, config=config)
    status = result.get("final_status", "AWAITING_MENTOR_APPROVAL")

    _upsert_index(
        thread_id=thread_id,
        proposal_id=proposal.proposal_id,
        title=proposal.title,
        student_email=proposal.student_email,
        status=status,
    )

    return {
        "thread_id": thread_id,
        "status": status,
        "escalation_reasons": result.get("escalation_reasons", []),
        "synthesized_evaluation": result.get("synthesized_evaluation"),
        "a2a_budget_report": result.get("a2a_budget_report"),
    }


@app.get("/api/v1/proposals")
def list_proposals() -> List[Dict[str, Any]]:
    """List all submitted proposal threads, titles, statuses, and timestamps."""
    with _get_index_conn() as conn:
        rows = conn.execute(
            """
            SELECT thread_id, proposal_id, title, student_email, status, created_at, updated_at
            FROM proposal_index
            ORDER BY created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


@app.get("/api/v1/proposals/{thread_id}")
def get_proposal_state(thread_id: str) -> Dict[str, Any]:
    """Fetch next_nodes and full persisted LangGraph state for a thread."""
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail=f"Proposal thread '{thread_id}' not found.",
        )

    return {
        "thread_id": thread_id,
        "next_nodes": list(snapshot.next),
        "state": snapshot.values,
    }


@app.post("/api/v1/proposals/{thread_id}/review")
def submit_mentor_review(thread_id: str, decision: MentorDecision) -> Dict[str, Any]:
    """Resume a paused proposal thread with a MentorDecision and dispatch to n8n."""
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail=f"Proposal thread '{thread_id}' not found.",
        )

    if not snapshot.next:
        raise HTTPException(
            status_code=409,
            detail=f"Proposal thread '{thread_id}' is already finalized.",
        )

    result = graph.invoke(Command(resume=decision.model_dump()), config=config)
    final_status = result.get("final_status", f"FINALIZED_{decision.decision}")

    proposal_data = result.get("proposal", {})
    _upsert_index(
        thread_id=thread_id,
        proposal_id=proposal_data.get("proposal_id", ""),
        title=proposal_data.get("title", ""),
        student_email=proposal_data.get("student_email", ""),
        status=final_status,
    )

    return {
        "thread_id": thread_id,
        "final_status": final_status,
        "n8n_dispatched": result.get("n8n_dispatched", False),
        "mentor_decision": result.get("mentor_decision"),
        "state": result,
    }


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=False)
