"""Stage 3 end-to-end test for CrewAI deliberation, LangGraph HITL, and FastAPI Orchestrator."""

import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import app
from src.config.settings import get_settings


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP connection succeeds on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _wait_for_server(base_url: str, timeout_s: float = 20.0) -> None:
    """Poll /.well-known/agent.json until the A2A server responds or timeout expires."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url}/.well-known/agent.json", timeout=1.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"A2A server at {base_url} did not become ready within {timeout_s}s.")


def run_stage3_test() -> None:
    """Run full Stage 3 workflow: submit -> interrupt at HITL -> inspect SQLite -> resume."""
    settings = get_settings()
    a2a_base_url = settings.A2A_BUDGET_AGENT_URL.rstrip("/")
    server_proc = None

    if not _is_port_open("127.0.0.1", 8001):
        server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.a2a_budget_server.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8001",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_for_server(a2a_base_url)

    try:
        client = TestClient(app)

        # 1. Submit a conflicting proposal (high technical merit, but 5 members + A100 + INR 28,500)
        conflicting_proposal = {
            "proposal_id": "STAGE3-TEST-001",
            "title": "Real-Time Multilingual Lecture Summarizer with Retrieval Grounding",
            "student_email": "lead@university.edu",
            "team_members": ["Aarav", "Bhavna", "Chirag", "Divya", "Eshan"],
            "problem_statement": (
                "Students struggle to review 90-minute technical lectures across regional accents. "
                "Existing generic ASR tools lack domain terminology grounding. We compare against "
                "Whisper-small baseline on university lecture recordings."
            ),
            "proposed_architecture": (
                "FastAPI backend with streaming Whisper-medium ASR, QLoRA-adapted 7B summarizer "
                "(4-bit quantized, verified < 9 GB VRAM footprint feasible on on-premise RTX 3060 12 GB), "
                "and hybrid BM25 + dense vector indexing over lecture slides."
            ),
            "dataset_and_ethics": (
                "Uses publicly licensed (CC-BY-4.0) NPTEL lecture transcripts (12,500 lecture segments) "
                "and synthetic accent augmentations (3,000 clips); zero PII or private student records collected."
            ),
            "evaluation_metrics": (
                "ROUGE-L >= 0.42, Word Error Rate (WER) <= 8.5%, and p95 end-to-end latency <= 450ms "
                "evaluated via 5-fold cross-validation against the Whisper-small baseline, with fixed "
                "random seeds (seed=42), open evaluation scripts, and failure-case error analysis."
            ),
            "requested_resources": "2x NVIDIA A100 cloud GPUs + GPT-4o API",
            "estimated_budget_inr": 28500.0,
        }

        submit_resp = client.post("/api/v1/proposals/submit", json=conflicting_proposal)
        assert submit_resp.status_code == 200, submit_resp.text
        submit_data = submit_resp.json()

        thread_id = submit_data["thread_id"]
        assert submit_data["status"] == "AWAITING_MENTOR_APPROVAL", submit_data
        assert submit_data["synthesized_evaluation"]["conflict_detected"] is True, submit_data

        # 2. Verify SQLite state persistence via GET /api/v1/proposals/{thread_id}
        state_resp = client.get(f"/api/v1/proposals/{thread_id}")
        assert state_resp.status_code == 200, state_resp.text
        state_payload = state_resp.json()
        assert state_payload["next_nodes"] == ["human_mentor_gate"], state_payload["next_nodes"]

        persisted_state = state_payload["state"]
        assert persisted_state["requires_human_approval"] is True
        assert persisted_state["synthesized_evaluation"]["conflict_detected"] is True
        a2a_timestamp_before = (persisted_state.get("a2a_wire_trace") or {}).get("timestamp_utc")

        # Verify listing endpoint includes this thread
        list_resp = client.get("/api/v1/proposals")
        assert list_resp.status_code == 200
        assert any(item["thread_id"] == thread_id for item in list_resp.json())

        print(f"Paused at HITL gate: thread_id={thread_id}")
        print(f"Conflict detected: {persisted_state['synthesized_evaluation']['conflict_detected']}")
        print(f"Escalation reasons: {persisted_state['escalation_reasons']}")

        # 3. Resume with MentorDecision
        review_payload = {
            "decision": "CONDITIONAL_APPROVE",
            "mentor_name": "Dr. S. Kulkarni",
            "mentor_notes": "Reduce team to 4 and use lab RTX 3060.",
        }
        review_resp = client.post(f"/api/v1/proposals/{thread_id}/review", json=review_payload)
        assert review_resp.status_code == 200, review_resp.text
        review_data = review_resp.json()

        assert review_data["final_status"] == "FINALIZED_CONDITIONAL_APPROVE", review_data
        assert isinstance(review_data["n8n_dispatched"], bool)

        # Verify graph is completed and A2A/CrewAI were NOT re-run
        final_state_resp = client.get(f"/api/v1/proposals/{thread_id}")
        assert final_state_resp.status_code == 200
        final_payload = final_state_resp.json()
        assert final_payload["next_nodes"] == []
        assert final_payload["state"]["final_status"] == "FINALIZED_CONDITIONAL_APPROVE"
        a2a_timestamp_after = (
            (final_payload["state"].get("a2a_wire_trace") or {}).get("timestamp_utc")
        )
        assert a2a_timestamp_before == a2a_timestamp_after, (
            "A2A wire trace timestamp changed on resume — CrewAI/A2A should not re-run!"
        )

        print(f"Resumed & finalized: {review_data['final_status']}")
        print(f"n8n_dispatched: {review_data['n8n_dispatched']}")
        print("Stage 3 end-to-end test passed.")
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def test_stage3_graph() -> None:
    """Pytest entrypoint for Stage 3 end-to-end test."""
    run_stage3_test()


if __name__ == "__main__":
    run_stage3_test()
