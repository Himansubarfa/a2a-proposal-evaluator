"""Stage 2 integration test for the standalone A2A Budget Specialist microservice."""

import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.a2a_budget_server.client import consult_budget_specialist_a2a
from src.config.settings import get_settings
from src.models.schemas import ProposalSubmission


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP connection succeeds on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _wait_for_server(base_url: str, timeout_s: float = 15.0) -> None:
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


async def _verify_a2a_exchange(base_url: str) -> None:
    """Verify Agent Card discovery, JSON-RPC error handling, and live A2A budget audit."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        # 1. Verify Agent Card endpoints
        for path in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
            resp = await client.get(f"{base_url}{path}")
            assert resp.status_code == 200, f"GET {path} returned {resp.status_code}"
            card = resp.json()
            assert card["name"] == "Department Budget & Resource Specialist"
            assert card["protocolVersion"] == "0.3.0"
            assert card["url"].endswith("/a2a")
            assert card["capabilities"] == {"streaming": False, "pushNotifications": False}
            assert any(s.get("id") == "audit-project-budget" for s in card.get("skills", []))

        # 2. Verify JSON-RPC error codes (-32601 & -32602)
        bad_method = await client.post(
            f"{base_url}/a2a",
            json={"jsonrpc": "2.0", "id": "err-1", "method": "tasks/unknown", "params": {}},
        )
        assert bad_method.json()["error"]["code"] == -32601

        bad_params = await client.post(
            f"{base_url}/a2a",
            json={"jsonrpc": "2.0", "id": "err-2", "method": "tasks/send", "params": {}},
        )
        assert bad_params.json()["error"]["code"] == -32602

    print("Agent Card discovery and JSON-RPC validation checks passed.")

    # 3. Call consult_budget_specialist_a2a() with an over-budget proposal
    proposal = ProposalSubmission(
        proposal_id="STAGE2-TEST-001",
        title="Large-Scale Multimodal Campus Assistant",
        student_email="team1@university.edu",
        team_members=["Alice", "Bob", "Charlie"],
        problem_statement="Automate campus lab troubleshooting using multimodal LLMs.",
        proposed_architecture="Fine-tune 70B model on cloud GPUs and route queries to GPT-4o.",
        dataset_and_ethics="Synthetic lab FAQ dataset; no PII collected.",
        evaluation_metrics="F1-score >= 0.85 and p95 latency <= 400ms on held-out test set.",
        requested_resources="2x NVIDIA A100 cloud GPUs + GPT-4o API",
        estimated_budget_inr=28500.0,
    )

    budget_report, exchange = await consult_budget_specialist_a2a(proposal)
    assert budget_report.verdict == "REJECT", f"Expected REJECT, got {budget_report.verdict}"
    assert len(budget_report.citations) >= 1, "Expected at least 1 grounded citation."
    assert budget_report.approved_budget_inr <= 10000.0

    evidence_file = Path("evidence") / f"a2a_exchange_{proposal.proposal_id}.json"
    assert evidence_file.exists(), f"Missing evidence file: {evidence_file}"
    assert "agent_card" in exchange
    assert "jsonrpc_request" in exchange
    assert "jsonrpc_response" in exchange

    print(f"A2A Budget Verdict: {budget_report.verdict}")
    print(f"Approved Budget: INR {budget_report.approved_budget_inr}")
    print(f"Citations: {len(budget_report.citations)}")
    print(f"Evidence saved to: {evidence_file}")
    print("Stage 2 A2A integration test passed.")


def run_stage2_test() -> None:
    """Spawn temporary A2A server if port 8001 is closed, run test, and clean up."""
    settings = get_settings()
    base_url = settings.A2A_BUDGET_AGENT_URL.rstrip("/")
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
        _wait_for_server(base_url)

    try:
        asyncio.run(_verify_a2a_exchange(base_url))
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def test_stage2_a2a() -> None:
    """Pytest entrypoint for Stage 2 A2A integration test."""
    run_stage2_test()


if __name__ == "__main__":
    run_stage2_test()
