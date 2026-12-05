"""Async A2A client with Agent Card discovery and wire-trace persistence."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx

from src.config.settings import get_settings
from src.models.schemas import BudgetReport, ProposalSubmission


async def consult_budget_specialist_a2a(
    proposal: ProposalSubmission,
    base_url: Optional[str] = None,
    evidence_dir: Optional[Path] = None,
) -> Tuple[BudgetReport, Dict[str, Any]]:
    """Discover the Budget Specialist via A2A Agent Card and run a budget audit.

    Args:
        proposal: Validated student project proposal submission.
        base_url: Optional override for ``settings.A2A_BUDGET_AGENT_URL``.
        evidence_dir: Optional directory for saving raw A2A wire transcripts.

    Returns:
        Tuple of ``(BudgetReport, exchange_record)``.
    """
    settings = get_settings()
    resolved_base = (base_url or settings.A2A_BUDGET_AGENT_URL).rstrip("/")
    card_url = f"{resolved_base}/.well-known/agent.json"

    async with httpx.AsyncClient(timeout=45.0) as client:
        # 1. Agent Card Discovery
        card_resp = await client.get(card_url)
        card_resp.raise_for_status()
        agent_card: Dict[str, Any] = card_resp.json()

        rpc_url = agent_card.get("url") or f"{resolved_base}/a2a"

        # 2. Construct JSON-RPC 2.0 tasks/send payload
        rpc_request: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/send",
            "params": {
                "id": f"task-{proposal.proposal_id}",
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "type": "data",
                            "data": {
                                "proposal_id": proposal.proposal_id,
                                "requested_resources": proposal.requested_resources,
                                "estimated_budget_inr": proposal.estimated_budget_inr,
                            },
                        }
                    ],
                },
            },
        }

        # 3. Execute JSON-RPC 2.0 POST
        rpc_resp = await client.post(rpc_url, json=rpc_request)
        rpc_resp.raise_for_status()
        jsonrpc_response: Dict[str, Any] = rpc_resp.json()

    # 4. Persist raw wire exchange for auditability
    safe_id = proposal.proposal_id.replace("/", "_").replace("\\", "_")
    target_dir = evidence_dir or Path("evidence")
    target_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = target_dir / f"a2a_exchange_{safe_id}.json"

    exchange_record: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "agent_card": agent_card,
        "jsonrpc_request": rpc_request,
        "jsonrpc_response": jsonrpc_response,
    }
    evidence_path.write_text(json.dumps(exchange_record, indent=2), encoding="utf-8")

    if "error" in jsonrpc_response:
        err = jsonrpc_response["error"]
        raise RuntimeError(
            f"A2A JSON-RPC error {err.get('code')}: {err.get('message')} ({err.get('data')})"
        )

    result = jsonrpc_response.get("result", {})
    artifacts = result.get("artifacts", [])
    if not artifacts or not artifacts[0].get("parts"):
        raise ValueError("A2A response missing result.artifacts[0].parts.")

    report_data = artifacts[0]["parts"][0].get("data")
    if not isinstance(report_data, dict):
        raise ValueError("A2A response artifact part missing 'data' dictionary.")

    validated_report = BudgetReport.model_validate(report_data)
    return validated_report, exchange_record
