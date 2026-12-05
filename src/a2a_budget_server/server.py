"""Standalone A2A-compliant HTTP/JSON-RPC 2.0 Budget & Resource Specialist server."""

import json
import uuid
from typing import Any, Dict, Optional, Tuple

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.config.llm_factory import extract_json_object, get_crewai_llm
from src.config.settings import get_settings
from src.models.schemas import BudgetReport
from src.rag.store import CitationRAGStore

app = FastAPI(
    title="Department Budget & Resource Specialist (A2A)",
    version="1.0.0",
)

_rag_store: Optional[CitationRAGStore] = None


def get_rag_store() -> CitationRAGStore:
    """Lazily initialize and return the singleton CitationRAGStore."""
    global _rag_store
    if _rag_store is None:
        _rag_store = CitationRAGStore()
    return _rag_store


def _build_agent_card() -> Dict[str, Any]:
    """Build the A2A Agent Card payload."""
    settings = get_settings()
    base_url = settings.A2A_BUDGET_AGENT_URL.rstrip("/")
    return {
        "name": "Department Budget & Resource Specialist",
        "description": (
            "Audits student project hardware, cloud GPU, and API requests "
            "against lab_resource_catalog.md via A2A."
        ),
        "url": f"{base_url}/a2a",
        "version": "1.0.0",
        "protocolVersion": "0.3.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
        },
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "audit-project-budget",
                "name": "Audit Project Budget & Resources",
                "description": (
                    "Audits requested hardware, cloud GPUs, and API costs "
                    "against lab_resource_catalog.md."
                ),
                "tags": ["budget", "gpu", "hardware", "rag"],
            }
        ],
    }


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Optional[Any] = None,
) -> JSONResponse:
    """Construct a standard JSON-RPC 2.0 error response."""
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return JSONResponse(
        status_code=200,
        content={"jsonrpc": "2.0", "id": req_id, "error": err},
    )


def _extract_budget_payload(params: Dict[str, Any]) -> Tuple[str, float, str]:
    """Extract (requested_resources, estimated_budget_inr, proposal_id) from A2A params."""
    message = params.get("message")
    if not isinstance(message, dict):
        raise ValueError("params.message must be an object.")

    parts = message.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("params.message.parts must be a non-empty list.")

    merged: Dict[str, Any] = {}
    for part in parts:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type") or part.get("kind")
        if part_type == "data" and isinstance(part.get("data"), dict):
            merged.update(part["data"])
        elif part_type == "text" and isinstance(part.get("text"), str):
            try:
                parsed_text = json.loads(part["text"])
                if isinstance(parsed_text, dict):
                    merged.update(parsed_text)
            except json.JSONDecodeError:
                if "requested_resources" not in merged:
                    merged["requested_resources"] = part["text"]

    requested_resources = merged.get("requested_resources")
    estimated_budget = merged.get("estimated_budget_inr")
    proposal_id = str(merged.get("proposal_id") or params.get("id") or uuid.uuid4())

    if not isinstance(requested_resources, str) or not requested_resources.strip():
        raise ValueError("Missing or invalid 'requested_resources' in message parts.")
    if estimated_budget is None:
        raise ValueError("Missing 'estimated_budget_inr' in message parts.")

    try:
        budget_float = float(estimated_budget)
    except (TypeError, ValueError) as exc:
        raise ValueError("'estimated_budget_inr' must be a valid number.") from exc

    if budget_float < 0:
        raise ValueError("'estimated_budget_inr' must be >= 0.")

    return requested_resources.strip(), budget_float, proposal_id


def _run_budget_audit(
    requested_resources: str,
    estimated_budget_inr: float,
) -> BudgetReport:
    """Retrieve grounded catalog context and run LLM budget audit with 1 retry."""
    store = get_rag_store()
    grounded_context = store.format_grounded_context(
        f"{requested_resources} budget INR {estimated_budget_inr} cloud GPU API",
        source_filter="lab_resource_catalog.md",
        top_k=3,
    )

    schema_json = json.dumps(BudgetReport.model_json_schema(), indent=2)
    base_prompt = (
        "You are the Department Budget & Resource Specialist.\n"
        "Audit the student project's requested resources and estimated budget ONLY "
        "against the grounded policy passages below from `lab_resource_catalog.md`.\n\n"
        "Strict Policy Rules to Enforce:\n"
        "1. Maximum departmental grant is INR 10,000 per team. Requests above INR 10,000 "
        "without external sponsorship proof MUST receive verdict='REJECT' and "
        "approved_budget_inr <= 10000.\n"
        "2. Cloud A100/H100 GPUs are disallowed unless pre-approved under INR 3,000.\n"
        "3. Paid proprietary LLM APIs above INR 1,500 total are disallowed.\n"
        "4. When hardware/cloud/API rules are violated, recommend on-premise NVIDIA RTX 3060 "
        "(12 GB VRAM, INR 0) workstations and open-weight/free-tier alternatives.\n"
        "5. Include exact `citations` with `source`, `section`, `page`, and `quote` "
        "matching the `[source | section | Page N]` headers in the context.\n\n"
        f"Grounded Policy Context:\n{grounded_context}\n\n"
        f"Student Request:\n"
        f"- requested_resources: {requested_resources}\n"
        f"- estimated_budget_inr: {estimated_budget_inr}\n\n"
        f"Respond with ONLY a valid JSON object matching this Pydantic schema:\n{schema_json}"
    )

    llm = get_crewai_llm(temperature=0.1)
    last_error: Optional[Exception] = None
    prompt = base_prompt

    for attempt in range(2):
        raw_response = llm.call([{"role": "user", "content": prompt}])
        raw_text = raw_response if isinstance(raw_response, str) else str(raw_response)
        try:
            json_str = extract_json_object(raw_text)
            return BudgetReport.model_validate_json(json_str)
        except (ValueError, ValidationError) as exc:
            last_error = exc
            if attempt == 0:
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Previous output failed JSON/schema validation with error:\n{exc}\n"
                    "Return ONLY a single valid JSON object with no markdown or extra text."
                )

    raise ValueError(f"Failed to parse valid BudgetReport after retry: {last_error}")


@app.get("/.well-known/agent.json")
async def get_agent_card() -> Dict[str, Any]:
    """Serve the A2A Agent Card at the standard well-known path."""
    return _build_agent_card()


@app.get("/.well-known/agent-card.json")
async def get_agent_card_alias() -> Dict[str, Any]:
    """Serve the A2A Agent Card at the A2A v0.3 well-known alias path."""
    return _build_agent_card()


@app.post("/a2a")
async def handle_a2a_rpc(request: Request) -> JSONResponse:
    """Handle A2A JSON-RPC 2.0 ``tasks/send`` and ``message/send`` requests."""
    try:
        payload = await request.json()
    except Exception as exc:
        return _jsonrpc_error(None, -32700, "Parse error", str(exc))

    if not isinstance(payload, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request", "Body must be a JSON object.")

    req_id = payload.get("id")
    if payload.get("jsonrpc") != "2.0" or req_id is None:
        return _jsonrpc_error(
            req_id,
            -32602,
            "Invalid params",
            "Request must include jsonrpc='2.0' and a non-null id.",
        )

    method = payload.get("method")
    if method not in {"tasks/send", "message/send"}:
        return _jsonrpc_error(
            req_id,
            -32601,
            "Method not found",
            f"Unsupported method '{method}'. Expected 'tasks/send' or 'message/send'.",
        )

    params = payload.get("params")
    if not isinstance(params, dict):
        return _jsonrpc_error(req_id, -32602, "Invalid params", "'params' must be an object.")

    try:
        requested_resources, estimated_budget_inr, proposal_id = _extract_budget_payload(params)
    except ValueError as exc:
        return _jsonrpc_error(req_id, -32602, "Invalid params", str(exc))

    try:
        report = _run_budget_audit(requested_resources, estimated_budget_inr)
    except Exception as exc:
        return _jsonrpc_error(req_id, -32603, "Internal error", str(exc))

    task_id = str(params.get("id") or proposal_id)
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "id": task_id,
                "status": {"state": "completed"},
                "artifacts": [
                    {
                        "parts": [
                            {
                                "type": "data",
                                "data": report.model_dump(),
                            }
                        ]
                    }
                ],
            },
        },
    )


if __name__ == "__main__":
    uvicorn.run("src.a2a_budget_server.server:app", host="127.0.0.1", port=8001, reload=False)
