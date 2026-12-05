# Student Project Proposal Evaluator — Multi-Agent System (RAG + A2A + CrewAI + LangGraph HITL + n8n)

A production-grade, multi-agent academic proposal evaluation platform built with **Python 3.11+**, **Pydantic v2**, **ChromaDB**, **Agent-to-Agent (A2A) JSON-RPC 2.0**, **CrewAI**, **LangGraph + SQLite Checkpointing**, **FastAPI**, **Streamlit**, and **n8n**.

---

## 1. Problem Statement & Real-World Motivation

University AI & Data Science departments evaluate dozens of capstone project proposals each semester against three separate policy documents:
1. **Academic & Technical Rubric** (`data/docs/project_rubric.md`)
2. **Lab Compute & Funding Catalog** (`data/docs/lab_resource_catalog.md`)
3. **Departmental Ethics & Eligibility Guidelines** (`data/docs/department_guidelines.md`)

Single-prompt LLM reviewers routinely miss numerical policy traps (e.g., an oversized 5-student team, unapproved cloud A100 GPUs exceeding INR 10,000, or missing quantitative metrics) or silently average away hard compliance violations when technical merit looks strong.

This system solves that by separating specialist concerns across **grounded RAG**, an **independent A2A microservice**, a **3-agent CrewAI deliberation committee** with explicit **conflict preservation**, and a **persistent LangGraph Human-in-the-Loop (HITL)** mentor approval gate wired into **n8n** for automated audit logging and email dispatch.

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    User["Student / n8n Webhook (/webhook/proposal-submit)"] --> Orch["FastAPI Orchestrator (:8000)"]
    UI["Streamlit Mentor Console (:8501)"] <--> Orch
    Orch --> Graph["LangGraph StateGraph + SqliteSaver"]

    Graph --> A2AClient["A2A Client (Agent Card Discovery)"]
    A2AClient -->|"GET /.well-known/agent.json & POST /a2a"| A2AServer["A2A Budget Specialist (:8001)"]
    A2AServer -->|"source_filter=lab_resource_catalog.md"| Chroma["ChromaDB CitationRAGStore"]
    A2AClient -->|"Persist Wire Trace"| Evidence["evidence/a2a_exchange_*.json"]

    Graph --> Crew["CrewAI Sequential Deliberation"]
    Crew --> Analyst["Proposal Analyst (Guidelines + Rubric RAG)"]
    Crew --> Tech["Technical Reviewer (Rubric RAG)"]
    Crew --> Chair["Conflict Resolution & Evaluation Chair"]
    Analyst --> Chroma
    Tech --> Chroma

    Crew --> HITL["LangGraph interrupt() — human_mentor_gate"]
    HITL -->|"MentorDecision via /review"| Dispatch["node_dispatch_to_n8n"]
    Dispatch -->|"POST /webhook/proposal-approved"| N8N["n8n Workflow"]
    N8N --> Audit["evidence/n8n_approved_evaluations.jsonl"]
    N8N --> Email["SMTP Send Evaluation Email"]
```

---

## 3. Agent Roles & Conflict Resolution Matrix

| Agent / Component | Protocol / Runtime | Grounded Policy Source | Responsibility | Conflict / Failure Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Budget & Resource Specialist** | Standalone A2A HTTP + JSON-RPC 2.0 (`:8001`) | `lab_resource_catalog.md` | Enforces INR 10,000 cap, A100/H100 rules (< INR 3,000), and paid LLM API cap (< INR 1,500). Recommends free RTX 3060 lab nodes. | Returns `REJECT` with exact citations; if `:8001` is unreachable, LangGraph applies a safe fallback `REJECT` and forces mentor escalation. |
| **Proposal Analyst** | CrewAI Agent (`src/agents/crew.py`) | `department_guidelines.md`, `project_rubric.md` | Validates team size (2–4 students), IEC/PII/CCTV ethics compliance, and flags vague/missing metrics or datasets. | Sets `guideline_compliant=False`, `team_size_valid=False`, or populates `missing_evidence`. |
| **Technical Reviewer** | CrewAI Agent (`src/agents/crew.py`) | `project_rubric.md` | Scores novelty (< 6/10 for trivial CRUD), architecture feasibility on RTX 3060, and >= 2 quantitative metrics. | Outputs `APPROVE`, `CONDITIONAL_APPROVE`, or `REJECT` with `score_out_of_10`. |
| **Conflict Resolution Chair** | CrewAI Agent (`context=[analyst, technical]`) | All 3 specialist reports | Synthesizes all reports and deduplicates `[source \| section \| Page N]` citations. | Never drops hard violations; sets `conflict_detected=True`, preserves constraints, and lists `actionable_conditions`. |
| **Human Mentor Gate** | LangGraph `interrupt()` + `SqliteSaver` | Full `review_packet` | Pauses execution persistently in SQLite until a faculty mentor submits `MentorDecision`. | Side-effect-free on resume; transitions to `FINALIZED_{DECISION}` and triggers n8n. |

---

## 4. Setup & Configuration

### Prerequisites
- Python **3.11+** (tested on Python 3.13)
- An API key for **Gemini** (`GEMINI_API_KEY`), **OpenAI** (`OPENAI_API_KEY`), or a local **Ollama** server

### Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Environment Variables (`.env`)
Copy `.env.example` to `.env` and fill in your credentials:
```powershell
Copy-Item .env.example .env
```

Key variables in `.env`:
- `LLM_PROVIDER=gemini` (supports `gemini`, `openai`, `ollama`)
- `LLM_MODEL=gemini/gemini-3.5-flash-lite`
- `GEMINI_API_KEY=...`
- `A2A_BUDGET_AGENT_URL=http://127.0.0.1:8001`
- `ORCHESTRATOR_URL=http://127.0.0.1:8000`
- `N8N_RESULT_WEBHOOK_URL=http://localhost:5678/webhook/proposal-approved`

> **Security Reminder:** Never commit `.env` to version control. `.gitignore` already excludes `.env`, `.venv/`, `data/chroma_index/`, and `data/langgraph_checkpoints.db*`.

---

## 5. Multi-Terminal Run Instructions

Open **three terminals** in the project root with `.venv` activated:

**Terminal 1 — Standalone A2A Budget Specialist (`:8001`)**
```powershell
python -m uvicorn src.a2a_budget_server.server:app --host 127.0.0.1 --port 8001
```

**Terminal 2 — FastAPI LangGraph Orchestrator (`:8000`)**
```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 3 — Streamlit Faculty Mentor Console (`:8501`)**
```powershell
streamlit run app/streamlit_app.py --server.port 8501
```

### Running Automated Verification Tests
```powershell
# Stage 1: Section- & Page-Aware RAG Retrieval
python tests/test_stage1_rag.py

# Stage 2: Standalone A2A Discovery & JSON-RPC Audit
python tests/test_stage2_a2a.py

# Stage 3: CrewAI + LangGraph SQLite HITL Pause/Resume
python tests/test_stage3_graph.py
```

### Sample Test Payloads (`data/proposals/`)
- `data/proposals/sample_conflict_proposal.json` — 5-student team + 2x A100 GPUs + GPT-4o API (INR 28,500) + CCTV without IEC clearance (triggers inter-agent conflict & HITL escalation).
- `data/proposals/sample_missing_evidence.json` — Vague metrics (`"We will check accuracy later"`) and empty `dataset_and_ethics` (triggers `missing_evidence` escalation).
- `data/proposals/sample_clean_approve.json` — 3-student team, de-identified datasets, quantitative metrics, and INR 0 lab RTX 3060 compute.

---

## 6. n8n Import & Real Email Verification Guide

1. Start n8n locally (`npx n8n` or Docker on port `5678`).
2. In the n8n UI, choose **Import from File** and select `n8n/proposal_evaluator_workflow.json`.
3. Configure your SMTP credentials on the **Send Evaluation Email** node (`n8n-nodes-base.emailSend`).
4. Toggle the workflow **Active**.
5. **Flow A** listens at `POST http://localhost:5678/webhook/proposal-submit` and forwards proposals to `http://127.0.0.1:8000/api/v1/proposals/submit`.
6. **Flow B** listens at `POST http://localhost:5678/webhook/proposal-approved` (called automatically by `node_dispatch_to_n8n` after mentor approval), appends an audit record to `evidence/n8n_approved_evaluations.jsonl`, and emails the student.

---

## 7. Assignment Evidence Checklist

| Evidence Artifact | Location / How to Capture |
| :--- | :--- |
| **A2A Wire Exchange (Agent Card + JSON-RPC 2.0)** | Automatically saved to `evidence/a2a_exchange_<proposal_id>.json` and viewable in Streamlit's **A2A Protocol Wire Inspector**. |
| **n8n Post-Approval Audit Log** | Appended to `evidence/n8n_approved_evaluations.jsonl` by Flow B in `n8n/proposal_evaluator_workflow.json`. |
| **RAG Section/Page Citation Verification** | Output of `python tests/test_stage1_rag.py` showing `[source \| section \| Page N]` headers. |
| **HITL Pause & Resume Proof** | Output of `python tests/test_stage3_graph.py` + Streamlit Tab 2 screenshots before and after `MentorDecision`. |
