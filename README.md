# Capstone Arbiter — Student Project Proposal Evaluator (MAS + RAG)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20%2B%20SQLite-orange)
![CrewAI](https://img.shields.io/badge/Agents-CrewAI-purple)
![A2A Protocol](https://img.shields.io/badge/Protocol-A2A%20JSON--RPC%202.0-green)
![n8n](https://img.shields.io/badge/Automation-n8n-red)

A production-grade, multi-agent academic proposal evaluation platform built with **Python 3.11+**, **Pydantic v2**, **ChromaDB**, **Agent-to-Agent (A2A) JSON-RPC 2.0**, **CrewAI**, **LangGraph + SQLite Checkpointing**, **FastAPI**, **Streamlit**, and **n8n**.

---

## 1. Problem Statement & Real-World Motivation

University AI & Data Science departments evaluate dozens of capstone project proposals each semester against three distinct policy sources:
1. **Academic & Technical Rubric** (`data/docs/project_rubric.md`)
2. **Lab Compute & Funding Catalog** (`data/docs/lab_resource_catalog.md`)
3. **Departmental Ethics & Eligibility Guidelines** (`data/docs/department_guidelines.md`)

Single-prompt LLM reviewers routinely miss numerical policy traps (e.g., an oversized 5-student team, cloud A100 GPUs exceeding the INR 10,000 grant cap, or missing quantitative evaluation metrics) or silently average away hard compliance violations when technical merit looks strong.

**Capstone Arbiter** solves this by separating specialist responsibilities across **section- and page-cited RAG**, an **independent cross-process A2A microservice**, a **3-agent CrewAI deliberation committee** with explicit **constraint preservation**, and a **persistent LangGraph Human-in-the-Loop (HITL)** mentor approval gate integrated with **n8n** for audit logging and verified email delivery.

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
    N8N --> Email["SMTP Real Inbox Delivery"]
```

---

## 3. Agent Roles & Conflict Resolution Matrix

| Agent / Component | Protocol / Runtime | Grounded Policy Source | Core Responsibility | Conflict / Failure Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Budget & Resource Specialist** | Standalone A2A HTTP + JSON-RPC 2.0 (`:8001`) | `lab_resource_catalog.md` | Enforces INR 10,000 grant cap, A100/H100 rules (< INR 3,000), and paid LLM API cap (< INR 1,500). Recommends free lab RTX 3060 workstations. | Returns `REJECT` with exact citations; if `:8001` is unreachable, LangGraph applies a safe fallback `REJECT` and forces mentor escalation. |
| **Proposal Analyst** | CrewAI Agent (`src/agents/crew.py`) | `department_guidelines.md`, `project_rubric.md` | Validates team size (2–4 students), IEC/PII/CCTV ethics compliance, and flags vague/missing metrics or datasets. | Sets `guideline_compliant=False`, `team_size_valid=False`, or populates `missing_evidence`. |
| **Technical Reviewer** | CrewAI Agent (`src/agents/crew.py`) | `project_rubric.md` | Scores problem novelty (< 6/10 for trivial CRUD), architecture feasibility on RTX 3060, and >= 2 quantitative metrics. | Outputs `APPROVE`, `CONDITIONAL_APPROVE`, or `REJECT` with `score_out_of_10`. |
| **Conflict Resolution Chair** | CrewAI Agent (`context=[analyst, technical]`) | All 3 specialist reports | Synthesizes all reports and deduplicates `[source \| section \| Page N]` citations. | Never drops hard violations; sets `conflict_detected=True`, preserves constraints, and lists `actionable_conditions`. |
| **Human Mentor Gate** | LangGraph `interrupt()` + `SqliteSaver` | Full `review_packet` | Pauses execution persistently in SQLite until a faculty mentor submits `MentorDecision`. | Side-effect-free on resume; transitions to `FINALIZED_{DECISION}` and triggers n8n. |

---

## 4. Repository Structure

```text
├── .env.example                          # Environment variable template (no real secrets)
├── .gitignore                            # Excludes .env, .venv/, ChromaDB, and SQLite DBs
├── requirements.txt                      # Pinned Python dependencies
├── start_all.ps1                         # Automated 3-service launcher & health checker
├── data/
│   ├── docs/
│   │   ├── project_rubric.md             # Academic grading rubric (Sections & Pages)
│   │   ├── lab_resource_catalog.md       # Hardware, cloud GPU & INR budget rules
│   │   └── department_guidelines.md      # Team size, ethics & plagiarism rules
│   └── proposals/
│       ├── sample_conflict_proposal.json # Triggers Technical vs. Budget/Guideline conflict
│       ├── sample_missing_evidence.json  # Triggers missing evaluation metrics escalation
│       └── sample_clean_approve.json     # Passes all constraints cleanly
├── evidence/                             # A2A wire transcripts, n8n logs & verification screenshots
├── n8n/
│   └── proposal_evaluator_workflow.json  # Exported n8n workflow (webhook + audit + email)
├── src/
│   ├── config/                           # Pydantic settings & provider-agnostic LLM factory
│   ├── models/                           # Strict Pydantic v2 schemas & citation models
│   ├── rag/                              # Section- and page-aware ChromaDB retriever
│   ├── a2a_budget_server/                # Standalone A2A server (:8001) & JSON-RPC client
│   ├── agents/                           # CrewAI agents & sequential synthesis tasks
│   ├── graph/                            # LangGraph workflow, SQLite checkpointer & interrupt()
│   └── api/                              # FastAPI orchestrator (:8000)
├── app/
│   └── streamlit_app.py                  # Faculty Mentor HITL approval dashboard (:8501)
└── tests/
    ├── test_stage1_rag.py                # Verifies section/page citation retrieval
    ├── test_stage2_a2a.py                # Verifies cross-process A2A card & JSON-RPC task
    └── test_stage3_graph.py              # Verifies LangGraph SQLite HITL pause & resume
```

---

## 5. Setup & Configuration

### Prerequisites
* **Python 3.11+** (tested on Python 3.13)
* **Node.js 18.17+ / 20+** (for local `n8n`)
* An API key for **Gemini** (`GEMINI_API_KEY`), **OpenAI** (`OPENAI_API_KEY`), or a local **Ollama** instance

### Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Environment Variables (`.env`)
Copy `.env.example` to `.env` and populate your credentials:
```powershell
Copy-Item .env.example .env
```

| Variable | Description | Example |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | Active LLM backend (`gemini`, `openai`, `ollama`) | `gemini` |
| `LLM_MODEL` | LiteLLM / CrewAI model identifier | `gemini/gemini-3.5-flash-lite` |
| `GEMINI_API_KEY` | API key when using Gemini | `your_gemini_api_key_here` |
| `OPENAI_API_KEY` | API key when using OpenAI | `your_openai_api_key_here` |
| `OLLAMA_BASE_URL` | Local Ollama endpoint (if `LLM_PROVIDER=ollama`) | `http://localhost:11434` |
| `A2A_BUDGET_AGENT_URL` | Standalone A2A specialist server URL | `http://127.0.0.1:8001` |
| `ORCHESTRATOR_URL` | FastAPI orchestrator URL | `http://127.0.0.1:8000` |
| `N8N_RESULT_WEBHOOK_URL` | n8n post-approval webhook endpoint | `http://localhost:5678/webhook/proposal-approved` |

> **Security Reminder:** Never commit `.env` or real SMTP/API credentials to GitHub. `.gitignore` automatically excludes `.env`, `.venv/`, `data/chroma_index/`, and `data/langgraph_checkpoints.db*`.

---

## 6. Run Instructions

### Option A: Automated Multi-Service Launcher (Recommended)
With local `n8n start` running, launch and health-check all three Python services in one command:
```powershell
.\start_all.ps1
```
Stop all three services cleanly when finished:
```powershell
.\start_all.ps1 -Stop
```

### Option B: Manual 3-Terminal Startup
Open **three terminals** in the repository root with `.venv` activated:

* **Terminal 1 — Standalone A2A Budget Specialist (`:8001`)**
  ```powershell
  python -m uvicorn src.a2a_budget_server.server:app --host 127.0.0.1 --port 8001
  ```
* **Terminal 2 — FastAPI LangGraph Orchestrator (`:8000`)**
  ```powershell
  python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
  ```
* **Terminal 3 — Streamlit Faculty Mentor Console (`:8501`)**
  ```powershell
  streamlit run app/streamlit_app.py --server.port 8501
  ```

### Running Stage Verification Tests
```powershell
python tests/test_stage1_rag.py    # Stage 1: Section- & Page-Aware RAG Retrieval
python tests/test_stage2_a2a.py    # Stage 2: Standalone A2A Discovery & JSON-RPC Audit
python tests/test_stage3_graph.py  # Stage 3: CrewAI + LangGraph SQLite HITL Pause/Resume
```

### Sample Test Payloads (`data/proposals/`)
* `data/proposals/sample_conflict_proposal.json` — 5-student team + 2x A100 GPUs + GPT-4o API (INR 28,500) + CCTV scraping without IEC clearance (triggers inter-agent conflict & HITL escalation).
* `data/proposals/sample_missing_evidence.json` — Vague metrics (`"We will check accuracy later"`) and empty `dataset_and_ethics` (triggers `missing_evidence` escalation).
* `data/proposals/sample_clean_approve.json` — 3-student team, de-identified datasets, quantitative metrics, and INR 0 lab RTX 3060 compute.

---

## 7. n8n Workflow & Real Email Verification

1. Start n8n locally (`npm install -g n8n` then `n8n start`) and open `http://localhost:5678`.
2. Click **Import from File** and select `n8n/proposal_evaluator_workflow.json`.
3. Configure your SMTP / Gmail App Password credentials on the **Send Evaluation Email** node (`n8n-nodes-base.emailSend`) and set **From Email** to your sender address.
4. Click **Publish** to activate both production webhooks:
   * **Flow A (`POST http://localhost:5678/webhook/proposal-submit`):** Receives submissions and forwards them to `http://127.0.0.1:8000/api/v1/proposals/submit`.
   * **Flow B (`POST http://localhost:5678/webhook/proposal-approved`):** Triggered automatically by `node_dispatch_to_n8n` after mentor approval; logs the evaluation to `evidence/n8n_approved_evaluations.jsonl` and dispatches the formatted report to the student's inbox.

---

## 8. Assignment Evidence Checklist

| Requirement | Artifact / Proof Location |
| :--- | :--- |
| **RAG Section & Page Citations** | Output of `python tests/test_stage1_rag.py` and Streamlit Tab 2 showing `[source \| section \| Page N]` headers. |
| **Real Cross-Process A2A Exchange** | Auto-persisted wire transcript at `evidence/a2a_exchange_<proposal_id>.json` + screenshot of `http://127.0.0.1:8001/.well-known/agent.json`. |
| **Conflict Handling & Constraint Preservation** | Synthesized evaluation for `sample_conflict_proposal.json` preserving Technical `APPROVE` alongside Budget `REJECT` and Team Size rules (`evidence/conflict_resolution.png`). |
| **Human-in-the-Loop Approval / Rejection** | Output of `python tests/test_stage3_graph.py` + Streamlit Mentor Console screenshots before and after `MentorDecision` (`evidence/hitl_approval.png`). |
| **n8n Execution & Audit Record** | Completed green execution screenshot in n8n (`evidence/n8n_execution.png`) + appended JSONL entry in `evidence/n8n_approved_evaluations.jsonl`. |
| **Verified Test Inbox Email Receipt** | Screenshot of the actual delivered email inside the recipient test inbox (`evidence/received_email.png`). |