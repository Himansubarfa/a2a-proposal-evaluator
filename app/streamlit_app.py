"""Streamlit Faculty Mentor HITL Console for the Student Project Proposal Evaluator."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings

settings = get_settings()
ORCHESTRATOR_BASE = settings.ORCHESTRATOR_URL.rstrip("/")
API_V1_BASE = f"{ORCHESTRATOR_BASE}/api/v1"
A2A_BASE = settings.A2A_BUDGET_AGENT_URL.rstrip("/")

PRESET_FILES = {
    "Conflict Case": PROJECT_ROOT / "data" / "proposals" / "sample_conflict_proposal.json",
    "Missing Evidence Case": PROJECT_ROOT / "data" / "proposals" / "sample_missing_evidence.json",
    "Clean Approval Case": PROJECT_ROOT / "data" / "proposals" / "sample_clean_approve.json",
}


def _load_preset(name: str) -> Dict[str, Any]:
    """Load a sample proposal JSON preset from disk."""
    path = PRESET_FILES[name]
    return json.loads(path.read_text(encoding="utf-8"))


def _check_service_health(url: str) -> bool:
    """Return True if an HTTP GET to the given health/discovery URL returns 200."""
    try:
        resp = httpx.get(url, timeout=2.0)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def _fetch_proposals() -> List[Dict[str, Any]]:
    """Fetch all submitted proposal threads from the Orchestrator."""
    try:
        resp = httpx.get(f"{API_V1_BASE}/proposals", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return []


def _fetch_proposal_state(thread_id: str) -> Optional[Dict[str, Any]]:
    """Fetch full persisted LangGraph state for a thread."""
    try:
        resp = httpx.get(f"{API_V1_BASE}/proposals/{thread_id}", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return None


def _render_citations(citations: List[Dict[str, Any]]) -> None:
    """Render grounded [source | section | Page N] citations cleanly."""
    if not citations:
        st.caption("No citations recorded.")
        return
    for cit in citations:
        header = f"[{cit.get('source', '?')} | {cit.get('section', '?')} | Page {cit.get('page', '?')}]"
        st.markdown(f"- **{header}**  \n  _{cit.get('quote', '')}_")


def _init_session_state() -> None:
    """Initialize Streamlit session state defaults."""
    if "form_preset" not in st.session_state:
        st.session_state.form_preset = _load_preset("Conflict Case")
    if "selected_thread_id" not in st.session_state:
        st.session_state.selected_thread_id = None


def main() -> None:
    """Render the Faculty Mentor HITL Console."""
    st.set_page_config(
        page_title="Capstone Proposal Evaluator — Mentor Console",
        page_icon="🎓",
        layout="wide",
    )
    _init_session_state()

    st.title("🎓 Student Project Proposal Evaluator — Faculty Mentor Console")
    st.caption(
        "Multi-Agent Evaluation System: A2A Budget Specialist (:8001) + "
        "CrewAI Deliberation + LangGraph SQLite HITL (:8000)"
    )

    # ── Sidebar: Service Health & Thread Selector ────────────────────────────
    with st.sidebar:
        st.header("System Health")
        orch_ok = _check_service_health(f"{ORCHESTRATOR_BASE}/health")
        a2a_ok = _check_service_health(f"{A2A_BASE}/.well-known/agent.json")

        st.markdown(
            f"**Orchestrator (`:8000`):** {'🟢 Online' if orch_ok else '🔴 Offline'}"
        )
        st.markdown(
            f"**A2A Budget Agent (`:8001`):** {'🟢 Online' if a2a_ok else '🔴 Offline'}"
        )

        st.divider()
        st.header("Evaluation Threads")
        if st.button("🔄 Refresh Threads", use_container_width=True):
            st.rerun()

        threads = _fetch_proposals()
        if threads:
            options = [t["thread_id"] for t in threads]
            labels = {
                t["thread_id"]: f"{t['proposal_id']} — {t['status']}"
                for t in threads
            }
            default_idx = 0
            if st.session_state.selected_thread_id in options:
                default_idx = options.index(st.session_state.selected_thread_id)

            chosen = st.selectbox(
                "Select Thread",
                options=options,
                index=default_idx,
                format_func=lambda tid: labels.get(tid, tid),
            )
            st.session_state.selected_thread_id = chosen
        else:
            st.info("No proposals submitted yet.")

    tab_submit, tab_review = st.tabs(
        ["📝 Submit Proposal (Test Runner)", "⚖️ Mentor HITL Approval & Audit Evidence"]
    )

    # ── Tab 1: Submit Proposal ───────────────────────────────────────────────
    with tab_submit:
        st.subheader("1-Click Preset Loaders")
        col_p1, col_p2, col_p3 = st.columns(3)
        if col_p1.button("⚠️ Load Conflict Case", use_container_width=True):
            st.session_state.form_preset = _load_preset("Conflict Case")
            st.rerun()
        if col_p2.button("❓ Load Missing Evidence Case", use_container_width=True):
            st.session_state.form_preset = _load_preset("Missing Evidence Case")
            st.rerun()
        if col_p3.button("✅ Load Clean Approval Case", use_container_width=True):
            st.session_state.form_preset = _load_preset("Clean Approval Case")
            st.rerun()

        preset = st.session_state.form_preset
        with st.form("proposal_submission_form"):
            c1, c2 = st.columns(2)
            proposal_id = c1.text_input("Proposal ID", value=preset.get("proposal_id", ""))
            student_email = c2.text_input(
                "Student Contact Email", value=preset.get("student_email", "")
            )
            title = st.text_input("Project Title", value=preset.get("title", ""))
            team_csv = st.text_input(
                "Team Members (comma-separated)",
                value=", ".join(preset.get("team_members", [])),
            )
            problem_statement = st.text_area(
                "Problem Statement & Baseline Comparison",
                value=preset.get("problem_statement", ""),
                height=90,
            )
            proposed_architecture = st.text_area(
                "Proposed Architecture",
                value=preset.get("proposed_architecture", ""),
                height=90,
            )
            dataset_and_ethics = st.text_area(
                "Dataset & Ethics / IEC Clearance",
                value=preset.get("dataset_and_ethics", ""),
                height=80,
            )
            evaluation_metrics = st.text_area(
                "Quantitative Evaluation Metrics & Validation Plan",
                value=preset.get("evaluation_metrics", ""),
                height=80,
            )
            r1, r2 = st.columns([2, 1])
            requested_resources = r1.text_input(
                "Requested Compute & API Resources",
                value=preset.get("requested_resources", ""),
            )
            estimated_budget_inr = r2.number_input(
                "Estimated Budget (INR)",
                min_value=0.0,
                value=float(preset.get("estimated_budget_inr", 0.0)),
                step=500.0,
            )

            submitted = st.form_submit_button(
                "🚀 Submit Proposal for Multi-Agent Evaluation", type="primary"
            )

        if submitted:
            payload = {
                "proposal_id": proposal_id.strip(),
                "title": title.strip(),
                "student_email": student_email.strip(),
                "team_members": [m.strip() for m in team_csv.split(",") if m.strip()],
                "problem_statement": problem_statement.strip(),
                "proposed_architecture": proposed_architecture.strip(),
                "dataset_and_ethics": dataset_and_ethics.strip(),
                "evaluation_metrics": evaluation_metrics.strip(),
                "requested_resources": requested_resources.strip(),
                "estimated_budget_inr": float(estimated_budget_inr),
            }
            with st.spinner("Running A2A Budget Specialist + CrewAI Deliberation..."):
                try:
                    resp = httpx.post(
                        f"{API_V1_BASE}/proposals/submit",
                        json=payload,
                        timeout=120.0,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    st.session_state.selected_thread_id = result["thread_id"]
                    st.success(
                        f"Submitted! Thread `{result['thread_id']}` paused at `{result['status']}`. "
                        "Switch to the **Mentor HITL Approval & Audit Evidence** tab to review."
                    )
                except httpx.HTTPError as exc:
                    st.error(f"Submission failed: {exc}")

    # ── Tab 2: Mentor HITL Approval & Audit Evidence ─────────────────────────
    with tab_review:
        tid = st.session_state.selected_thread_id
        if not tid:
            st.info("Submit a proposal in Tab 1 or select an existing thread in the sidebar.")
            return

        detail = _fetch_proposal_state(tid)
        if not detail:
            st.error(f"Could not load state for thread `{tid}`.")
            return

        state = detail["state"]
        final_status = state.get("final_status", "UNKNOWN")
        proposal = state.get("proposal", {})

        st.subheader(f"{proposal.get('title', 'Untitled Proposal')} (`{tid}`)")
        if final_status == "AWAITING_MENTOR_APPROVAL":
            st.warning(f"Status: **{final_status}** — Human Mentor Sign-Off Required")
        else:
            st.success(f"Status: **{final_status}**")

        # Escalation Reasons
        reasons = state.get("escalation_reasons", [])
        if reasons:
            st.error("**Escalation Reasons:**\n" + "\n".join(f"- {r}" for r in reasons))

        # 3-Column Specialist Breakdown
        analyst = state.get("analyst_report") or {}
        tech = state.get("technical_report") or {}
        budget = state.get("a2a_budget_report") or {}

        col_a, col_t, col_b = st.columns(3)
        with col_a:
            st.markdown("### 1. Proposal Analyst (Guidelines RAG)")
            st.write(f"**Guideline Compliant:** `{analyst.get('guideline_compliant')}`")
            st.write(f"**Team Size Valid:** `{analyst.get('team_size_valid')}`")
            st.write(f"**Ethics Compliant:** `{analyst.get('ethics_compliant')}`")
            if analyst.get("missing_evidence"):
                st.warning(f"Missing Evidence: {', '.join(analyst['missing_evidence'])}")
            st.write(analyst.get("findings", ""))
            with st.expander("Analyst Citations"):
                _render_citations(analyst.get("citations", []))

        with col_t:
            st.markdown("### 2. Technical Reviewer (Rubric RAG)")
            st.write(f"**Verdict:** `{tech.get('verdict')}`")
            st.write(f"**Score:** `{tech.get('score_out_of_10')} / 10`")
            if tech.get("strengths"):
                st.markdown("**Strengths:**\n" + "\n".join(f"- {s}" for s in tech["strengths"]))
            if tech.get("weaknesses"):
                st.markdown("**Weaknesses:**\n" + "\n".join(f"- {w}" for w in tech["weaknesses"]))
            with st.expander("Technical Citations"):
                _render_citations(tech.get("citations", []))

        with col_b:
            st.markdown("### 3. Budget Reviewer (Remote A2A)")
            st.write(f"**Verdict:** `{budget.get('verdict')}`")
            st.write(
                f"**Requested:** INR {budget.get('requested_budget_inr', 0):,.0f} | "
                f"**Approved:** INR {budget.get('approved_budget_inr', 0):,.0f}"
            )
            if budget.get("policy_violations"):
                st.markdown(
                    "**Violations:**\n"
                    + "\n".join(f"- {v}" for v in budget["policy_violations"])
                )
            if budget.get("recommended_alternatives"):
                st.markdown(
                    "**Alternatives:**\n"
                    + "\n".join(f"- {a}" for a in budget["recommended_alternatives"])
                )
            with st.expander("Budget Citations"):
                _render_citations(budget.get("citations", []))

        # A2A Protocol Wire Inspector
        with st.expander("🔌 A2A Protocol Wire Inspector (Agent Card & JSON-RPC 2.0)"):
            wire = state.get("a2a_wire_trace")
            if not wire:
                ev_path = (
                    PROJECT_ROOT
                    / "evidence"
                    / f"a2a_exchange_{proposal.get('proposal_id', '')}.json"
                )
                if ev_path.exists():
                    wire = json.loads(ev_path.read_text(encoding="utf-8"))
            if wire:
                st.markdown("**Discovered Agent Card**")
                st.json(wire.get("agent_card", {}))
                st.markdown("**JSON-RPC 2.0 Request**")
                st.json(wire.get("jsonrpc_request", {}))
                st.markdown("**JSON-RPC 2.0 Response**")
                st.json(wire.get("jsonrpc_response", {}))
            else:
                st.info("No A2A wire trace recorded for this thread.")

        # Conflict-Resolved Synthesis Card
        synth = state.get("synthesized_evaluation") or {}
        st.markdown("### 🧠 Conflict-Resolved Synthesis")
        with st.container(border=True):
            st.write(f"**Chair Verdict:** `{synth.get('final_verdict')}`")
            st.write(f"**Conflict Detected:** `{synth.get('conflict_detected')}`")
            if synth.get("conflict_summary"):
                st.info(f"**Conflict Summary:** {synth['conflict_summary']}")
            if synth.get("preserved_constraints"):
                st.markdown(
                    "**Preserved Constraints:**\n"
                    + "\n".join(f"- {c}" for c in synth["preserved_constraints"])
                )
            if synth.get("actionable_conditions"):
                st.markdown(
                    "**Actionable Conditions:**\n"
                    + "\n".join(f"- {a}" for a in synth["actionable_conditions"])
                )
            st.write(f"**Executive Summary:** {synth.get('executive_summary', '')}")

        # Mentor Decision Form (HITL)
        if state.get("requires_human_approval"):
            st.markdown("### ✍️ Faculty Mentor Decision (HITL Gate)")
            with st.form("mentor_decision_form"):
                mentor_name = st.text_input("Mentor Name", value="Dr. S. Kulkarni")
                decision = st.selectbox(
                    "Final Verdict",
                    options=["CONDITIONAL_APPROVE", "APPROVE", "REJECT"],
                )
                mentor_notes = st.text_area(
                    "Mentor Conditions / Feedback",
                    value="Reduce team size to 4 students and migrate training to on-premise lab RTX 3060.",
                )
                submit_decision = st.form_submit_button(
                    "✅ Record Mentor Decision & Resume Workflow", type="primary"
                )

            if submit_decision:
                with st.spinner("Resuming LangGraph workflow & dispatching to n8n..."):
                    try:
                        resp = httpx.post(
                            f"{API_V1_BASE}/proposals/{tid}/review",
                            json={
                                "decision": decision,
                                "mentor_name": mentor_name.strip(),
                                "mentor_notes": mentor_notes.strip(),
                            },
                            timeout=30.0,
                        )
                        resp.raise_for_status()
                        res_data = resp.json()
                        st.success(
                            f"Finalized as `{res_data['final_status']}` "
                            f"(n8n_dispatched={res_data['n8n_dispatched']})."
                        )
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Failed to submit mentor decision: {exc}")
        elif state.get("mentor_decision"):
            md = state["mentor_decision"]
            st.success(
                f"**Finalized by {md.get('mentor_name')}** (`{md.get('decision')}`): "
                f"{md.get('mentor_notes', '')} | `n8n_dispatched={state.get('n8n_dispatched')}`"
            )


if __name__ == "__main__":
    main()
