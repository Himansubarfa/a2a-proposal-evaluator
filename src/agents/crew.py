"""CrewAI 3-agent deliberation layer with conflict-preserving synthesis."""

import json
from typing import Dict, List, Optional, Tuple, Type, TypeVar

from crewai import Agent, Crew, Process, Task
from pydantic import BaseModel

from src.config.llm_factory import extract_json_object, get_crewai_llm
from src.models.schemas import (
    AnalystReport,
    BudgetReport,
    Citation,
    ProposalSubmission,
    SynthesizedEvaluation,
    TechnicalReport,
)
from src.rag.store import CitationRAGStore

TModel = TypeVar("TModel", bound=BaseModel)


def _parse_task_output(
    task: Task,
    model_cls: Type[TModel],
    llm: Optional[object] = None,
) -> TModel:
    """Extract a validated Pydantic model from a completed CrewAI Task, with 1 retry."""
    if task.output is not None and getattr(task.output, "pydantic", None) is not None:
        if isinstance(task.output.pydantic, model_cls):
            return task.output.pydantic
        return model_cls.model_validate(task.output.pydantic.model_dump())

    raw_text = ""
    if task.output is not None:
        raw_text = getattr(task.output, "raw", "") or str(task.output)

    try:
        json_str = extract_json_object(raw_text)
        return model_cls.model_validate_json(json_str)
    except Exception as exc:
        if llm is None:
            raise
        repair_prompt = (
            f"The previous response failed JSON/schema validation ({exc}).\n"
            "Return ONLY a single compact, complete, valid JSON object matching this schema:\n"
            f"{json.dumps(model_cls.model_json_schema())}\n\n"
            f"Previous truncated/invalid output:\n{raw_text[:2000]}"
        )
        repaired = llm.call([{"role": "user", "content": repair_prompt}])
        repaired_text = repaired if isinstance(repaired, str) else str(repaired)
        json_str = extract_json_object(repaired_text)
        return model_cls.model_validate_json(json_str)


def _deduplicate_citations(citations: List[Citation]) -> List[Citation]:
    """Deduplicate citations while preserving deterministic order."""
    seen: set[Tuple[str, str, int, str]] = set()
    unique: List[Citation] = []
    for cit in citations:
        key = (cit.source.strip(), cit.section.strip(), cit.page, cit.quote.strip())
        if key not in seen:
            seen.add(key)
            unique.append(cit)
    return unique


def run_evaluation_crew(
    proposal: ProposalSubmission,
    budget_report: BudgetReport,
    rag: CitationRAGStore,
) -> Tuple[AnalystReport, TechnicalReport, SynthesizedEvaluation]:
    """Run the sequential 3-agent CrewAI evaluation and conflict resolution chair."""
    guidelines_context = rag.format_grounded_context(
        (
            f"team size {len(proposal.team_members)} students eligibility "
            f"ethics privacy PII CCTV {proposal.dataset_and_ethics}"
        ),
        source_filter="department_guidelines.md",
        top_k=3,
    )
    rubric_context = rag.format_grounded_context(
        (
            f"{proposal.problem_statement} {proposal.proposed_architecture} "
            f"{proposal.evaluation_metrics}"
        ),
        source_filter="project_rubric.md",
        top_k=3,
    )

    llm = get_crewai_llm(temperature=0.1)
    proposal_json = json.dumps(proposal.model_dump(), indent=2)
    budget_json = json.dumps(budget_report.model_dump(), indent=2)

    analyst_agent = Agent(
        role="Department Proposal Compliance Analyst",
        goal=(
            "Audit student project proposals for team size eligibility (2-4 students), "
            "data privacy/ethics/IEC clearance, and completeness of required evidence."
        ),
        backstory=(
            "You are a meticulous academic compliance officer. You strictly enforce "
            "department_guidelines.md and project_rubric.md and cite exact [source | section | Page N] headers."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    technical_agent = Agent(
        role="Senior Technical Project Reviewer",
        goal=(
            "Evaluate problem novelty, baseline comparisons, system architecture feasibility "
            "on departmental hardware, and quantitative evaluation metrics against project_rubric.md."
        ),
        backstory=(
            "You are a Principal AI Systems Engineer reviewing student capstone proposals. "
            "You score trivial CRUD apps below 6/10 and demand at least two quantitative metrics."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    chair_agent = Agent(
        role="Conflict Resolution & Evaluation Chair",
        goal=(
            "Synthesize Analyst, Technical, and A2A Budget Specialist reports into a single "
            "evaluation without ever silently dropping a hard constraint violation."
        ),
        backstory=(
            "You chair the Capstone Evaluation Committee. When technical merit conflicts with "
            "budget or guideline violations, you explicitly flag conflict_detected=True, "
            "preserve every constraint, and specify concrete actionable conditions."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task_analyze = Task(
        description=(
            "Audit the following student proposal strictly against the grounded policy passages.\n\n"
            f"Proposal JSON:\n{proposal_json}\n\n"
            f"Grounded Department Guidelines (department_guidelines.md):\n{guidelines_context}\n\n"
            f"Grounded Project Rubric (project_rubric.md):\n{rubric_context}\n\n"
            "Rules:\n"
            "1. Team size MUST be between 2 and 4 students (`team_size_valid=False` if <2 or >4).\n"
            "2. Scraping PII, live CCTV, or private student records without written IEC clearance "
            "sets `ethics_compliant=False`.\n"
            "3. Blank, vague, or non-quantitative evaluation metrics or missing datasets must be "
            "listed in `missing_evidence` (e.g., 'Incomplete Evidence: missing quantitative metrics').\n"
            "4. Set `guideline_compliant=True` ONLY if team size, ethics, and evidence are all valid.\n"
            "5. Provide exact `citations` matching the `[source | section | Page N]` headers.\n\n"
            "Respond with ONLY a valid JSON object matching this Pydantic schema:\n"
            f"{json.dumps(AnalystReport.model_json_schema(), indent=2)}"
        ),
        expected_output="A valid AnalystReport JSON object.",
        agent=analyst_agent,
    )

    task_technical = Task(
        description=(
            "Evaluate the technical merit and feasibility of the following student proposal "
            "strictly against `project_rubric.md`.\n\n"
            f"Proposal JSON:\n{proposal_json}\n\n"
            f"Grounded Project Rubric (project_rubric.md):\n{rubric_context}\n\n"
            "Rules:\n"
            "1. Trivial CRUD apps or API wrappers without algorithmic contribution score < 6.0/10.\n"
            "2. Check if at least two quantitative metrics and a validation plan are specified.\n"
            "3. Assess hardware feasibility on departmental RTX 3060 (12 GB VRAM) workstations.\n"
            "4. Output `verdict` ('APPROVE', 'CONDITIONAL_APPROVE', or 'REJECT'), "
            "`score_out_of_10`, `strengths`, `weaknesses`, and exact `citations`.\n\n"
            "Respond with ONLY a valid JSON object matching this Pydantic schema:\n"
            f"{json.dumps(TechnicalReport.model_json_schema(), indent=2)}"
        ),
        expected_output="A valid TechnicalReport JSON object.",
        agent=technical_agent,
    )

    task_chair = Task(
        description=(
            "Synthesize the Proposal Analyst report, Technical Reviewer report, and the remote "
            "A2A Budget Specialist report into a final SynthesizedEvaluation.\n\n"
            f"Proposal JSON:\n{proposal_json}\n\n"
            f"Remote A2A BudgetReport JSON:\n{budget_json}\n\n"
            "Strict Conflict-Resolution Rules:\n"
            "1. NEVER silently drop a constraint violation from any specialist agent.\n"
            "2. If Technical Reviewer outputs APPROVE or CONDITIONAL_APPROVE, AND either "
            "(a) Budget Reviewer outputs REJECT, OR (b) Proposal Analyst flags guideline/team/ethics/"
            "evidence violations (`guideline_compliant=False`, `team_size_valid=False`, "
            "`ethics_compliant=False`, or non-empty `missing_evidence`), you MUST set "
            "`conflict_detected=True`, explain the conflict in `conflict_summary`, list all "
            "non-negotiable rules in `preserved_constraints`, list concrete `actionable_conditions` "
            "(e.g., 'Reduce team size to 4 students', 'Switch from cloud A100s to lab RTX 3060 GPUs', "
            "'Obtain written IEC clearance'), and set `final_verdict` to 'CONDITIONAL_APPROVE' or "
            "'ESCALATE_TO_MENTOR' (NEVER unconditional 'APPROVE').\n"
            "3. Keep `all_citations` as `[]` (citations from all three reviewers are merged "
            "automatically in Python) and keep strings concise so the JSON is complete.\n\n"
            "Respond with ONLY a valid JSON object matching this Pydantic schema:\n"
            f"{json.dumps(SynthesizedEvaluation.model_json_schema(), indent=2)}"
        ),
        expected_output="A valid SynthesizedEvaluation JSON object.",
        agent=chair_agent,
        context=[task_analyze, task_technical],
    )

    crew = Crew(
        agents=[analyst_agent, technical_agent, chair_agent],
        tasks=[task_analyze, task_technical, task_chair],
        process=Process.sequential,
        verbose=False,
    )
    crew.kickoff()

    analyst_report = _parse_task_output(task_analyze, AnalystReport, llm=llm)
    technical_report = _parse_task_output(task_technical, TechnicalReport, llm=llm)
    synthesized_eval = _parse_task_output(task_chair, SynthesizedEvaluation, llm=llm)

    merged_citations = _deduplicate_citations(
        list(analyst_report.citations)
        + list(technical_report.citations)
        + list(budget_report.citations)
        + list(synthesized_eval.all_citations)
    )
    synthesized_eval = synthesized_eval.model_copy(update={"all_citations": merged_citations})

    has_conflict = technical_report.verdict in {"APPROVE", "CONDITIONAL_APPROVE"} and (
        budget_report.verdict == "REJECT"
        or not analyst_report.guideline_compliant
        or not analyst_report.team_size_valid
        or not analyst_report.ethics_compliant
        or bool(analyst_report.missing_evidence)
    )
    if has_conflict and not synthesized_eval.conflict_detected:
        synthesized_eval = synthesized_eval.model_copy(
            update={
                "conflict_detected": True,
                "conflict_summary": synthesized_eval.conflict_summary
                or (
                    f"Technical Reviewer recommended {technical_report.verdict} "
                    f"({technical_report.score_out_of_10}/10), conflicting with "
                    f"Budget={budget_report.verdict} / Analyst "
                    f"guideline_compliant={analyst_report.guideline_compliant}."
                ),
            }
        )

    return analyst_report, technical_report, synthesized_eval
