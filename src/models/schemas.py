"""Strict Pydantic v2 data contracts for the Proposal Evaluator system."""

from typing import List, Literal

from pydantic import BaseModel, Field


class ProposalSubmission(BaseModel):
    """Input payload representing a student team's project proposal."""

    proposal_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier for the submitted project proposal.",
    )
    title: str = Field(
        ...,
        min_length=1,
        description="Concise title of the proposed student project.",
    )
    student_email: str = Field(
        ...,
        min_length=3,
        description="Primary student contact email address.",
    )
    team_members: List[str] = Field(
        ...,
        min_length=1,
        description="List of participating student names or roll numbers.",
    )
    problem_statement: str = Field(
        ...,
        min_length=1,
        description="Real-world problem, target users, and novelty justification.",
    )
    proposed_architecture: str = Field(
        ...,
        min_length=1,
        description="System architecture, models, and deployment/inference plan.",
    )
    dataset_and_ethics: str = Field(
        ...,
        description="Dataset sources, privacy safeguards, and ethics clearance details.",
    )
    evaluation_metrics: str = Field(
        ...,
        description="Quantitative metrics and validation methodology.",
    )
    requested_resources: str = Field(
        ...,
        min_length=1,
        description="Hardware, cloud GPU, and third-party APIs requested by the team.",
    )
    estimated_budget_inr: float = Field(
        ...,
        ge=0,
        description="Total estimated project budget in Indian Rupees (INR).",
    )


class Citation(BaseModel):
    """Grounded policy citation linking an agent claim to a source document."""

    source: str = Field(
        ...,
        min_length=1,
        description="Source policy filename (e.g., 'lab_resource_catalog.md').",
    )
    section: str = Field(
        ...,
        min_length=1,
        description="Exact section title from the policy document.",
    )
    page: int = Field(
        ...,
        ge=1,
        description="1-based page number where the cited policy appears.",
    )
    quote: str = Field(
        ...,
        min_length=1,
        description="Verbatim or near-verbatim supporting excerpt from the policy.",
    )


class AnalystReport(BaseModel):
    """Compliance and guideline verification report produced by the Analyst Agent."""

    guideline_compliant: bool = Field(
        ...,
        description="Whether the proposal satisfies overall departmental guidelines.",
    )
    team_size_valid: bool = Field(
        ...,
        description="Whether team composition meets eligibility rules (2-4 students).",
    )
    ethics_compliant: bool = Field(
        ...,
        description="Whether data privacy and ethics requirements are satisfied.",
    )
    missing_evidence: List[str] = Field(
        default_factory=list,
        description="List of missing required sections, metrics, or clearances.",
    )
    findings: str = Field(
        ...,
        min_length=1,
        description="Detailed narrative of compliance findings.",
    )
    citations: List[Citation] = Field(
        default_factory=list,
        description="Policy citations supporting the compliance assessment.",
    )


class TechnicalReport(BaseModel):
    """Technical merit and feasibility evaluation from the Technical Reviewer Agent."""

    verdict: Literal["APPROVE", "CONDITIONAL_APPROVE", "REJECT"] = Field(
        ...,
        description="Technical review recommendation.",
    )
    score_out_of_10: float = Field(
        ...,
        ge=0,
        le=10,
        description="Technical quality score on a 0 to 10 scale.",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Key technical strengths of the proposal.",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Technical gaps, risks, or feasibility weaknesses.",
    )
    citations: List[Citation] = Field(
        default_factory=list,
        description="Rubric citations supporting the technical evaluation.",
    )


class BudgetReport(BaseModel):
    """Financial and resource policy audit produced by the A2A Budget Agent."""

    verdict: Literal["APPROVE", "CONDITIONAL_APPROVE", "REJECT"] = Field(
        ...,
        description="Budget and resource compliance verdict.",
    )
    approved_budget_inr: float = Field(
        ...,
        ge=0,
        description="Maximum approved funding amount in INR.",
    )
    requested_budget_inr: float = Field(
        ...,
        ge=0,
        description="Original requested budget in INR.",
    )
    policy_violations: List[str] = Field(
        default_factory=list,
        description="Specific budget or compute policy violations detected.",
    )
    recommended_alternatives: List[str] = Field(
        default_factory=list,
        description="Approved on-premise or lower-cost alternatives.",
    )
    citations: List[Citation] = Field(
        default_factory=list,
        description="Catalog citations supporting the budget decision.",
    )


class SynthesizedEvaluation(BaseModel):
    """Final multi-agent synthesis reconciling compliance, technical, and budget reports."""

    final_verdict: Literal[
        "APPROVE", "CONDITIONAL_APPROVE", "REJECT", "ESCALATE_TO_MENTOR"
    ] = Field(
        ...,
        description="Overall synthesized decision or escalation status.",
    )
    conflict_detected: bool = Field(
        ...,
        description="True if specialist agent reports contain conflicting verdicts.",
    )
    conflict_summary: str = Field(
        default="",
        description="Explanation of any inter-agent conflict detected during synthesis.",
    )
    preserved_constraints: List[str] = Field(
        default_factory=list,
        description="Hard policy constraints that cannot be overridden.",
    )
    actionable_conditions: List[str] = Field(
        default_factory=list,
        description="Concrete revisions required for conditional approval or resubmission.",
    )
    executive_summary: str = Field(
        ...,
        min_length=1,
        description="Concise summary of the evaluation for students and mentors.",
    )
    all_citations: List[Citation] = Field(
        default_factory=list,
        description="Aggregated grounded citations across all specialist reports.",
    )


class MentorDecision(BaseModel):
    """Human-in-the-loop mentor override or confirmation decision."""

    decision: Literal["APPROVE", "CONDITIONAL_APPROVE", "REJECT"] = Field(
        ...,
        description="Final mentor decision after reviewing escalated evaluation.",
    )
    mentor_name: str = Field(
        ...,
        min_length=1,
        description="Name of the faculty mentor recording the decision.",
    )
    mentor_notes: str = Field(
        default="",
        description="Justification or conditions recorded by the mentor.",
    )
