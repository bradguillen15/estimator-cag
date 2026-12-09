"""LLM output models of the graph's structured nodes (private plumbing; the HTTP contract is ``app/schemas/graph_estimation.py``)."""

from typing import Literal

from pydantic import BaseModel, Field

Complexity = Literal["low", "medium", "high"]
Confidence = Literal["low", "medium", "high"]


class ComplexityClassification(BaseModel):
    """Output of ``classifier_agent``: how hard the estimation is and the transcript as a clean brief."""

    complexity: Complexity = Field(
        description="'low' = one simple component; 'medium' = a few related components; "
        "'high' = many disparate components and/or third-party integrations."
    )
    reformulated_transcript: str = Field(
        min_length=1,
        description="The transcript rewritten as a clean, self-contained project brief in concise technical English: the "
        "components the client wants, their scope and constraints, without small talk. No invented scope.",
    )
    reasoning: str = Field(default="", description="One line on why that complexity was assigned.")


class WeakPoint(BaseModel):
    """One soft spot the analysis agent flags for the human's final review."""

    area: str = Field(description="Module/task or cross-cutting concern the weakness touches.")
    issue: str = Field(description="What is uncertain, ungrounded or contradictory.")
    severity: Literal["low", "medium", "high"] = "medium"


class ReliabilityReport(BaseModel):
    """Output of ``analysis_agent``: how much to trust the estimate and where it is soft."""

    overall_confidence: Confidence = Field(description="Overall confidence in the estimate as a whole.")
    grounded_task_ratio: float = Field(
        ge=0.0, le=1.0, description="Fraction of tasks with hours from a historical match (overridden deterministically)."
    )
    weak_points: list[WeakPoint] = Field(default_factory=list)
    summary: str = Field(description="A short, honest prose read of the estimate's reliability.")


class CommercialProposal(BaseModel):
    """Output of ``proposal_agent``: a client-facing proposal grounded only in the validated estimate."""

    title: str = Field(description="Proposal title, e.g. the project name.")
    executive_summary: str = Field(description="2-4 sentences a client executive would read.")
    scope: list[str] = Field(default_factory=list, description="Bullet scope: the modules/deliverables included.")
    total_engineer_days: int | None = Field(default=None, ge=0, description="Headline effort echoed from the estimate.")
    body_markdown: str = Field(description="The full proposal as Markdown, grounded ONLY in the validated estimate.")
