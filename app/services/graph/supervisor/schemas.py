"""LLM output models of the supervisor flow (private plumbing; the HTTP contract is ``app/schemas/supervisor_estimation.py``)."""

from typing import Literal

from pydantic import BaseModel, Field

SupervisorTarget = Literal["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]
DecisionConfidence = Literal["low", "medium", "high"]


class SupervisorDecision(BaseModel):
    """Output of the supervisor: WHO acts next and WHY. The ``Literal`` keeps the model from inventing a destination."""

    next_agent: SupervisorTarget = Field(
        description="The specialist that must act next, or 'finish' once the estimate has been produced and validated."
    )
    reason: str = Field(
        description="One line: what the state already holds, what is missing, and why THIS agent can produce it."
    )
    confidence: DecisionConfidence = Field(default="medium", description="How sure the router is about this hand-over.")


class RequirementsExtraction(BaseModel):
    """Output of the extractor's first call: the flat list of requirements."""

    requirements: list[str] = Field(
        default_factory=list,
        description="Concrete, atomic functional/technical requirements the client wants, one per item, in concise technical "
        "English. Ignore small talk.",
    )


class ComponentModel(BaseModel):
    """One classified component (mirrors the ``Component`` TypedDict)."""

    name: str = Field(description="Short component name, e.g. 'Order management backend'.")
    category: str = Field(description="Coarse category: backend, frontend, mobile, integration, analytics, infrastructure...")


class ComponentClassification(BaseModel):
    """Output of the extractor's second call: the requirements grouped into components."""

    components: list[ComponentModel] = Field(default_factory=list)


class SynthesisNarrative(BaseModel):
    """Output of the competition synthesizer. NARRATIVE ONLY: the range and the divergence are arithmetic, never model text."""

    assumptions: list[str] = Field(
        default_factory=list,
        description="The few beliefs that most move the estimate between the conservative and the aggressive total.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Questions whose answers would let a person narrow the range.",
    )
