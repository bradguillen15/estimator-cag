"""LLM output models of the graph's structured nodes (private plumbing; the HTTP contract is ``app/schemas/graph_estimation.py``)."""

from pydantic import BaseModel, Field


class RequirementsExtraction(BaseModel):
    """Output of ``extract_requirements``."""

    requirements: list[str] = Field(
        default_factory=list,
        description="Concrete, atomic functional/technical requirements the client wants, one per item, in concise "
        "technical English. Ignore small talk.",
    )


class ComponentModel(BaseModel):
    """One classified component (mirrors the ``Component`` TypedDict)."""

    name: str = Field(description="Short, unique component name, e.g. 'Business backend API'.")
    category: str = Field(
        description="Coarse category, e.g. 'backend', 'integration', 'mobile', 'analytics', 'frontend', 'infrastructure'."
    )


class ComponentClassification(BaseModel):
    """Output of ``classify_components``: requirements grouped into components."""

    components: list[ComponentModel] = Field(default_factory=list)
