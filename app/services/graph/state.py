"""The graph's shared, typed state.

A LangGraph ``StateGraph`` threads ONE state object through every node; each node returns a *partial* update and
LangGraph merges it in. Most fields are last-writer-wins. A field annotated with a **reducer** is merged by it instead:
here ``operator.add``, so a node returns only its NEW items and LangGraph appends them to what earlier nodes produced.

* ``budget_matches``: ``search_budgets`` returns the matches of the components it searched; the reducer accumulates them
  (and will across concurrent branches once the search is parallelised).
* ``errors``: any node appends a soft failure without clobbering earlier ones.

The ``TypedDict``s come from ``typing_extensions``: Pydantic (the response model embeds ``Component`` / ``BudgetMatch``)
requires it on Python < 3.12 and LangGraph accepts it everywhere.
"""

import operator
from typing import Annotated, Any

from typing_extensions import TypedDict


class Component(TypedDict):
    """One functional component the project decomposes into."""

    name: str
    category: str


class BudgetMatch(TypedDict):
    """A historical reference retrieved for a component.

    ``amount`` is the matched item's recorded engineer-HOURS (the grounding number); ``distance`` its cosine distance
    from the query (lower = closer).
    """

    component: str
    reference_budget_id: str | None
    amount: float
    distance: float


class EstimationState(TypedDict, total=False):
    """The state threaded through the graph. ``total=False``: a node returns a partial dict; the first invoke only
    supplies ``transcript`` (+ ``estimation_id``)."""

    transcript: str
    estimation_id: str
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict[str, Any] | None
    status: str | None  # "validated" | "needs_review"
    errors: Annotated[list[str], operator.add]
