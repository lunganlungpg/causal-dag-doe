"""dagdoe: the fewest multi-factor experiments that reveal the arrows of a causal graph."""

from .graph import (
    ancestors,
    dag,
    essential,
    is_acyclic,
    meek,
    members,
    pc,
    undirected,
    with_order,
)
from .plan import (
    Plan,
    answers,
    demands,
    fewest,
    guaranteed,
    minimal_batch,
    next_experiment,
    one_by_one,
)
from .trial import System, effect, field_book, fit_linear, levels, orient, plots_needed

__all__ = [
    "Plan",
    "System",
    "ancestors",
    "answers",
    "dag",
    "demands",
    "effect",
    "essential",
    "fewest",
    "field_book",
    "fit_linear",
    "guaranteed",
    "is_acyclic",
    "levels",
    "meek",
    "members",
    "minimal_batch",
    "next_experiment",
    "one_by_one",
    "orient",
    "pc",
    "plots_needed",
    "undirected",
    "with_order",
]
__version__ = "0.1.0"
