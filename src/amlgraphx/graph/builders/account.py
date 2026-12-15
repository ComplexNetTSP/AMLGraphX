"""Account-as-node graph builder entry points.

The implementation currently remains in ``amlgraphx.graph.graphs`` so the
existing public path stays compatible. This module is the canonical semantic
home for the account builder during the staged migration.

"""

from ..graphs import (
    AccountGraph,
    build_account_graph,
    build_time_aware_account_graph,
)

__all__ = [
    "AccountGraph",
    "build_account_graph",
    "build_time_aware_account_graph",
]
