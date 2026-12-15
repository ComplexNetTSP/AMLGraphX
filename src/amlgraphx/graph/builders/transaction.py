"""Transaction-as-node graph builder entry points.

The current builder creates temporal money-flow successor edges between
transaction nodes. Its implementation remains in ``graph.graphs`` for now;
this module establishes the intended stable import location without copying
the algorithm.

"""

from ..graphs import TransactionGraph, build_transaction_graph

__all__ = ["TransactionGraph", "build_transaction_graph"]
