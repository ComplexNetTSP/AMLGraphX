"""Build batch communities from synthetic transactions.

Each cumulative context includes the whole target partition, so its features
must not be interpreted as predictions made at each transaction timestamp.
"""

from datetime import datetime, timedelta

import polars as pl

from amlgraphx.graph import (
    aggregate_account_edges,
    attach_community_features,
    build_time_aware_account_graph,
    community_features,
    funding_edge_weights,
    leiden_communities,
)
from amlgraphx.split import split_transactions_by_time

transactions = pl.DataFrame(
    {
        "source": ["A", "A", "B", "C", "D", "C"],
        "target": ["B", "B", "A", "D", "C", "A"],
        "amount": [100.0, 200.0, 50.0, 30.0, 40.0, 20.0],
        "timestamp": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(6)],
    }
).with_row_index("transaction_id")

for name, partition in zip(
    ("train", "validation", "test"), split_transactions_by_time(transactions)
):
    graph = build_time_aware_account_graph(partition.context)
    edges = aggregate_account_edges(graph, amount_column="amount")
    weighted = funding_edge_weights(edges)
    membership = leiden_communities(graph, weighted, seed=42)
    features = community_features(graph, membership, amount_column="amount")
    accounts, enriched_edges = attach_community_features(graph, membership, features)
    target_edges = enriched_edges.join(
        partition.targets.select(pl.col("transaction_id").cast(pl.String)),
        on="transaction_id",
        how="semi",
        maintain_order="left",
    )
    print(name, "accounts", accounts.height, "targets", target_edges.height)
    print(
        target_edges.select(
            "source", "target", "source_community_id", "target_community_id"
        )
    )
