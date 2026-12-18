"""Directed account communities and their transaction-level context."""

import polars as pl

from .graphs import AccountGraph


def aggregate_account_edges(graph: AccountGraph, *, amount_column: str) -> pl.DataFrame:
    """Sum nonnegative transaction amounts by directed account pair.

    Amounts must be expressed in a comparable unit before aggregation. Self
    transfers and parallel transactions are retained in the aggregate.
    """
    if amount_column not in graph.edges.columns:
        raise ValueError(f"missing amount column: {amount_column}")
    amounts = graph.edges[amount_column]
    if not amounts.dtype.is_numeric():
        raise TypeError("amount column must be numeric")
    if amounts.null_count() or not amounts.is_finite().all() or (amounts < 0).any():
        raise ValueError("amounts must be finite, non-null and nonnegative")
    return (
        graph.edges.group_by("source", "target")
        .agg(
            pl.col(amount_column).cast(pl.Float64).sum().alias("amount"),
            pl.len().alias("transaction_count"),
        )
        .sort("source", "target")
    )


def funding_edge_weights(edges: pl.DataFrame) -> pl.DataFrame:
    """Add ExSTraQt funding ratios and IBM amount-weighted edge strength.

    Each edge amount must be positive. Input has one row per directed pair.
    The global maximum ratio normalizes the paper implementation's weight.
    """
    required = {"source", "target", "amount"}
    if not required.issubset(edges.columns):
        raise ValueError("edges must contain source, target and amount")
    if edges.select(pl.struct("source", "target").n_unique()).item() != edges.height:
        raise ValueError("edges must contain one row per directed account pair")
    if not edges.schema["amount"].is_numeric():
        raise TypeError("amount must be numeric")
    if (
        edges["amount"].null_count()
        or not edges["amount"].is_finite().all()
        or (edges["amount"] <= 0).any()
    ):
        raise ValueError("aggregated amounts must be finite and positive")
    if edges.is_empty():
        return edges.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("weight"),
            pl.lit(None, dtype=pl.Float64).alias("amount_weighted"),
        )
    edges = edges.with_columns(pl.col("amount").cast(pl.Float64))
    totals = edges.select(
        pl.col("amount").sum().over("source").alias("source_total"),
        pl.col("amount").sum().over("target").alias("target_total"),
    )
    if not totals.select(pl.all().is_finite().all()).row(0) == (True, True):
        raise ValueError("aggregated amount totals overflowed")
    result = edges.with_columns(
        (
            pl.col("amount") / pl.col("amount").sum().over("source")
            + pl.col("amount") / pl.col("amount").sum().over("target")
        ).alias("weight")
    )
    return result.with_columns(
        (pl.col("amount") * (pl.col("weight") / pl.col("weight").max())).alias(
            "amount_weighted"
        )
    )


def leiden_communities(
    graph: AccountGraph,
    edges: pl.DataFrame,
    *,
    weight_column: str = "amount_weighted",
    seed: int = 42,
) -> pl.DataFrame:
    """Partition a directed weighted graph using seeded Leiden refinement.

    Isolated accounts are retained. Community IDs are specific to the result.
    The seed controls node visitation and the refinement order.
    """
    return _native_communities(
        graph,
        edges,
        weight_column=weight_column,
        method="leiden",
        max_iterations=100,
        seed=seed,
    )


def _native_communities(
    graph: AccountGraph,
    edges: pl.DataFrame,
    *,
    weight_column: str,
    method: str,
    max_iterations: int,
    seed: int = 42,
) -> pl.DataFrame:
    import numpy as np

    from amlgraphx._native._core import detect_communities

    if not {"source", "target", weight_column}.issubset(edges.columns):
        raise ValueError("edges must contain source, target and the weight column")
    ids = graph.nodes.select("node_id")
    if ids["node_id"].null_count() or ids["node_id"].n_unique() != ids.height:
        raise ValueError("graph node IDs must be unique and non-null")
    if not edges.schema[weight_column].is_numeric():
        raise TypeError("edge weights must be numeric")
    weights = edges[weight_column].cast(pl.Float64)
    if weights.null_count() or not weights.is_finite().all() or (weights < 0).any():
        raise ValueError("edge weights must be finite and nonnegative")
    index = ids.with_row_index("index")
    source_index = index.rename({"node_id": "source", "index": "source_index"})
    target_index = index.rename({"node_id": "target", "index": "target_index"})
    indexed = (
        edges.select("source", "target")
        .join(source_index, on="source", how="left", maintain_order="left")
        .join(target_index, on="target", how="left", maintain_order="left")
    )
    if indexed["source_index"].null_count() or indexed["target_index"].null_count():
        raise ValueError("edge endpoints must exist in graph.nodes")
    labels = detect_communities(
        ids.height,
        np.ascontiguousarray(indexed["source_index"].to_numpy(), dtype=np.uint64),
        np.ascontiguousarray(indexed["target_index"].to_numpy(), dtype=np.uint64),
        np.ascontiguousarray(weights.to_numpy(), dtype=np.float64),
        method,
        max_iterations,
        seed,
    )
    return ids.with_columns(pl.Series("community_id", labels, dtype=pl.Int64))


def lpa_communities(
    graph: AccountGraph,
    edges: pl.DataFrame,
    *,
    weight_column: str = "amount_weighted",
    max_iterations: int = 100,
) -> pl.DataFrame:
    """Weighted asynchronous label propagation using both edge directions.

    Nodes are visited in node-table order. Current labels win score ties.
    Zero-weight edges have no effect. Execution stops at max_iterations.
    """
    return _native_communities(
        graph,
        edges,
        weight_column=weight_column,
        method="lpa",
        max_iterations=max_iterations,
    )


def louvain_communities(
    graph: AccountGraph,
    edges: pl.DataFrame,
    *,
    weight_column: str = "amount_weighted",
) -> pl.DataFrame:
    """Partition a directed weighted graph using directed modularity.

    Execution is deterministic for a fixed node and edge order.
    """
    return _native_communities(
        graph, edges, weight_column=weight_column, method="louvain", max_iterations=1
    )


def community_features(
    graph: AccountGraph,
    membership: pl.DataFrame,
    *,
    amount_column: str,
    timestamp_column: str = "timestamp",
) -> pl.DataFrame:
    """Compute community statistics using only internal transaction edges.

    In/out degree counts distinct counterparties. Amount statistics summarize
    per-account internal totals, including zero for accounts with no flow in a
    direction. Time span is the elapsed time between internal transactions.
    """
    if not {"node_id", "community_id"}.issubset(membership.columns):
        raise ValueError("membership must contain node_id and community_id")
    if (
        membership["node_id"].n_unique() != membership.height
        or membership.null_count().row(0) != (0,) * membership.width
    ):
        raise ValueError("membership IDs must be unique and non-null")
    if set(membership["node_id"].to_list()) != set(graph.nodes["node_id"].to_list()):
        raise ValueError("membership must cover exactly the graph nodes")
    amounts = graph.edges[amount_column]
    if (
        not amounts.dtype.is_numeric()
        or amounts.null_count()
        or not amounts.is_finite().all()
        or (amounts < 0).any()
    ):
        raise ValueError("amounts must be numeric, finite, non-null and nonnegative")
    if timestamp_column not in graph.edges.columns:
        raise ValueError(f"missing timestamp column: {timestamp_column}")
    timestamp_type = graph.edges.schema[timestamp_column]
    if not timestamp_type.is_numeric() and timestamp_type.base_type() not in (
        pl.Date,
        pl.Datetime,
    ):
        raise TypeError("timestamp column must be numeric, Date or Datetime")
    if graph.edges[timestamp_column].null_count():
        raise ValueError("timestamps must not be null")
    if (
        timestamp_type.is_numeric()
        and not graph.edges[timestamp_column].is_finite().all()
    ):
        raise ValueError("numeric timestamps must be finite")
    sources = membership.select("node_id", "community_id").rename({"node_id": "source"})
    targets = membership.select("node_id", "community_id").rename(
        {"node_id": "target", "community_id": "target_community"}
    )
    internal = (
        graph.edges.select("source", "target", amount_column, timestamp_column)
        .join(sources, on="source")
        .join(targets, on="target")
        .filter(pl.col("community_id") == pl.col("target_community"))
    )
    out_stats = (
        internal.group_by("source")
        .agg(
            pl.col("target").n_unique().alias("out_degree"),
            pl.col(amount_column).cast(pl.Float64).sum().alias("out_amount"),
        )
        .rename({"source": "node_id"})
    )
    in_stats = (
        internal.group_by("target")
        .agg(
            pl.col("source").n_unique().alias("in_degree"),
            pl.col(amount_column).cast(pl.Float64).sum().alias("in_amount"),
        )
        .rename({"target": "node_id"})
    )
    nodes = (
        membership.select("node_id", "community_id")
        .join(out_stats, on="node_id", how="left")
        .join(in_stats, on="node_id", how="left")
        .with_columns(
            pl.col("out_degree", "in_degree", "out_amount", "in_amount").fill_null(0)
        )
    )
    result = nodes.group_by("community_id").agg(
        pl.len().alias("num_accounts"),
        (pl.col("out_degree") > 0).sum().alias("num_sources"),
        (pl.col("in_degree") > 0).sum().alias("num_targets"),
        ((pl.col("out_degree") > 0) & (pl.col("in_degree") > 0))
        .sum()
        .alias("num_passthrough"),
        ((pl.col("out_degree") > 0) & (pl.col("in_degree") == 0))
        .sum()
        .alias("num_source_only"),
        ((pl.col("out_degree") == 0) & (pl.col("in_degree") > 0))
        .sum()
        .alias("num_target_only"),
        pl.col("in_degree").max().alias("max_in_degree"),
        pl.col("out_degree").max().alias("max_out_degree"),
        *[
            getattr(pl.col(column), stat)().alias(f"{column}_{stat}")
            for column in ("in_amount", "out_amount")
            for stat in ("max", "mean", "median", "std")
        ],
    )
    transactions = internal.group_by("community_id").agg(
        pl.len().alias("num_transactions"),
        (pl.col(timestamp_column).max() - pl.col(timestamp_column).min()).alias(
            "time_span"
        ),
    )
    return (
        result.join(transactions, on="community_id", how="left")
        .with_columns(pl.col("num_transactions").fill_null(0))
        .sort("community_id")
    )


def attach_community_features(
    graph: AccountGraph, membership: pl.DataFrame, features: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return account and transaction tables with source/target community data."""
    accounts = graph.nodes.join(
        membership, on="node_id", how="left", maintain_order="left"
    ).join(features, on="community_id", how="left", maintain_order="left")
    for name, count in (
        ("membership", membership.height),
        ("features", features.height),
    ):
        key = "node_id" if name == "membership" else "community_id"
        frame = membership if name == "membership" else features
        if frame[key].n_unique() != count:
            raise ValueError(f"{name} keys must be unique")
    if accounts.height != graph.nodes.height or accounts["community_id"].null_count():
        raise ValueError("membership must cover every graph node")
    if set(membership["community_id"].to_list()) != set(
        features["community_id"].to_list()
    ):
        raise ValueError("features must cover exactly the membership communities")
    node_features = accounts.drop(
        [column for column in graph.nodes.columns if column != "node_id"]
    )
    return accounts, _join_account_features(graph.edges, node_features)


def _join_account_features(
    edges: pl.DataFrame, account_features: pl.DataFrame
) -> pl.DataFrame:
    """Join one feature row per account onto each transaction endpoint."""
    source = account_features.rename(
        {
            column: "source" if column == "node_id" else f"source_{column}"
            for column in account_features.columns
        }
    )
    target = account_features.rename(
        {
            column: "target" if column == "node_id" else f"target_{column}"
            for column in account_features.columns
        }
    )
    return edges.join(source, on="source", how="left", maintain_order="left").join(
        target, on="target", how="left", maintain_order="left"
    )
