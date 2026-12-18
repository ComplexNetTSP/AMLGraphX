from datetime import datetime, timedelta

import polars as pl
import pytest

from amlgraphx.graph import (
    aggregate_account_edges,
    attach_community_features,
    build_time_aware_account_graph,
    community_features,
    funding_edge_weights,
    leiden_communities,
)
from amlgraphx.split import split_transactions_by_time


def transactions():
    return pl.DataFrame(
        {
            "source": ["A", "A", "B", "C", "D"],
            "target": ["B", "B", "A", "D", "C"],
            "amount": [100.0, 200.0, 50.0, 10.0, 20.0],
            "timestamp": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(5)],
        }
    )


def test_cumulative_split():
    train, validation, test = split_transactions_by_time(
        transactions(), train_ratio=0.6, validation_ratio=0.2
    )
    assert [x.targets.height for x in (train, validation, test)] == [3, 1, 1]
    assert [x.context.height for x in (train, validation, test)] == [3, 4, 5]
    assert (
        validation.context["timestamp"].max() == validation.targets["timestamp"].max()
    )


def test_aggregate_weights_and_communities():
    graph = build_time_aware_account_graph(transactions())
    edges = aggregate_account_edges(graph, amount_column="amount")
    assert edges.filter((pl.col("source") == "A") & (pl.col("target") == "B")).select(
        "amount", "transaction_count"
    ).row(0) == (300.0, 2)
    assert (
        edges.filter((pl.col("source") == "B") & (pl.col("target") == "A"))[
            "amount"
        ].item()
        == 50.0
    )
    weighted = funding_edge_weights(edges)
    assert weighted.filter(pl.col("source") == "A")["weight"].item() == pytest.approx(
        2.0
    )
    membership = leiden_communities(graph, weighted, seed=3)
    assert membership.equals(leiden_communities(graph, weighted, seed=3))
    assert set(membership["node_id"]) == {"A", "B", "C", "D"}


def test_features_and_mapping():
    graph = build_time_aware_account_graph(transactions())
    membership = pl.DataFrame(
        {"node_id": ["A", "B", "C", "D"], "community_id": [0, 0, 1, 1]}
    )
    features = community_features(graph, membership, amount_column="amount")
    first = features.filter(pl.col("community_id") == 0).row(0, named=True)
    assert first["num_accounts"] == 2
    assert first["num_transactions"] == 3
    assert first["num_passthrough"] == 2
    assert first["max_in_degree"] == 1
    assert first["out_amount_max"] == 300
    assert first["time_span"] == timedelta(days=2)
    nodes, edges = attach_community_features(graph, membership, features)
    assert nodes.height == 4
    assert edges.height == 5
    assert edges["source_num_accounts"].to_list() == [2] * 5


def test_community_amount_totals_do_not_overflow_uint32():
    data = (
        transactions()
        .head(2)
        .with_columns(pl.lit(3_000_000_000, dtype=pl.UInt32).alias("amount"))
    )
    graph = build_time_aware_account_graph(data)
    membership = graph.nodes.select("node_id").with_columns(
        pl.lit(0).alias("community_id")
    )
    features = community_features(graph, membership, amount_column="amount")
    assert features.select("out_amount_max", "in_amount_max").row(0) == (
        6_000_000_000,
        6_000_000_000,
    )


def test_invalid_weights():
    with pytest.raises(ValueError, match="positive"):
        funding_edge_weights(
            pl.DataFrame({"source": ["A"], "target": ["B"], "amount": [0.0]})
        )


def test_cross_community_edges_and_isolates():
    from amlgraphx.graph import AccountGraph

    graph = build_time_aware_account_graph(transactions())
    nodes = pl.concat([graph.nodes, pl.DataFrame({"node_id": ["E"]})])
    graph = AccountGraph(nodes=nodes, edges=graph.edges)
    membership = pl.DataFrame(
        {"node_id": ["A", "B", "C", "D", "E"], "community_id": [0, 1, 1, 1, 2]}
    )
    features = community_features(graph, membership, amount_column="amount")
    first = features.filter(pl.col("community_id") == 0).row(0, named=True)
    isolated = features.filter(pl.col("community_id") == 2).row(0, named=True)
    assert first["num_transactions"] == 0
    assert isolated["num_accounts"] == 1
    assert isolated["num_transactions"] == 0
    assert isolated["time_span"] is None
    weights = funding_edge_weights(
        aggregate_account_edges(graph, amount_column="amount")
    )
    assert "E" in leiden_communities(graph, weights)["node_id"].to_list()


def test_tied_times_and_zero_validation_targets():
    data = transactions().with_columns(pl.lit(datetime(2024, 1, 1)).alias("timestamp"))
    train, validation, test = split_transactions_by_time(
        data, train_ratio=0.6, validation_ratio=0.1
    )
    assert train.targets["source"].to_list() == ["A", "A", "B"]
    assert validation.targets.height == 0
    assert test.targets.height == 2
    assert validation.context.height == 3


def test_community_features_ignore_input_community_columns():
    frame = transactions().with_columns(
        pl.lit(999).alias("community_id"),
        pl.lit(999).alias("target_community"),
    )
    graph = build_time_aware_account_graph(frame)
    membership = pl.DataFrame(
        {"node_id": ["A", "B", "C", "D"], "community_id": [0, 0, 1, 1]}
    )
    features = community_features(graph, membership, amount_column="amount")
    assert features.sort("community_id")["num_transactions"].to_list() == [3, 2]


def test_target_selection_survives_invalid_history_endpoints():
    frame = (
        transactions()
        .with_row_index("transaction_id")
        .with_columns(
            pl.when(pl.col("transaction_id") == 0)
            .then(pl.lit(""))
            .otherwise(pl.col("source"))
            .alias("source")
        )
    )
    _, validation, _ = split_transactions_by_time(frame)
    graph = build_time_aware_account_graph(validation.context)
    targets = graph.edges.join(
        validation.targets.select(pl.col("transaction_id").cast(pl.String)),
        on="transaction_id",
        how="semi",
        maintain_order="left",
    )
    assert targets["transaction_id"].to_list() == ["3"]


def test_native_lpa_and_louvain():
    from amlgraphx.graph import louvain_communities, lpa_communities

    graph = build_time_aware_account_graph(transactions())
    edges = funding_edge_weights(aggregate_account_edges(graph, amount_column="amount"))
    for detect in (lpa_communities, louvain_communities):
        result = detect(graph, edges)
        assert result["node_id"].to_list() == graph.nodes["node_id"].to_list()
        assert result.equals(detect(graph, edges))
        by_node = dict(result.rows())
        assert by_node["A"] == by_node["B"]
        assert by_node["C"] == by_node["D"]
        assert by_node["A"] != by_node["C"]


def test_gfp_active_snapshot_reflects_eviction():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    processor = GraphFeaturePreprocessor()
    processor.set_params({"time_window": 10.0})
    processor.fit(np.array([[1, 1, 2, 0, 100], [2, 2, 3, 5, 200]], dtype=float))
    processor.partial_fit(np.array([[3, 3, 4, 10, 300]], dtype=float))
    snapshot = processor.active_transactions()
    assert [row[0] for row in snapshot] == [2, 3]
    snapshot[0][4] = -1
    assert processor.active_transactions()[0][4] == 200


def test_gfp_community_membership_uses_only_retained_edges():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    processor = GraphFeaturePreprocessor()
    processor.set_params({"time_window": 10.0})
    processor.fit(
        np.array([[1, 1, 2, 0, 100], [2, 3, 4, 9, 50], [3, 4, 3, 10, 50]], dtype=float)
    )
    for method in ("lpa", "louvain", "leiden"):
        membership = dict(processor.community_membership(method=method))
        assert set(membership) == {3, 4}
        assert membership[3] == membership[4]
    assert processor.active_edge_count == 2
    with pytest.raises(ValueError, match="missing"):
        processor.community_membership(method="lpa", weight_column=5)


def test_native_leiden_weakly_connected_on_random_directed_graphs():
    import numpy as np
    from amlgraphx._native._core import detect_communities

    rng = np.random.default_rng(734)
    for _ in range(100):
        node_count = int(rng.integers(3, 25))
        sources, targets = np.where(rng.random((node_count, node_count)) < 0.14)
        weights = rng.uniform(0.01, 4, len(sources))
        labels = detect_communities(
            node_count,
            sources.astype(np.uint64),
            targets.astype(np.uint64),
            weights,
            "leiden",
            100,
        )
        adjacency = [set() for _ in range(node_count)]
        for source, target in zip(sources, targets):
            adjacency[source].add(target)
            adjacency[target].add(source)
        for label in set(labels):
            members = {node for node, value in enumerate(labels) if value == label}
            reached = {next(iter(members))}
            frontier = list(reached)
            while frontier:
                for neighbor in adjacency[frontier.pop()] & members - reached:
                    reached.add(neighbor)
                    frontier.append(neighbor)
            assert reached == members


def test_gfp_funding_weights_match_account_graph_membership():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    rows = np.array(
        [
            [1, 1, 2, 1, 100],
            [2, 1, 2, 2, 200],
            [3, 2, 1, 3, 30],
            [4, 3, 4, 4, 80],
            [5, 4, 3, 5, 100],
        ],
        dtype=float,
    )
    processor = GraphFeaturePreprocessor()
    processor.set_params({"time_window": 100.0})
    processor.fit(rows)
    frame = pl.DataFrame(
        {
            "source": rows[:, 1].astype(str),
            "target": rows[:, 2].astype(str),
            "amount": rows[:, 4],
            "timestamp": [
                datetime(2024, 1, 1) + timedelta(seconds=int(x)) for x in rows[:, 3]
            ],
        }
    )
    graph = build_time_aware_account_graph(frame)
    weighted = funding_edge_weights(
        aggregate_account_edges(graph, amount_column="amount")
    )
    expected = dict(leiden_communities(graph, weighted, seed=7).rows())
    actual = dict(
        processor.community_membership(method="leiden", weighting="funding", seed=7)
    )
    for left, left_label in actual.items():
        for right, right_label in actual.items():
            assert (left_label == right_label) == (
                expected[str(left)] == expected[str(right)]
            )


def test_gfp_community_features_use_retained_graph():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    processor = GraphFeaturePreprocessor()
    processor.set_params({"time_window": 10.0})
    processor.fit(
        np.array([[1, 1, 2, 0, 100], [2, 3, 4, 9, 50], [3, 4, 3, 10, 50]], dtype=float)
    )
    accounts, edges = processor.community_features(method="leiden", weighting="funding")
    assert accounts.height == 2
    assert edges.height == 2
    assert edges["source_num_transactions"].to_list() == [2, 2]
    assert edges["source_time_span"].to_list() == [1.0, 1.0]
    assert processor.active_edge_count == 2


def test_funding_weights_reject_overflowed_totals():
    edges = pl.DataFrame(
        {"source": ["A", "A"], "target": ["B", "C"], "amount": [1e308, 1e308]}
    )
    with pytest.raises(ValueError, match="overflowed"):
        funding_edge_weights(edges)


def test_native_community_weight_scaling_and_overflow():
    import numpy as np
    from amlgraphx._native._core import detect_communities

    source = np.array([0, 1, 2, 3, 1], dtype=np.uint64)
    target = np.array([1, 0, 3, 2, 2], dtype=np.uint64)
    weights = np.array([10, 10, 10, 10, 0.1], dtype=np.float64)
    for method in ("louvain", "leiden"):
        expected = detect_communities(4, source, target, weights, method, 100, 42)
        for scale in (1e-200, 1e200):
            assert (
                detect_communities(4, source, target, weights * scale, method, 100, 42)
                == expected
            )
    with pytest.raises(ValueError, match="supported range"):
        detect_communities(
            2, source[:2], target[:2], np.array([1e308, 1e308]), "leiden", 100, 42
        )


def test_native_parallel_edges_match_aggregated_edges():
    import numpy as np
    from amlgraphx._native._core import detect_communities

    sources = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint64)
    targets = np.array([1, 1, 0, 2, 1, 2], dtype=np.uint64)
    weights = np.array([1, 2, 3, 0.5, 0.5, 4], dtype=np.float64)
    aggregated_sources = np.array([0, 1, 1, 2, 2], dtype=np.uint64)
    aggregated_targets = np.array([1, 0, 2, 1, 2], dtype=np.uint64)
    aggregated_weights = np.array([3, 3, 0.5, 0.5, 4], dtype=np.float64)
    for method in ("lpa", "louvain", "leiden"):
        parallel = detect_communities(4, sources, targets, weights, method, 100, 42)
        aggregated = detect_communities(
            4,
            aggregated_sources,
            aggregated_targets,
            aggregated_weights,
            method,
            100,
            42,
        )
        for left in range(4):
            for right in range(4):
                assert (parallel[left] == parallel[right]) == (
                    aggregated[left] == aggregated[right]
                )


def test_gfp_community_features_handles_empty_state_and_rejects_bad_weights():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    processor = GraphFeaturePreprocessor()
    for method in ("lpa", "louvain", "leiden"):
        accounts, edges = processor.community_features(method=method)
        assert accounts.height == edges.height == 0
    processor.fit(np.array([[1, 1, 2, 1, -3]], dtype=float))
    for weighting in ("amount", "funding"):
        with pytest.raises(ValueError, match="nonnegative"):
            processor.community_membership(method="leiden", weighting=weighting)
    assert processor.active_edge_count == 1


def test_gfp_ppr_communities_and_features():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    # The two copies of 1 -> 2 count as transactions but form one account pair.
    rows = np.array(
        [[1, 7, 8, 0, 50], [2, 1, 2, 10, 10], [3, 1, 2, 11, 20], [4, 2, 3, 12, 30]],
        dtype=float,
    )
    serial = GraphFeaturePreprocessor()
    parallel = GraphFeaturePreprocessor()
    for processor, threads in ((serial, 1), (parallel, 2)):
        processor.set_params({"time_window": 10.0, "num_threads": threads})
        processor.fit(rows[:3])
        processor.partial_fit(rows[3:])

    expected = [
        (float(seed), float(member)) for seed in range(1, 4) for member in range(1, 4)
    ]
    assert (
        serial.ppr_community_membership()
        == parallel.ppr_community_membership()
        == expected
    )
    accounts, transactions = serial.ppr_community_features()
    for actual, other in zip(
        (accounts, transactions), parallel.ppr_community_features()
    ):
        assert actual.equals(other)
    assert transactions["edge_id"].to_list() == [2, 3, 4]
    assert transactions["source_num_transactions"].to_list() == [3, 3, 3]
    assert transactions["target_num_accounts"].to_list() == [3, 3, 3]
    summary = accounts.row(0, named=True)
    assert summary["num_passthrough"] == 1
    assert summary["num_source_only"] == summary["num_target_only"] == 1
    assert summary["max_in_degree"] == summary["max_out_degree"] == 1
    assert summary["in_amount_mean"] == summary["out_weighted_amount_mean"] == 30
    assert summary["turnover"] == 30
    assert summary["time_span"] == 2
    assert summary["time_std"] == 1
    assert summary["time_weighted_mean"] == pytest.approx(4 / 3)
    assert summary["time_weighted_median"] == pytest.approx(1.4)


def test_gfp_ppr_empty_and_zero_weight_snapshot():
    import numpy as np

    from amlgraphx.tabular import GraphFeaturePreprocessor

    processor = GraphFeaturePreprocessor()
    accounts, transactions = processor.ppr_community_features()
    assert processor.ppr_community_membership() == []
    assert accounts.is_empty() and transactions.is_empty()
    processor.fit(np.array([[1, 1, 2, 0, 0]], dtype=float))
    assert processor.ppr_community_membership() == [(1.0, 1.0), (2.0, 2.0)]
    accounts, transactions = processor.ppr_community_features()
    assert accounts["num_transactions"].to_list() == [0, 0]
    assert transactions["source_time_span"].to_list() == [None]
