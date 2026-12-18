# AMLGraphX

AMLGraphX is an open-source Python library for anti-money laundering (AML), fraud detection, and transaction network research. It turns transaction records into inputs for tabular classifiers and graph models, so researchers can compare features, graph representations, and temporal evaluation protocols on the same data.

## What you can do with AMLGraphX

| Use case | Available functionality |
| --- | --- |
| Load and normalize transactions | Map local transaction tables to a canonical schema or use dataset adapters for IBM AML, PaySim, SAML-D, BankSim, Elliptic, and Elliptic++. |
| Build tabular baselines | Generate per-transaction account statistics and network pattern features for classifiers such as XGBoost, LightGBM, and CatBoost. |
| Build graph learning experiments | In an account graph, accounts are nodes and each transaction is a directed edge. In a transaction graph, transactions are nodes. An edge connects two transactions when the first receiver matches the second sender and their time difference satisfies `0 < Δt ≤ edge_delta`. Account graphs also support snapshots and continuous event streams. |
| Evaluate risk rankings | Use chronological splits, PyG batching and temporal neighbor sampling, and metrics such as PR-AUC, Precision@K, and Recall@K. |

## Implemented features

`amlgraphx.tabular.GraphFeaturePreprocessor` represents each transaction as a directed edge between accounts and appends graph features to the input columns. It accepts a numeric matrix in the order `[edge_id, source_id, target_id, timestamp, ...numeric_features]`. The durations below assume timestamps in seconds. Adjust the window parameters if your timestamps use a different unit.

| Feature | How it is computed | Window parameter and default | Enabled by default |
| --- | --- | --- | --- |
| **Fan-in / Fan-out**<br><img src="image/gfp-icons/fan-in-out.png" alt="" width="80"> | Examine incoming transfers to the receiver and outgoing transfers from the sender. For each eligible window containing the current transaction, count distinct counterparties and accumulate pattern counts by bucket. | `fan_tw`, 12 hours | Yes |
| **In-degree / Out-degree**<br><img src="image/gfp-icons/degree.png" alt="" width="80"> | Apply the same rolling histogram logic to the number of incoming or outgoing transfers. Repeated transfers with the same counterparty count individually. | `degree_tw`, 12 hours | No |
| **Scatter–gather**<br><img src="image/gfp-icons/scatter-gather.png" alt="" width="80"> | Treat the current transfer as either the first or last leg of a two-hop pattern. For each candidate origin and destination, intersect the origin’s outgoing neighbors with the destination’s incoming neighbors. Count patterns with at least two distinct intermediaries and bucket them by the number of intermediaries. | `scatter-gather_tw`, 120 hours | No |
| **Temporal cycle**<br><img src="image/gfp-icons/temporal-cycle.png" alt="" width="80"> | Enumerate simple directed cycles through the current transfer. Count an account cycle once if a choice of transfers around it has strictly increasing timestamps from some starting point. Bucket by cycle length. | `temp-cycle_tw`, 480 hours | No |
| **Length-constrained cycle**<br><img src="image/gfp-icons/length-constrained-cycle.png" alt="" width="80"> | Count simple directed cycles through the current transfer with lengths from 2 through `lc-cycle_len`. Bucket by cycle length. | `lc-cycle_tw`, 240 hours. Maximum length defaults to 10. | No |
| **Account structure statistics**<br><img src="image/gfp-icons/account-structure.png" alt="" width="80"> | For sender outflow, sender inflow, receiver outflow, and receiver inflow, compute the distinct counterparty count (`fan`), transfer count (`degree`), and transfers per counterparty (`degree / fan`). The ratio is zero when there are no counterparties. | `vertex_stats_tw`, 480 hours | Yes |
| **Account numeric statistics**<br><img src="image/gfp-icons/account-numeric-statistics.png" alt="" width="80"> | For each of the four account and direction groups, compute selected statistics over each selected numeric column. Available statistics are mean, sum, minimum, maximum, median, population variance, skewness, and kurtosis (the standardized fourth central moment). By default, the timestamp column supplies the mean, sum, variance, skewness, and kurtosis. Use `vertex_stats_cols` to select columns such as amount and `vertex_stats_feats` to select statistics. | `vertex_stats_tw`, 480 hours | Yes |

Histogram bins use their configured values as lower bounds. For example, `bins=[2, 3, 5]` counts patterns of size 2, sizes 3–4, and sizes 5 or greater. Fan and degree update their rolling windows by timestamp group and accumulate contributions from the current batch. Scatter–gather and cycle lookbacks are anchored to the latest timestamp in the graph state. Account statistics use the scored transaction’s timestamp as the anchor. These lookback queries include their lower bound when the corresponding edges are still retained.

### Feature availability at scoring time

`transform()` inserts the entire batch before computing features, so some features can use later transactions from that batch. `transform_causal()` inserts and scores one transaction at a time, using the current transaction and retained history. It requires strictly increasing timestamps, with the first timestamp later than the retained history. Use `fit()` to preload transactions observed before the scoring period.

### Community features

The retained GFP graph can be analyzed with Rust implementations of weighted LPA, directed Louvain, and directed Leiden without igraph. Call `gfp.community_membership(method="leiden", weighting="funding")` to obtain account labels, or `gfp.community_features(method="leiden", weighting="funding")` to obtain account and transaction DataFrames. The default amount column is index 4. Funding weights aggregate transactions by directed account pair using the ExSTraQt IBM weighting rule; `weighting="amount"` instead uses individual transactions. LPA considers both directions; Louvain and Leiden optimize directed modularity. Leiden uses seeded traversal and greedy refinement, so its partition need not match other implementations.

For overlapping communities, call `gfp.ppr_community_membership()` to return seed/member pairs or `gfp.ppr_community_features()` to return account and transaction DataFrames. Native Personalized PageRank runs independently for each seed in GFP's worker pool. It uses the two-hop neighborhood of the strongest 100 funding neighbors per account, damping 0.95, and a threshold of 1% of the highest non-seed score. Features describe internal account roles, transaction counts, degrees, amounts, turnover, and timestamps. The transaction table attaches summaries from each endpoint's own seeded community. Provide amounts in a common currency and select their numeric column with `weight_column`.

Community features describe the entire currently retained graph, including the most recently inserted batch. Compute a snapshot before inserting future transactions when evaluating past-only predictions. Account IDs in the feature DataFrames are hexadecimal representations of the native floating-point IDs. Run the [IBM GFP example](examples/ibm_hi_small_gfp_xgboost.py) with `--mode communities` to inspect the account and transaction features.

### Features for graph models

Use `GraphFeatureSpec` to select numeric input columns such as amount. Transaction attributes become edge features in an account graph, event messages in an account event stream, and node features in a transaction graph. Transaction graph edges can also carry `time_delta`, the elapsed time between the earlier and later transfers.

## Quickstart

Install from the repository with Python 3.12 or later. The current `uv` configuration uses CUDA 13.2 package indexes for PyTorch and PyG. See the [installation guide](docs/getting_started/installation.md).

```console
uv sync
```

The example computes features one transaction at a time. By the final transaction, account 20 has received three transfers from two distinct senders within the default fan window.

```python
import numpy as np

from amlgraphx.tabular import GraphFeaturePreprocessor

transactions = np.array([
    [1, 10, 20, 0, 100.0],
    [2, 10, 20, 60, 50.0],
    [3, 30, 20, 120, 75.0],
])

gfp = GraphFeaturePreprocessor()
gfp.set_params({"vertex_stats_cols": [4]})  # Compute account statistics over amounts.
enriched = gfp.transform_causal(transactions)
model_features = enriched[:, 3:]  # Drop the transaction ID and both account IDs.
```

### IBM HI-Small examples

| Example | What it shows |
| --- | --- |
| [GFP and XGBoost](examples/ibm_hi_small_gfp_xgboost.py) | Select `--mode features`, `communities`, or `train`. |
| [Graph batching](examples/ibm_graph_batching.py) | Account and transaction graphs, snapshot batches, and event streams. |
| [Static transaction experiment](examples/ibm_transaction_static_experiment.py) | Transaction-node classification with chronological targets. |
| [Stateful event experiment](examples/ibm_event_stream_experiment.py) | Select `--model jodie` or `--model tgn` for the educational model variants. |
| [Event neighbor sampling](examples/ibm_event_stream_neighbor_sampling.py) | Stateless scoring with causal event neighborhoods. |

Run these examples from the repository root with `uv run python examples/<script>.py --help`.

### Guides

- [Build a PyG account graph from a transaction table](docs/getting_started/quickstart.md)
- [Graph representations and temporal evaluation protocols](docs/concepts/index.md)
- [Dataset adapters](docs/datasets/index.md)

## License

[Apache License 2.0](LICENSE)
