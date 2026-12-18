//! Community detection on immutable snapshots of directed weighted graphs.
//!
//! Node IDs are dense indices. Incoming and outgoing adjacency are stored
//! separately so algorithms can account for direction without scanning edges.

use std::collections::{BTreeSet, HashMap};

pub(crate) struct FundingEdge {
    pub(crate) source: usize,
    pub(crate) target: usize,
    pub(crate) amount: f64,
    pub(crate) ratio: f64,
    pub(crate) weight: f64,
}

/// Aggregate ordered pairs and calculate the IBM funding weights once.
pub(crate) fn funding_edges(
    node_count: usize,
    rows: &[(usize, usize, f64)],
) -> Result<Vec<FundingEdge>, String> {
    let mut amounts = HashMap::<_, f64>::new();
    for &(source, target, amount) in rows {
        *amounts.entry((source, target)).or_default() += amount;
    }
    let mut pairs: Vec<_> = amounts.into_iter().collect();
    pairs.sort_unstable_by_key(|(pair, _)| *pair);
    let mut debit = vec![0.0; node_count];
    let mut credit = vec![0.0; node_count];
    for &((source, target), amount) in &pairs {
        if !amount.is_finite() {
            return Err("aggregated amounts must be finite".into());
        }
        debit[source] += amount;
        credit[target] += amount;
    }
    if debit.iter().chain(&credit).any(|total| !total.is_finite()) {
        return Err("aggregated amount totals overflowed".into());
    }
    let mut edges = Vec::with_capacity(pairs.len());
    let mut max_ratio = 0.0_f64;
    for ((source, target), amount) in pairs {
        let ratio = if amount > 0.0 {
            amount / debit[source] + amount / credit[target]
        } else {
            0.0
        };
        max_ratio = max_ratio.max(ratio);
        edges.push(FundingEdge {
            source,
            target,
            amount,
            ratio,
            weight: 0.0,
        });
    }
    if max_ratio > 0.0 {
        for edge in &mut edges {
            edge.weight = edge.amount * (edge.ratio / max_ratio);
        }
    }
    Ok(edges)
}

/// Shuffle indices reproducibly with SplitMix64 and Fisher-Yates.
fn shuffle(values: &mut [usize], state: &mut u64) {
    for index in (1..values.len()).rev() {
        *state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        value ^= value >> 31;
        values.swap(index, (value % (index as u64 + 1)) as usize);
    }
}

/// Directed weighted adjacency used for community detection.
pub(crate) struct CommunityGraph {
    pub(crate) outgoing: Vec<Vec<(usize, f64)>>,
    pub(crate) incoming: Vec<Vec<(usize, f64)>>,
}

impl CommunityGraph {
    pub(crate) fn new(node_count: usize, edges: &[(usize, usize, f64)]) -> Result<Self, String> {
        let mut graph = Self {
            outgoing: vec![Vec::new(); node_count],
            incoming: vec![Vec::new(); node_count],
        };
        let mut total_weight = 0.0;
        for &(source, target, weight) in edges {
            if source >= node_count || target >= node_count {
                return Err("edge endpoint exceeds node count".into());
            }
            if !weight.is_finite() || weight < 0.0 {
                return Err("edge weights must be finite and nonnegative".into());
            }
            total_weight += weight;
            if total_weight > f64::MAX / 2.0 || !total_weight.is_finite() {
                return Err("total edge weight exceeds supported range".into());
            }
            graph.outgoing[source].push((target, weight));
            graph.incoming[target].push((source, weight));
        }
        Ok(graph)
    }

    /// Improve directed modularity by moving one node at a time.
    fn local_move(&self, labels: &mut [usize]) -> bool {
        let order: Vec<_> = (0..labels.len()).collect();
        self.local_move_ordered(labels, &order)
    }

    fn local_move_ordered(&self, labels: &mut [usize], order: &[usize]) -> bool {
        let n = labels.len();
        let outgoing: Vec<f64> = self
            .outgoing
            .iter()
            .map(|edges| edges.iter().map(|e| e.1).sum())
            .collect();
        let incoming: Vec<f64> = self
            .incoming
            .iter()
            .map(|edges| edges.iter().map(|e| e.1).sum())
            .collect();
        let total: f64 = outgoing.iter().sum();
        if total == 0.0 {
            return false;
        }
        let mut community_out = vec![0.0; n];
        let mut community_in = vec![0.0; n];
        let mut community_size = vec![0usize; n];
        for node in 0..n {
            community_out[labels[node]] += outgoing[node];
            community_in[labels[node]] += incoming[node];
            community_size[labels[node]] += 1;
        }
        let mut empty: BTreeSet<_> = (0..n).filter(|&id| community_size[id] == 0).collect();
        let mut any_changed = false;
        loop {
            let mut changed = false;
            for &node in order {
                let old = labels[node];
                let mut incident = HashMap::<usize, f64>::new();
                for &(neighbor, weight) in self.outgoing[node].iter().chain(&self.incoming[node]) {
                    if neighbor != node && weight > 0.0 {
                        *incident.entry(labels[neighbor]).or_default() += weight;
                    }
                }
                community_out[old] -= outgoing[node];
                community_in[old] -= incoming[node];
                community_size[old] -= 1;
                if community_size[old] == 0 {
                    empty.insert(old);
                }
                let score = |community: usize| {
                    incident.get(&community).copied().unwrap_or(0.0)
                        - ((outgoing[node] / total) * community_in[community]
                            + (incoming[node] / total) * community_out[community])
                };
                let mut best = old;
                let mut best_score = score(old);
                let mut candidates: Vec<_> = incident.keys().copied().collect();
                if let Some(&unused) = empty.first() {
                    candidates.push(unused);
                }
                candidates.sort_unstable();
                candidates.dedup();
                for candidate in candidates {
                    let candidate_score = score(candidate);
                    if candidate_score > best_score + 1e-12 * total {
                        best = candidate;
                        best_score = candidate_score;
                    }
                }
                labels[node] = best;
                community_out[best] += outgoing[node];
                community_in[best] += incoming[node];
                community_size[best] += 1;
                empty.remove(&best);
                changed |= best != old;
            }
            any_changed |= changed;
            if !changed {
                break;
            }
        }
        any_changed
    }

    /// Louvain aggregation preserving the direction and total weight of edges.
    pub(crate) fn louvain(&self) -> Vec<usize> {
        let mut original: Vec<usize> = (0..self.outgoing.len()).collect();
        let mut graph = CommunityGraph {
            outgoing: self.outgoing.clone(),
            incoming: self.incoming.clone(),
        };
        loop {
            let mut labels: Vec<usize> = (0..graph.outgoing.len()).collect();
            if !graph.local_move(&mut labels) {
                break;
            }
            let mut groups = HashMap::new();
            let mut next = 0;
            for label in &mut labels {
                *label = *groups.entry(*label).or_insert_with(|| {
                    let id = next;
                    next += 1;
                    id
                });
            }
            for node in &mut original {
                *node = labels[*node];
            }
            if next == graph.outgoing.len() {
                break;
            }
            graph = graph.aggregate(&labels, next);
        }
        original
    }

    /// Leiden multilevel partitioning with deterministic greedy refinement.
    pub(crate) fn leiden(&self, seed: u64) -> Vec<usize> {
        let mut random_state = seed;
        let mut graph = CommunityGraph {
            outgoing: self.outgoing.clone(),
            incoming: self.incoming.clone(),
        };
        let mut original: Vec<usize> = (0..self.outgoing.len()).collect();
        let mut parent: Vec<usize> = (0..self.outgoing.len()).collect();
        loop {
            let mut order: Vec<_> = (0..parent.len()).collect();
            shuffle(&mut order, &mut random_state);
            graph.local_move_ordered(&mut parent, &order);
            shuffle(&mut order, &mut random_state);
            let refined = graph.refine_partition_ordered(&parent, &order);
            let mut groups = HashMap::new();
            let mut count = 0;
            let refined: Vec<usize> = refined
                .into_iter()
                .map(|label| {
                    *groups.entry(label).or_insert_with(|| {
                        let id = count;
                        count += 1;
                        id
                    })
                })
                .collect();
            if count == graph.outgoing.len() {
                let labels: Vec<_> = original.iter().map(|&node| parent[node]).collect();
                return self.split_disconnected(&labels);
            }
            let mut next_parent = vec![0; count];
            for node in 0..parent.len() {
                next_parent[refined[node]] = parent[node];
            }
            let mut parent_ids = HashMap::new();
            let mut next = 0;
            for label in &mut next_parent {
                *label = *parent_ids.entry(*label).or_insert_with(|| {
                    let id = next;
                    next += 1;
                    id
                });
            }
            for node in &mut original {
                *node = refined[*node];
            }
            graph = graph.aggregate(&refined, count);
            parent = next_parent;
        }
    }

    /// Split each label into weakly connected components on positive-weight edges.
    fn split_disconnected(&self, labels: &[usize]) -> Vec<usize> {
        let mut components = vec![usize::MAX; labels.len()];
        let mut stack = Vec::new();
        for root in 0..labels.len() {
            if components[root] != usize::MAX {
                continue;
            }
            components[root] = root;
            stack.push(root);
            while let Some(node) = stack.pop() {
                for &(neighbor, weight) in self.outgoing[node].iter().chain(&self.incoming[node]) {
                    if weight > 0.0
                        && labels[neighbor] == labels[root]
                        && components[neighbor] == usize::MAX
                    {
                        components[neighbor] = root;
                        stack.push(neighbor);
                    }
                }
            }
        }
        components
    }

    /// Refine a partition by merging singleton nodes within each parent.
    /// A merge requires positive directed modularity gain and connectivity
    /// against the parent's directed configuration-model expectation.
    #[cfg(test)]
    fn refine_partition(&self, parent: &[usize]) -> Vec<usize> {
        self.refine_partition_ordered(parent, &(0..parent.len()).collect::<Vec<_>>())
    }

    fn refine_partition_ordered(&self, parent: &[usize], order: &[usize]) -> Vec<usize> {
        let n = parent.len();
        let outgoing: Vec<f64> = self
            .outgoing
            .iter()
            .map(|edges| edges.iter().map(|e| e.1).sum())
            .collect();
        let incoming: Vec<f64> = self
            .incoming
            .iter()
            .map(|edges| edges.iter().map(|e| e.1).sum())
            .collect();
        let total: f64 = outgoing.iter().sum();
        let mut refined: Vec<usize> = (0..n).collect();
        if total == 0.0 {
            return refined;
        }
        let mut parent_out = vec![0.0; n];
        let mut parent_in = vec![0.0; n];
        for node in 0..n {
            parent_out[parent[node]] += outgoing[node];
            parent_in[parent[node]] += incoming[node];
        }
        let mut group_out = outgoing.clone();
        let mut group_in = incoming.clone();
        let mut group_size = vec![1usize; n];
        let mut group_cut: Vec<f64> = (0..n)
            .map(|node| {
                self.outgoing[node]
                    .iter()
                    .chain(&self.incoming[node])
                    .filter(|&&(neighbor, _)| neighbor != node && parent[neighbor] == parent[node])
                    .map(|edge| edge.1)
                    .sum()
            })
            .collect();
        for &node in order {
            if group_size[refined[node]] != 1 {
                continue;
            }
            let mut incident = HashMap::<usize, f64>::new();
            let mut node_cut = 0.0;
            for &(neighbor, weight) in self.outgoing[node].iter().chain(&self.incoming[node]) {
                if neighbor != node && parent[neighbor] == parent[node] {
                    node_cut += weight;
                    *incident.entry(refined[neighbor]).or_default() += weight;
                }
            }
            let expected_cut = (outgoing[node] / total)
                * (parent_in[parent[node]] - incoming[node])
                + (incoming[node] / total) * (parent_out[parent[node]] - outgoing[node]);
            if node_cut + 1e-12 * total < expected_cut {
                continue;
            }
            let mut candidates: Vec<_> = incident.into_iter().collect();
            candidates.sort_unstable_by_key(|item| item.0);
            let mut best = refined[node];
            let mut best_gain = 0.0;
            for (group, connection) in candidates {
                if group == refined[node] || group_size[group] == 0 {
                    continue;
                }
                let group_expected = (group_out[group] / total)
                    * (parent_in[parent[node]] - group_in[group])
                    + (group_in[group] / total) * (parent_out[parent[node]] - group_out[group]);
                if group_cut[group] + 1e-12 * total < group_expected {
                    continue;
                }
                let gain = connection
                    - ((outgoing[node] / total) * group_in[group]
                        + (incoming[node] / total) * group_out[group]);
                if gain > best_gain + 1e-12 * total {
                    best = group;
                    best_gain = gain;
                }
            }
            let old = refined[node];
            if best != old {
                let connection: f64 = self.outgoing[node]
                    .iter()
                    .chain(&self.incoming[node])
                    .filter(|&&(neighbor, _)| neighbor != node && refined[neighbor] == best)
                    .map(|edge| edge.1)
                    .sum();
                group_cut[best] += group_cut[old] - 2.0 * connection;
                refined[node] = best;
                group_size[old] = 0;
                group_size[best] += 1;
                group_out[best] += outgoing[node];
                group_in[best] += incoming[node];
            }
        }
        refined
    }

    /// Collapse each partition to a node while preserving directed edge weights.
    fn aggregate(&self, labels: &[usize], node_count: usize) -> Self {
        let mut weights = HashMap::<(usize, usize), f64>::new();
        for (source, neighbors) in self.outgoing.iter().enumerate() {
            for &(target, weight) in neighbors {
                *weights.entry((labels[source], labels[target])).or_default() += weight;
            }
        }
        let mut edges: Vec<_> = weights.into_iter().map(|((s, t), w)| (s, t, w)).collect();
        edges.sort_unstable_by_key(|&(s, t, _)| (s, t));
        CommunityGraph::new(node_count, &edges).expect("aggregated edges remain valid")
    }

    /// Asynchronous weighted label propagation using both edge directions.
    ///
    /// Vertices are visited in ascending order. The current label wins ties;
    /// otherwise the smallest tied label is chosen. Zero-weight edges do not
    /// contribute. max_iterations bounds oscillation for unusual self-loops.
    pub(crate) fn label_propagation(&self, max_iterations: usize) -> Vec<usize> {
        let mut labels: Vec<_> = (0..self.outgoing.len()).collect();
        for _ in 0..max_iterations {
            let mut changed = false;
            for node in 0..labels.len() {
                let mut scores = HashMap::<usize, f64>::new();
                for &(neighbor, weight) in self.outgoing[node].iter().chain(&self.incoming[node]) {
                    if weight > 0.0 {
                        *scores.entry(labels[neighbor]).or_default() += weight;
                    }
                }
                let current = labels[node];
                let mut best_label = current;
                let mut best_score = scores.get(&current).copied().unwrap_or(0.0);
                for (label, score) in scores {
                    if score > best_score
                        || (score == best_score && best_label != current && label < best_label)
                    {
                        best_label = label;
                        best_score = score;
                    }
                }
                if best_label != current {
                    labels[node] = best_label;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        labels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpa_respects_weights_and_isolates() {
        let graph = CommunityGraph::new(4, &[(0, 1, 2.0), (1, 2, 0.0)]).unwrap();
        let labels = graph.label_propagation(20);
        assert_eq!(labels[0], labels[1]);
        assert_ne!(labels[1], labels[2]);
        assert_ne!(labels[2], labels[3]);
    }

    #[test]
    fn rejects_invalid_edges() {
        assert!(CommunityGraph::new(2, &[(0, 2, 1.0)]).is_err());
        assert!(CommunityGraph::new(2, &[(0, 1, f64::NAN)]).is_err());
        assert!(CommunityGraph::new(2, &[(0, 1, 1e308), (1, 0, 1e308)]).is_err());
    }

    fn modularity(graph: &CommunityGraph, labels: &[usize]) -> f64 {
        let out: Vec<f64> = graph
            .outgoing
            .iter()
            .map(|v| v.iter().map(|e| e.1).sum())
            .collect();
        let incoming: Vec<f64> = graph
            .incoming
            .iter()
            .map(|v| v.iter().map(|e| e.1).sum())
            .collect();
        let total: f64 = out.iter().sum();
        if total == 0.0 {
            return 0.0;
        }
        let mut internal = 0.0;
        for (source, neighbors) in graph.outgoing.iter().enumerate() {
            for &(target, weight) in neighbors {
                if labels[source] == labels[target] {
                    internal += weight;
                }
            }
        }
        let mut expected = 0.0;
        for source in 0..labels.len() {
            for target in 0..labels.len() {
                if labels[source] == labels[target] {
                    expected += out[source] * incoming[target];
                }
            }
        }
        internal / total - expected / (total * total)
    }

    #[test]
    fn directed_modularity_move_matches_exhaustive_improvement() {
        let graph = CommunityGraph::new(
            4,
            &[
                (0, 1, 2.0),
                (1, 0, 1.0),
                (1, 2, 3.0),
                (2, 3, 4.0),
                (3, 2, 2.0),
                (2, 2, 1.0),
            ],
        )
        .unwrap();
        let mut labels = vec![0, 1, 2, 3];
        let before = modularity(&graph, &labels);
        graph.local_move(&mut labels);
        assert!(modularity(&graph, &labels) >= before);
        let score = modularity(&graph, &labels);
        for node in 0..labels.len() {
            for destination in 0..labels.len() {
                let mut candidate = labels.clone();
                candidate[node] = destination;
                assert!(modularity(&graph, &candidate) <= score + 1e-12);
            }
        }
    }

    #[test]
    fn louvain_groups_dense_pairs_and_keeps_isolate() {
        let graph = CommunityGraph::new(
            5,
            &[
                (0, 1, 10.0),
                (1, 0, 10.0),
                (2, 3, 10.0),
                (3, 2, 10.0),
                (1, 2, 0.1),
            ],
        )
        .unwrap();
        let labels = graph.louvain();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[1], labels[2]);
        assert_ne!(labels[4], labels[0]);
        assert_ne!(labels[4], labels[2]);
    }

    #[test]
    fn leiden_tracks_original_nodes_across_aggregation() {
        let graph = CommunityGraph::new(
            5,
            &[
                (0, 1, 10.0),
                (1, 0, 10.0),
                (2, 3, 10.0),
                (3, 2, 10.0),
                (1, 2, 0.1),
            ],
        )
        .unwrap();
        let labels = graph.leiden(42);
        assert_eq!(labels, graph.leiden(42));
        assert_eq!(labels.len(), 5);
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
        assert_ne!(labels[4], labels[0]);
        assert_ne!(labels[4], labels[2]);
    }

    #[test]
    fn leiden_splits_disconnected_parent_at_termination() {
        let graph = CommunityGraph::new(
            7,
            &[
                (0, 0, 96.0),
                (0, 1, 96.0),
                (1, 0, 96.0),
                (4, 0, 29.0),
                (5, 1, 69.0),
                (6, 0, 96.0),
            ],
        )
        .unwrap();
        let labels = graph.leiden(42);
        assert_ne!(labels[4], labels[6]);
        assert_eq!(labels[0], labels[1]);
    }

    #[test]
    fn refinement_stays_inside_parent_and_joins_connected_nodes() {
        let graph = CommunityGraph::new(
            4,
            &[
                (0, 1, 10.0),
                (1, 0, 10.0),
                (2, 3, 10.0),
                (3, 2, 10.0),
                (1, 2, 1.0),
            ],
        )
        .unwrap();
        let parent = vec![0, 0, 1, 1];
        let refined = graph.refine_partition(&parent);
        assert_eq!(refined[0], refined[1]);
        assert_eq!(refined[2], refined[3]);
        assert_ne!(refined[1], refined[2]);
    }

    #[test]
    fn refinement_updates_boundary_after_repeated_merges() {
        let graph = CommunityGraph::new(
            5,
            &[
                (0, 1, 5.0),
                (1, 0, 4.0),
                (0, 2, 5.0),
                (2, 0, 4.0),
                (0, 3, 5.0),
                (3, 0, 4.0),
                (4, 4, 100.0),
            ],
        )
        .unwrap();
        let labels = graph.refine_partition(&[0, 0, 0, 0, 4]);
        assert!(labels[..4].iter().all(|&label| label == labels[0]));
        assert_ne!(labels[0], labels[4]);
    }

    #[test]
    fn aggregation_preserves_directed_modularity_and_parallel_edges() {
        let graph = CommunityGraph::new(
            4,
            &[
                (0, 1, 2.0),
                (0, 1, 3.0),
                (1, 0, 7.0),
                (1, 2, 4.0),
                (2, 1, 1.0),
                (2, 3, 6.0),
                (3, 3, 8.0),
            ],
        )
        .unwrap();
        let labels = vec![0, 0, 1, 1];
        let aggregate = graph.aggregate(&labels, 2);
        assert_eq!(aggregate.outgoing[0], vec![(0, 12.0), (1, 4.0)]);
        assert_eq!(aggregate.outgoing[1], vec![(0, 1.0), (1, 14.0)]);
        assert!((modularity(&graph, &labels) - modularity(&aggregate, &[0, 1])).abs() < 1e-12);
    }

    #[test]
    fn local_move_can_split_a_preexisting_community() {
        let graph = CommunityGraph::new(3, &[(0, 1, 10.0), (1, 0, 10.0), (2, 2, 10.0)]).unwrap();
        let mut labels = vec![0, 0, 0];
        assert!(graph.local_move(&mut labels));
        assert_eq!(labels[0], labels[1]);
        assert_ne!(labels[0], labels[2]);
    }
}

/// One coarse-grained Python call constructs the index and runs the algorithm.
#[pyo3::pyfunction]
#[pyo3(signature = (node_count, sources, targets, weights, method, max_iterations, seed=42))]
#[allow(clippy::too_many_arguments)] // PyO3 exposes each input array and algorithm option.
pub(crate) fn detect_communities(
    py: pyo3::Python<'_>,
    node_count: usize,
    sources: numpy::PyReadonlyArray1<'_, u64>,
    targets: numpy::PyReadonlyArray1<'_, u64>,
    weights: numpy::PyReadonlyArray1<'_, f64>,
    method: &str,
    max_iterations: usize,
    seed: u64,
) -> pyo3::PyResult<Vec<usize>> {
    use pyo3::exceptions::PyValueError;
    let sources = sources
        .as_slice()
        .map_err(|_| PyValueError::new_err("sources must be contiguous"))?
        .to_vec();
    let targets = targets
        .as_slice()
        .map_err(|_| PyValueError::new_err("targets must be contiguous"))?
        .to_vec();
    let weights = weights
        .as_slice()
        .map_err(|_| PyValueError::new_err("weights must be contiguous"))?
        .to_vec();
    if sources.len() != targets.len() || sources.len() != weights.len() {
        return Err(PyValueError::new_err("edge arrays must have equal lengths"));
    }
    if !matches!(method, "lpa" | "louvain" | "leiden") {
        return Err(PyValueError::new_err("unknown community method"));
    }
    if max_iterations == 0 {
        return Err(PyValueError::new_err("max_iterations must be positive"));
    }
    let edges = sources
        .into_iter()
        .zip(targets)
        .zip(weights)
        .map(|((source, target), weight)| {
            let source = usize::try_from(source).map_err(|_| "source index out of range")?;
            let target = usize::try_from(target).map_err(|_| "target index out of range")?;
            Ok((source, target, weight))
        })
        .collect::<Result<Vec<_>, &str>>()
        .map_err(PyValueError::new_err)?;
    let graph = CommunityGraph::new(node_count, &edges).map_err(PyValueError::new_err)?;
    Ok(py.allow_threads(|| match method {
        "lpa" => graph.label_propagation(max_iterations),
        "leiden" => graph.leiden(seed),
        _ => graph.louvain(),
    }))
}
