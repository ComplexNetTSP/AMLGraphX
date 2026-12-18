//! Seeded communities on a retained transaction snapshot.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::community::FundingEdge;

pub(crate) const FEATURE_NAMES: &[&str] = &[
    "num_accounts",
    "num_sources",
    "num_targets",
    "num_passthrough",
    "num_source_only",
    "num_target_only",
    "num_transactions",
    "max_in_degree",
    "max_out_degree",
    "in_amount_max",
    "in_amount_mean",
    "in_amount_median",
    "in_amount_std",
    "out_amount_max",
    "out_amount_mean",
    "out_amount_median",
    "out_amount_std",
    "in_weighted_amount_max",
    "in_weighted_amount_mean",
    "in_weighted_amount_median",
    "in_weighted_amount_std",
    "out_weighted_amount_max",
    "out_weighted_amount_mean",
    "out_weighted_amount_median",
    "out_weighted_amount_std",
    "turnover",
    "time_span",
    "time_std",
    "time_weighted_mean",
    "time_weighted_median",
    "time_weighted_std",
];

struct AccountPair {
    edge: FundingEdge,
    transactions: Vec<(f64, f64)>,
}

pub(crate) struct PprGraph {
    candidates: Vec<Vec<usize>>,
    walk: Vec<Vec<(usize, f64)>>,
    outgoing: Vec<Vec<AccountPair>>,
}

impl PprGraph {
    pub(crate) fn new(
        node_count: usize,
        edges: Vec<FundingEdge>,
        transactions: impl Iterator<Item = (usize, usize, f64, f64)> + Clone,
    ) -> Result<Self, String> {
        let mut neighbors = vec![BTreeMap::<usize, (f64, f64)>::new(); node_count];
        let mut outgoing: Vec<Vec<AccountPair>> = (0..node_count).map(|_| Vec::new()).collect();
        for edge in edges {
            let (source, target) = (edge.source, edge.target);
            // Directed loops contribute twice to both undirected strengths.
            for (left, right) in [(source, target), (target, source)] {
                let (ratio, weight) = neighbors[left].entry(right).or_default();
                *ratio += edge.ratio;
                *weight += edge.weight;
            }
            outgoing[source].push(AccountPair {
                edge,
                transactions: Vec::new(),
            });
        }

        let mut candidates = Vec::with_capacity(node_count);
        let mut walk = Vec::with_capacity(node_count);
        for adjacent in neighbors {
            let mut ranked: Vec<_> = adjacent
                .iter()
                .map(|(&node, &(ratio, _))| (node, ratio))
                .collect();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            candidates.push(ranked.into_iter().take(100).map(|(node, _)| node).collect());
            let row: Vec<_> = adjacent
                .into_iter()
                .filter_map(|(node, (_, weight))| (weight > 0.0).then_some((node, weight)))
                .collect();
            if !row
                .iter()
                .map(|&(_, weight)| weight)
                .sum::<f64>()
                .is_finite()
            {
                return Err("undirected funding weights overflowed".into());
            }
            walk.push(row);
        }

        let earliest = transactions
            .clone()
            .map(|row| row.2)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0);
        for (source, target, timestamp, amount) in transactions {
            let time = timestamp - earliest;
            if !time.is_finite() {
                return Err("snapshot timestamp range overflowed".into());
            }
            let pairs = &mut outgoing[source];
            let index = pairs
                .binary_search_by_key(&target, |pair| pair.edge.target)
                .expect("funding pairs cover every retained transaction");
            pairs[index].transactions.push((time, amount));
        }
        Ok(Self {
            candidates,
            walk,
            outgoing,
        })
    }

    pub(crate) fn node_count(&self) -> usize {
        self.candidates.len()
    }

    pub(crate) fn members(&self, seed: usize) -> Result<Vec<usize>, String> {
        let mut neighborhood = BTreeSet::from([seed]);
        for &neighbor in &self.candidates[seed] {
            neighborhood.insert(neighbor);
            neighborhood.extend(self.candidates[neighbor].iter().copied());
        }
        let nodes: Vec<_> = neighborhood.into_iter().collect();
        let index: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .map(|(i, &node)| (node, i))
            .collect();
        let local_seed = index[&seed];
        let adjacency: Vec<Vec<_>> = nodes
            .iter()
            .map(|&node| {
                let mut row: Vec<_> = self.walk[node]
                    .iter()
                    .filter_map(|(target, weight)| {
                        index
                            .get(target)
                            .map(|&local_target| (local_target, *weight))
                    })
                    .collect();
                let total: f64 = row.iter().map(|&(_, weight)| weight).sum();
                for (_, weight) in &mut row {
                    *weight /= total;
                }
                row
            })
            .collect();

        let mut ranks = vec![0.0; nodes.len()];
        let mut next = ranks.clone();
        ranks[local_seed] = 1.0;
        for _ in 0..500 {
            next.fill(0.0);
            next[local_seed] = 0.05;
            for (rank, row) in ranks.iter().zip(&adjacency) {
                let mass = 0.95 * rank;
                if row.is_empty() {
                    next[local_seed] += mass;
                }
                for &(target, probability) in row {
                    next[target] += mass * probability;
                }
            }
            let difference: f64 = ranks.iter().zip(&next).map(|(a, b)| (a - b).abs()).sum();
            if difference < 1e-10 {
                let best = next
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != local_seed)
                    .map(|(_, &rank)| rank)
                    .fold(0.0, f64::max);
                return Ok(nodes
                    .into_iter()
                    .zip(next)
                    .filter_map(|(node, rank)| {
                        (node == seed || (best > 0.0 && rank >= 0.01 * best)).then_some(node)
                    })
                    .collect());
            }
            std::mem::swap(&mut ranks, &mut next);
        }
        Err(format!("PPR did not converge for account index {seed}"))
    }

    pub(crate) fn features(&self, members: &[usize]) -> Vec<Option<f64>> {
        let index: HashMap<_, _> = members
            .iter()
            .enumerate()
            .map(|(i, &node)| (node, i))
            .collect();
        let mut incoming = vec![AccountTotals::default(); members.len()];
        let mut outgoing = incoming.clone();
        let mut transactions = Vec::new();
        for (i, &source) in members.iter().enumerate() {
            for pair in &self.outgoing[source] {
                if let Some(&j) = index.get(&pair.edge.target) {
                    incoming[j].add(&pair.edge);
                    outgoing[i].add(&pair.edge);
                    transactions.extend_from_slice(&pair.transactions);
                }
            }
        }
        let sources = outgoing.iter().filter(|node| node.degree > 0).count();
        let targets = incoming.iter().filter(|node| node.degree > 0).count();
        let passthrough = incoming
            .iter()
            .zip(&outgoing)
            .filter(|(credit, debit)| credit.degree > 0 && debit.degree > 0)
            .count();
        let mut output: Vec<_> = [
            members.len(),
            sources,
            targets,
            passthrough,
            sources - passthrough,
            targets - passthrough,
            transactions.len(),
            incoming.iter().map(|node| node.degree).max().unwrap_or(0),
            outgoing.iter().map(|node| node.degree).max().unwrap_or(0),
        ]
        .into_iter()
        .map(|value| Some(value as f64))
        .collect();
        for (totals, weighted) in [
            (&incoming, false),
            (&outgoing, false),
            (&incoming, true),
            (&outgoing, true),
        ] {
            let values = totals
                .iter()
                .filter(|node| node.degree > 0)
                .map(|node| if weighted { node.weighted } else { node.amount })
                .collect();
            output.extend(amount_statistics(values));
        }
        output.push((!transactions.is_empty()).then(|| {
            incoming
                .iter()
                .zip(&outgoing)
                .map(|(credit, debit)| (credit.amount - debit.amount).max(0.0))
                .sum()
        }));
        output.extend(time_statistics(&mut transactions));
        output
    }
}

#[derive(Clone, Default)]
struct AccountTotals {
    degree: usize,
    amount: f64,
    weighted: f64,
}

impl AccountTotals {
    fn add(&mut self, edge: &FundingEdge) {
        self.degree += 1;
        self.amount += edge.amount;
        self.weighted += edge.weight;
    }
}

fn amount_statistics(mut amounts: Vec<f64>) -> [Option<f64>; 4] {
    if amounts.is_empty() {
        return [None; 4];
    }
    amounts.sort_unstable_by(f64::total_cmp);
    let n = amounts.len();
    let mean = amounts.iter().sum::<f64>() / n as f64;
    let median = amounts[(n - 1) / 2] * 0.5 + amounts[n / 2] * 0.5;
    let std = (amounts
        .iter()
        .map(|amount| (amount - mean).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    [Some(amounts[n - 1]), Some(mean), Some(median), Some(std)]
}

fn time_statistics(transactions: &mut [(f64, f64)]) -> [Option<f64>; 5] {
    if transactions.is_empty() {
        return [None; 5];
    }
    transactions.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let n = transactions.len();
    let span = transactions[n - 1].0 - transactions[0].0;
    let mean = transactions
        .iter()
        .map(|&(time, _)| time / n as f64)
        .sum::<f64>();
    let std = (n > 1).then(|| {
        (transactions
            .iter()
            .map(|&(time, _)| (time - mean).powi(2))
            .sum::<f64>()
            / (n - 1) as f64)
            .sqrt()
    });
    let total: f64 = transactions.iter().map(|&(_, amount)| amount).sum();
    if total == 0.0 {
        return [Some(span), std, None, None, None];
    }
    let weighted_mean = transactions
        .iter()
        .map(|&(time, amount)| time * (amount / total))
        .sum::<f64>();
    let weighted_std = transactions
        .iter()
        .map(|&(time, amount)| (time - weighted_mean).powi(2) * (amount / total))
        .sum::<f64>()
        .sqrt();

    // Interpolate at the midpoints of the normalized cumulative amount.
    let mut cumulative = 0.0;
    let mut previous = (0.0, 0.0);
    let mut median = transactions[n - 1].0;
    for &(time, amount) in transactions.iter().filter(|row| row.1 > 0.0) {
        let share = amount / total;
        let midpoint = cumulative + share / 2.0;
        if midpoint >= 0.5 {
            median = if cumulative == 0.0 {
                time
            } else {
                previous.1 + (time - previous.1) * ((0.5 - previous.0) / (midpoint - previous.0))
            };
            break;
        }
        previous = (midpoint, time);
        cumulative += share;
        median = time;
    }
    [
        Some(span),
        std,
        Some(weighted_mean),
        Some(median),
        Some(weighted_std),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::community::funding_edges;

    #[test]
    fn ppr_uses_two_hops_and_excludes_weak_members() {
        let edges = [(0, 1, 100.0), (1, 2, 100.0), (2, 3, 100.0), (0, 4, 0.001)];
        let transactions = edges
            .iter()
            .map(|&(source, target, amount)| (source, target, 0.0, amount));
        let graph = PprGraph::new(5, funding_edges(5, &edges).unwrap(), transactions).unwrap();
        assert_eq!(graph.members(0).unwrap(), vec![0, 1, 2]);
        assert_eq!(graph.members(3).unwrap(), vec![1, 2, 3]);
        assert_eq!(graph.features(&[0, 1, 2]).len(), FEATURE_NAMES.len());
    }

    #[test]
    fn ppr_neighbor_limit_uses_ratio_with_stable_ties() {
        let mut edges = Vec::new();
        for target in 1..=101 {
            edges.push((0, target, 10.0));
        }
        edges.push((0, 102, 20.0));
        let transactions = edges
            .iter()
            .map(|&(source, target, amount)| (source, target, 0.0, amount));
        let graph = PprGraph::new(103, funding_edges(103, &edges).unwrap(), transactions).unwrap();
        assert_eq!(graph.candidates[0].len(), 100);
        assert_eq!(graph.candidates[0][0], 102);
        assert_eq!(graph.candidates[0][99], 99);
        assert!(!graph.members(0).unwrap().contains(&100));
    }
}
