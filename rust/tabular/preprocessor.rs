//! PyO3 bridge for the private, thread-safe tabular graph feature engine.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use numpy::{PyArray2, PyReadonlyArray2, ndarray::Array2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};

use super::{config::Config, features::engineered_features, state::GraphState};
use crate::graph::community::CommunityGraph;

/// Stateful native backend used by `amlgraphx.tabular.GraphFeaturePreprocessor`.
///
/// Inserts and eviction are serial and exclusively owned by this object. After
/// a `transform` batch has finished updating the graph, each row is evaluated
/// independently in a private Rayon pool against immutable state. No mutexes,
/// channels, global worker pool, or shared mutable output buffer are used.
#[pyclass(module = "amlgraphx._native._core", unsendable)]
pub(crate) struct NativeGraphFeaturePreprocessor {
    config: Config,
    state: GraphState,
    pool: ThreadPool,
}

#[pymethods]
impl NativeGraphFeaturePreprocessor {
    /// Construct a new empty preprocessor from validated Python JSON settings.
    #[new]
    fn new(config_json: &str) -> PyResult<Self> {
        let config = Config::from_json(config_json).map_err(PyValueError::new_err)?;
        let pool = build_pool(&config)?;
        Ok(Self {
            config,
            state: GraphState::default(),
            pool,
        })
    }

    /// Replace graph state with edges from `features` without generating output.
    fn fit(&mut self, features: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let rows = copy_rows(features)?;
        self.state.clear();
        self.state
            .insert_batch(rows, &self.config)
            .map_err(PyValueError::new_err)
    }

    /// Append `features` to the in-memory graph without generating output.
    fn partial_fit(&mut self, features: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let rows = copy_rows(features)?;
        self.state
            .insert_batch(rows, &self.config)
            .map_err(PyValueError::new_err)
    }

    /// Insert a batch, then append graph features to every input transaction.
    fn transform<'py>(
        &mut self,
        py: Python<'py>,
        features: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = copy_rows(features)?;
        let batch_start_sequence = self.state.next_sequence();
        self.state
            .insert_batch(rows.iter().cloned(), &self.config)
            .map_err(PyValueError::new_err)?;
        let width = rows.first().map_or(0, Vec::len);
        let output = py.allow_threads(|| self.parallel_transform(&rows, batch_start_sequence));
        let output = output.map_err(PyRuntimeError::new_err)?;
        to_numpy(py, output, width)
    }

    /// Clear state, insert `features`, and enrich the same batch.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        features: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = copy_rows(features)?;
        self.state.clear();
        let batch_start_sequence = self.state.next_sequence();
        self.state
            .insert_batch(rows.iter().cloned(), &self.config)
            .map_err(PyValueError::new_err)?;
        let width = rows.first().map_or(0, Vec::len);
        let output = py.allow_threads(|| self.parallel_transform(&rows, batch_start_sequence));
        let output = output.map_err(PyRuntimeError::new_err)?;
        to_numpy(py, output, width)
    }

    /// Return the active dynamic-graph edge count for diagnostics and tests.
    fn active_edge_count(&self) -> usize {
        self.state.edge_count()
    }

    /// Snapshot retained raw transaction rows in insertion order.
    fn active_transactions(&self) -> Vec<Vec<f64>> {
        self.state
            .active_edges()
            .into_iter()
            .map(|edge| edge.values.clone())
            .collect()
    }

    /// Detect communities on a snapshot of currently retained transactions.
    #[pyo3(signature = (method, weight_column, max_iterations, seed=42, weighting="amount"))]
    fn community_membership(
        &self,
        py: Python<'_>,
        method: &str,
        weight_column: usize,
        max_iterations: usize,
        seed: u64,
        weighting: &str,
    ) -> PyResult<Vec<(f64, usize)>> {
        if !matches!(method, "lpa" | "louvain" | "leiden") {
            return Err(PyValueError::new_err(
                "method must be lpa, louvain or leiden",
            ));
        }
        if weight_column < 4 {
            return Err(PyValueError::new_err(
                "weight_column must be an input feature column >= 4",
            ));
        }
        if max_iterations == 0 {
            return Err(PyValueError::new_err("max_iterations must be positive"));
        }
        if !matches!(weighting, "amount" | "funding") {
            return Err(PyValueError::new_err("weighting must be amount or funding"));
        }
        let mut ids = Vec::new();
        let mut index = HashMap::new();
        let mut edges = Vec::new();
        for edge in self.state.active_edges() {
            let weight = *edge.values.get(weight_column).ok_or_else(|| {
                PyValueError::new_err("weight_column is missing from a retained transaction")
            })?;
            if !weight.is_finite() || weight < 0.0 {
                return Err(PyValueError::new_err(
                    "weights must be finite and nonnegative",
                ));
            }
            let source = *index.entry(edge.source).or_insert_with(|| {
                ids.push(edge.values[1]);
                ids.len() - 1
            });
            let target = *index.entry(edge.target).or_insert_with(|| {
                ids.push(edge.values[2]);
                ids.len() - 1
            });
            edges.push((source, target, weight));
        }
        if weighting == "funding" && !edges.is_empty() {
            let mut aggregated = HashMap::<(usize, usize), f64>::new();
            for &(source, target, amount) in &edges {
                *aggregated.entry((source, target)).or_default() += amount;
            }
            let mut source_totals = vec![0.0; ids.len()];
            let mut target_totals = vec![0.0; ids.len()];
            let mut pairs: Vec<_> = aggregated.into_iter().collect();
            pairs.sort_unstable_by_key(|(pair, _)| *pair);
            for &((source, target), amount) in &pairs {
                if !amount.is_finite() || amount <= 0.0 {
                    return Err(PyValueError::new_err(
                        "aggregated amounts must be finite and positive",
                    ));
                }
                source_totals[source] += amount;
                target_totals[target] += amount;
            }
            if source_totals
                .iter()
                .chain(&target_totals)
                .any(|value| !value.is_finite())
            {
                return Err(PyValueError::new_err("aggregated amount totals overflowed"));
            }
            let mut max_ratio: f64 = 0.0;
            for &((source, target), amount) in &pairs {
                let ratio = amount / source_totals[source] + amount / target_totals[target];
                max_ratio = max_ratio.max(ratio);
            }
            edges = pairs
                .into_iter()
                .map(|((source, target), amount)| {
                    let ratio = amount / source_totals[source] + amount / target_totals[target];
                    (source, target, amount * (ratio / max_ratio))
                })
                .collect();
        }
        let graph = CommunityGraph::new(ids.len(), &edges).map_err(PyValueError::new_err)?;
        let labels = py.allow_threads(|| match method {
            "lpa" => graph.label_propagation(max_iterations),
            "leiden" => graph.leiden(seed),
            _ => graph.louvain(),
        });
        Ok(ids.into_iter().zip(labels).collect())
    }

    /// Return the newest retained event time for strict causal validation.
    fn latest_timestamp(&self) -> Option<f64> {
        self.state.latest_timestamp()
    }
}

impl NativeGraphFeaturePreprocessor {
    fn parallel_transform(
        &self,
        rows: &[Vec<f64>],
        batch_start_sequence: u64,
    ) -> Result<Vec<Vec<f64>>, String> {
        let computation = catch_unwind(AssertUnwindSafe(|| {
            let enrich = |row: &Vec<f64>| {
                let mut enriched = row.clone();
                enriched.extend(engineered_features(
                    &self.state,
                    row,
                    batch_start_sequence,
                    &self.config,
                )?);
                Ok(enriched)
            };
            if rows.len() <= 1 || self.pool.current_num_threads() == 1 {
                rows.iter().map(enrich).collect::<Result<Vec<_>, String>>()
            } else {
                self.pool.install(|| {
                    rows.par_iter()
                        .map(enrich)
                        .collect::<Result<Vec<_>, String>>()
                })
            }
        }));
        computation.map_err(|_| "native graph feature worker panicked".to_owned())?
    }
}

/// Copy a NumPy matrix before releasing the GIL for native parallel work.
fn copy_rows(features: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<Vec<f64>>> {
    let view = features.as_array();
    if view.ncols() < 4 {
        return Err(PyValueError::new_err(
            "features must have [edge_id, source, target, timestamp] columns",
        ));
    }
    Ok(view.outer_iter().map(|row| row.to_vec()).collect())
}

/// Create a contiguous two-dimensional NumPy result without shared writes.
fn to_numpy<'py>(
    py: Python<'py>,
    rows: Vec<Vec<f64>>,
    raw_width: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let row_count = rows.len();
    let width = rows.first().map_or(raw_width, Vec::len);
    let values: Vec<f64> = rows.into_iter().flatten().collect();
    let matrix = Array2::from_shape_vec((row_count, width), values)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyArray2::from_owned_array(py, matrix))
}

/// Build one bounded pool per preprocessor, avoiding Rayon global-pool contention.
fn build_pool(config: &Config) -> PyResult<ThreadPool> {
    ThreadPoolBuilder::new()
        .num_threads(config.worker_count())
        .build()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}
