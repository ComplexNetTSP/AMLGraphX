//! Native graph-construction kernels.

pub(crate) mod community;
pub(crate) mod ppr;
mod temporal_edges;

use pyo3::prelude::*;

/// Register private graph functions with the AMLGraphX extension module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        temporal_edges::temporal_edge_indices,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(community::detect_communities, module)?)?;
    Ok(())
}
