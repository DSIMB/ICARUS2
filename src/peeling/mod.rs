//! Protein Peeling: hierarchical decomposition of a structure into Protein Units.
//!
//! Native Rust reimplementation and improvement of SWORD2's Protein Peeling module (see the individual files).

mod algorithm;
mod contact_matrix;
mod interval;

pub use algorithm::{build_cutting_mask, run_peeling, Iteration, PeelingConfig, SsType};
