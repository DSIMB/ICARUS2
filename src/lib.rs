//! ICARUS2: fast flexible protein structural alignment based on Protein Units.

// Numerical kernels index several parallel arrays in the same loop.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub mod align;
pub mod cli;
pub mod columns;
pub mod commands;
pub mod complexdb;
pub mod constellation;
pub mod db;
pub mod descriptors;
pub mod dp;
pub mod dssp;
pub mod evalue;
pub mod families;
#[cfg(feature = "gpu")]
pub mod gpu;
// (generated tables: left as the scripts write them)
#[rustfmt::skip]
pub mod evalue_coef;
pub mod fetch;
pub mod fold_inputs;
pub mod formats;
pub mod geom;
pub mod grid;
pub mod homology;
#[rustfmt::skip]
pub mod homology_coef;
pub mod dbcheck;
pub mod homology_seq_coef;
pub mod human;
pub mod interrupt;
pub mod made;
pub mod mc;
pub mod mc_large;
pub mod msa;
pub mod multimer;
pub mod outfiles;
pub mod output;
pub mod peeling;
pub mod prefilter;
pub mod prep;
pub mod prof;
pub mod progress;
pub mod rank;
pub mod render;
pub mod resources;
pub mod retry;
pub mod runrec;
pub mod seeds;
pub mod structure;
pub mod summary;
pub mod tasks;
pub mod tm;
pub mod tree;
pub mod upper;
pub mod verify;
