//! One module per subcommand; each exposes `run(args, &Global)`.

pub mod align;
pub mod cluster;
pub mod common;
pub mod createdb;
pub mod misc;
pub mod msa;
pub mod multimer;
pub mod pairs;
pub mod prefilter;
pub mod rerank;
pub mod search;
pub mod search_parts;
