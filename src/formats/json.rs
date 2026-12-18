//! JSON documents: `icarus align --formats json` (schema icarus-align/1) and
//! one line per pair in `--format jsonl` (schema icarus-pair/1). Both
//! serialise the `Summary`, plus the alignment rows and tracks.

use std::io::{self, Write};

use serde::Serialize;

use crate::summary::{track_char, Res, Summary};

pub const ALIGN_SCHEMA: &str = "icarus-align/1";
pub const PAIR_SCHEMA: &str = "icarus-pair/1";

/// The alignment as strings: one row per structure (columns follow the rigid
/// structure) and the body / PU tracks of the peeled residues ('.' = none).
#[derive(Debug, Serialize)]
pub struct AlnView {
    pub columns_follow: String,
    pub rows: [String; 2],
    pub body_track: String,
    pub pu_track: String,
    /// Exact mapping in command-line input order; null is a gap.
    pub columns: Vec<ColumnView>,
}

#[derive(Debug, Serialize)]
pub struct ColumnView {
    pub residue1: Option<Res>,
    pub residue2: Option<Res>,
    pub body: Option<usize>,
    pub pu: Option<usize>,
    pub distance: Option<f64>,
}

impl AlnView {
    pub fn of(s: &Summary) -> Self {
        Self {
            columns_follow: s.input(s.rigid).name.clone(),
            columns: s
                .columns
                .iter()
                .map(|c| ColumnView {
                    residue1: s.idx(c, 1).map(|i| s.input(1).res(i)),
                    residue2: s.idx(c, 2).map(|i| s.input(2).res(i)),
                    body: c.body,
                    pu: c.pu,
                    distance: c.dist,
                })
                .collect(),
            rows: [s.row(1), s.row(2)],
            body_track: s
                .columns
                .iter()
                .map(|c| c.body.map_or('.', track_char))
                .collect(),
            pu_track: s
                .columns
                .iter()
                .map(|c| c.pu.map_or('.', track_char))
                .collect(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Parameters {
    pub min_plddt: Option<f32>,
    pub mode: crate::align::Mode,
    /// Reference-pinning mode (`auto`, `1`, or `2`).
    pub reference: crate::align::Reference,
    /// Structures searched, for the E-values.
    pub db_size: u64,
}

#[derive(Debug, Serialize)]
pub struct Timing {
    pub preprocessing_ms: f64,
    pub alignment_ms: f64,
}

#[derive(Serialize)]
pub struct AlignDoc<'a> {
    pub schema: &'static str,
    pub icarus_version: &'static str,
    pub command: String,
    pub parameters: Parameters,
    #[serde(flatten)]
    pub summary: &'a Summary,
    pub alignment: AlnView,
    pub timing: Option<Timing>,
    pub files: Vec<String>,
}

impl<'a> AlignDoc<'a> {
    pub fn new(
        summary: &'a Summary,
        parameters: Parameters,
        timing: Option<Timing>,
        files: Vec<String>,
    ) -> Self {
        Self {
            schema: ALIGN_SCHEMA,
            icarus_version: env!("CARGO_PKG_VERSION"),
            command: command_line(),
            parameters,
            summary,
            alignment: AlnView::of(summary),
            timing,
            files,
        }
    }
}

pub fn write_align(doc: &AlignDoc, w: &mut dyn Write) -> io::Result<()> {
    serde_json::to_writer_pretty(&mut *w, doc)?;
    writeln!(w)
}

#[derive(Serialize)]
struct PairDoc<'a> {
    schema: &'static str,
    #[serde(flatten)]
    summary: &'a Summary,
    alignment: AlnView,
    ms: f64,
}

/// One JSON Lines record (no newline inside).
pub fn pair_line(s: &Summary, ms: f64) -> String {
    serde_json::to_string(&PairDoc {
        schema: PAIR_SCHEMA,
        summary: s,
        alignment: AlnView::of(s),
        ms,
    })
    .expect("a summary always serialises")
}

/// The command line of this process, arguments with spaces quoted.
pub fn command_line() -> String {
    std::env::args()
        .map(|a| {
            if a.is_empty() || a.contains(char::is_whitespace) {
                format!("'{a}'")
            } else {
                a
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
