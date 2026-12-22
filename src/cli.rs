//! Command line: argument definitions and dispatch to `commands`.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};

use crate::align::AlignParams;
use crate::columns::FormatMode;
use crate::commands;
use crate::interrupt::Interrupted;
use crate::progress::JobContext;

/// Job-wide progress, for pipelines that split one job into several runs.
#[derive(Args, Clone, Debug, Default)]
pub struct ProgressOpts {
    /// Units already done by earlier runs of the same job
    #[arg(long, hide = true, default_value_t = 0)]
    pub progress_offset: u64,
    /// Units of the whole job
    #[arg(long, hide = true)]
    pub progress_total: Option<u64>,
    /// Label of this run in progress lines, e.g. "chunk 3/10"
    #[arg(long, hide = true)]
    pub progress_label: Option<String>,
}

impl ProgressOpts {
    pub fn job(&self) -> JobContext {
        JobContext {
            offset: self.progress_offset,
            total: self.progress_total,
            label: self.progress_label.clone(),
        }
    }
}

#[derive(Parser)]
#[command(
    name = "icarus",
    version,
    about = "ICARUS2: flexible protein structure alignment, database search, multiple alignment and complex comparison based on Protein Units"
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Cmd,
    /// Print only errors (no report, progress or status lines)
    #[arg(short, long, global = true)]
    pub quiet: bool,
    /// Colours: auto (only on a terminal; NO_COLOR is honoured), always, never
    #[arg(long, global = true, value_enum, default_value_t = ColorChoice::Auto)]
    pub color: ColorChoice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorChoice {
    Auto,
    Always,
    Never,
}

/// Options shared by every command.
#[derive(Clone, Debug)]
pub struct Global {
    pub quiet: bool,
    pub color: ColorChoice,
}

impl Global {
    /// Colour the report printed on stdout.
    pub fn stdout_color(&self) -> bool {
        use std::io::IsTerminal;
        match self.color {
            ColorChoice::Always => true,
            ColorChoice::Never => false,
            ColorChoice::Auto => {
                std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal()
            }
        }
    }
}

/// Width of the terminal that stdout writes to, if any.
pub fn terminal_width() -> Option<usize> {
    use std::io::IsTerminal;
    if !std::io::stdout().is_terminal() {
        return None;
    }
    console::Term::stdout()
        .size_checked()
        .map(|(_, w)| w as usize)
}

/// Help headings of `icarus search`.
const LEVEL: &str = "Search level";
const OUTPUT: &str = "Output";
const INPUT: &str = "Query";
const SCALE: &str = "Threads and machines";
const ADVANCED: &str = "Advanced";
/// Help heading of `icarus cluster --from-scores`.
const FROM_SCORES: &str = "From pairwise scores";

/// How directed scores `(u, v)` and `(v, u)` for the same unordered pair are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SymMode {
    /// Average the two directions (default)
    Avg,
    /// Keep the higher score of the two directions
    Max,
    /// Keep the lower score of the two directions
    Min,
}

impl SymMode {
    pub fn name(self) -> &'static str {
        match self {
            SymMode::Avg => "avg",
            SymMode::Max => "max",
            SymMode::Min => "min",
        }
    }
}

/// Order of the rows of a search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SortRows {
    /// Each query's hits best first
    Best,
    /// The order the pairs are aligned in
    Database,
    /// With --pairs: the order of the list (every line, a pair listed twice aligned twice; the pairs are aligned
    /// in that order, and --parts cuts the list in that order)
    List,
}

/// Options for reading structures.
#[derive(Args, Clone, Debug, Default)]
pub struct InputOpts {
    /// Drop residues whose C-alpha B-factor (pLDDT for AlphaFold models) is
    /// below this value (use for predicted models only). `createdb` records
    /// it in the database; `search` applies that value to an AlphaFold query
    /// by default (0 keeps every residue)
    #[arg(long)]
    pub min_plddt: Option<f32>,
    /// Model number to read from multi-model PDB/mmCIF files (1-based; default: 1)
    #[arg(long, value_name = "N")]
    pub model: Option<usize>,
}

/// Options of the flexible alignment.
#[derive(Args, Clone, Debug)]
pub struct AlignOpts {
    /// Which chains are aligned end to end: global (both), local (neither:
    /// only the Protein Units that match), gloloc (structure 1 / query end to
    /// end, structure 2 / target local) or locglo (the reverse)
    #[arg(long, value_enum, default_value_t = crate::align::Mode::Global)]
    pub mode: crate::align::Mode,
    /// Shared transforms: bodies that move together within this RMS
    /// displacement (Å) form one rigid group, with one superposition and one
    /// chance score; 0 = off
    #[arg(long, hide = true, default_value_t = crate::align::SHARED_BODIES)]
    pub shared_bodies: f64,
}

impl AlignOpts {
    pub fn params(&self) -> AlignParams {
        AlignParams {
            shared_bodies: self.shared_bodies,
            mode: self.mode,
            ..AlignParams::default()
        }
    }
}

#[derive(Args, Debug)]
pub struct AlignArgs {
    /// Structure: a file (plain or .gz), a PDB id (RCSB mmCIF), a UniProt
    /// accession (latest AlphaFold DB model) or a MGnify id (ESM Atlas model,
    /// with an API key of the Atlas in BIOHUB_API_KEY)
    pub structure1: PathBuf,
    /// Structure 2, like structure 1
    pub structure2: PathBuf,
    /// Chain of structure 1 (default: first protein chain)
    #[arg(long)]
    pub chain1: Option<String>,
    /// Chain of structure 2 (default: first protein chain)
    #[arg(long)]
    pub chain2: Option<String>,
    /// Model number of structure 1 (1-based; overrides --model, default: 1)
    #[arg(long, value_name = "N")]
    pub model1: Option<usize>,
    /// Model number of structure 2 (1-based; overrides --model, default: 1)
    #[arg(long, value_name = "N")]
    pub model2: Option<usize>,
    /// Write the peeled structure, moved body by body onto the other one, to
    /// this PDB file (its residues in the order of the other structure)
    #[arg(long, value_name = "FILE")]
    pub out_pdb: Option<PathBuf>,
    /// Print a single TSV record instead of the report
    #[arg(long)]
    pub tsv: bool,
    /// Report detail: full tables/alignment, or a brief biological overview
    #[arg(long, value_enum, default_value_t = crate::render::terminal::ReportDetail::Full)]
    pub report: crate::render::terminal::ReportDetail,
    /// Write output files into this directory (created if needed)
    #[arg(short = 'o', long = "out-dir", value_name = "DIR")]
    pub out_dir: Option<PathBuf>,
    /// Files to write with -o, comma-separated: report, pdb, pml, cxc, fasta,
    /// clustal, sto, m8, pairs, tsv, json, or all [default: report,pdb,pml,fasta,json]
    #[arg(long, value_name = "LIST")]
    pub formats: Option<String>,
    /// File name prefix [default: <name1>_vs_<name2>]
    #[arg(long)]
    pub prefix: Option<String>,
    /// E-values count this many structures searched: the number of unrelated
    /// structures expected to score as high in a database of this size
    /// [default: 1]
    #[arg(long, value_name = "N")]
    pub db_size: Option<u64>,
    /// Overwrite existing output files
    #[arg(long)]
    pub force: bool,
    /// Hold this structure fixed as the reference frame (auto: try both
    /// directions and keep the higher-scoring one; 1: hold structure 1 fixed;
    /// 2: hold structure 2 fixed)
    #[arg(long, value_enum, default_value_t = crate::align::Reference::Auto)]
    pub reference: crate::align::Reference,
    #[command(flatten)]
    pub opts: AlignOpts,
    #[command(flatten)]
    pub input: InputOpts,
}

#[derive(Args, Debug)]
pub struct PairsArgs {
    /// The pairs to align: a text file, one pair a line, the ids of its two
    /// structures in the first two fields (tabs or spaces; lines starting
    /// with # are skipped); each structure is read from --dir as <id><ext>
    #[arg(value_name = "PAIRS")]
    pub pairs: Option<PathBuf>,
    /// Directory holding the structures (<id><ext>)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
    /// File name suffix appended to ids
    #[arg(long, default_value = "")]
    pub ext: String,
    /// Output TSV (default: stdout)
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Output columns, comma-separated ("help" lists them)
    /// [default: the 20 core columns, ms, evalue, bits, evalue_conn, prob]
    #[arg(long = "columns", value_name = "COLS")]
    pub format_output: Option<String>,
    /// Output format: tsv (one row a pair, with a header), jsonl (one JSON
    /// object a pair) or m8 (BLAST-tabular, one line per rigid body)
    #[arg(long = "format", value_enum, default_value_t = FormatMode::Tsv)]
    pub format_mode: FormatMode,
    /// E-values count this many structures searched: the number of unrelated
    /// structures expected to score as high in a database of this size
    /// [default: 1]
    #[arg(long, value_name = "N")]
    pub db_size: Option<u64>,
    /// Only report pairs with an E-value (the evalue column) <= E
    #[arg(long, value_name = "E")]
    pub max_evalue: Option<f64>,
    /// Overwrite existing output files
    #[arg(long)]
    pub force: bool,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
    /// Hold this structure fixed as the reference frame (auto, 1, or 2)
    #[arg(long, value_enum, default_value_t = crate::align::Reference::Auto)]
    pub reference: crate::align::Reference,
    #[command(flatten)]
    pub opts: AlignOpts,
    #[command(flatten)]
    pub input: InputOpts,
}

/// Align two complexes (`icarus multimer`).
#[derive(Args, Debug)]
pub struct MultimerArgs {
    /// Complex 1 (query): a PDB or mmCIF file (plain or .gz) with its chains;
    /// in a search, also a database of complexes, all of whose complexes are
    /// searched
    #[arg(required_unless_present = "pairs")]
    pub structure1: Option<PathBuf>,
    /// Complex 2 (target), like complex 1: the two are aligned. Or a database
    /// of complexes (.icdb, see `createdb --complexes`) or a folder of
    /// complexes, whose database is built on first use and kept in the cache
    /// ($ICARUS_CACHE, default ~/.cache/icarus) until the folder changes: a
    /// search, complex 1 is aligned with the complexes of the database most
    /// like it, one TSV row a hit, the best first (by tm1)
    #[arg(required_unless_present = "pairs")]
    pub structure2: Option<PathBuf>,
    /// Search: complexes of the database aligned with each query, those that
    /// ICARUS's prefilter finds most like it (from its 4 N structures most
    /// like each distinct chain of the query)
    #[arg(
        long,
        value_name = "N",
        default_value_t = 3000,
        help_heading = "Search"
    )]
    pub candidates: usize,
    /// Search: the candidates of a query are aligned best first, and the
    /// query ends once this many of them in a row gave no hit (see
    /// --min-tm): the complexes like the query come first, a tail of chance
    /// candidates after them. 0: every candidate is aligned
    #[arg(long, value_name = "N", default_value_t = 150, help_heading = "Search")]
    pub end_after: usize,
    /// Search: align every complex of the database instead (no prefilter, no
    /// end of a query: --end-after does not apply). Nothing is missed; the
    /// time grows with the database
    #[arg(long, help_heading = "Search")]
    pub exhaustive: bool,
    /// Search: also find the rigid groups of every hit (slower: the chains
    /// are aligned in full). Without it a search gives the alignment of each
    /// hit as one rigid body, and the columns of the groups repeat it
    #[arg(long, help_heading = "Search")]
    pub groups: bool,
    /// Search: only report the hits whose TM-score by the smaller of the two
    /// complexes (the larger of tm1 and tm2) is at least this. A candidate
    /// whose chains, each superposed on its partner alone (tm_chains), stay
    /// under 0.7 of it is not superposed as a complex. 0: every candidate is
    /// aligned, and reported when it pairs as many chains as --min-chains asks
    #[arg(
        long,
        value_name = "TM",
        default_value_t = 0.5,
        help_heading = "Search"
    )]
    pub min_tm: f64,
    /// Search: a hit pairs at least this many chains of the query with chains
    /// of the hit (a query with fewer chains: all of them), and the complexes
    /// of the database with fewer chains are not candidates. The default, 2:
    /// a query of several chains finds assemblies, not every single chain
    /// like one of its own. 1: also the complexes that share one chain with
    /// the query
    #[arg(long, value_name = "N", default_value_t = 2, help_heading = "Search")]
    pub min_chains: usize,
    /// Align the pairs of complexes listed in this file instead (id1 id2 per
    /// line): one TSV row a pair
    #[arg(long, value_name = "FILE", conflicts_with_all = ["structure1", "structure2", "json"])]
    pub pairs: Option<PathBuf>,
    /// With --pairs: directory holding the complexes (<id><ext>)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
    /// With --pairs: file name suffix appended to ids
    #[arg(long, default_value = "")]
    pub ext: String,
    /// With --pairs, and in a search: output TSV (default: stdout)
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// With --pairs: write the alignment of every pair to this file, one JSON
    /// object a line (as --json writes for one pair)
    #[arg(long, value_name = "FILE", requires = "pairs")]
    pub alignments: Option<PathBuf>,
    /// The chains of every model are chains of the complex (PDB files of
    /// biological units, .pdb1, hold one copy of the asymmetric unit a
    /// model); without it only the first model is read
    #[arg(long)]
    pub all_models: bool,
    /// Print a single TSV record instead of the report
    #[arg(long)]
    pub tsv: bool,
    /// Write the alignment (chains paired, superpositions, residue pairs) to
    /// this JSON file
    #[arg(long, value_name = "FILE")]
    pub json: Option<PathBuf>,
    /// Write complex 1 moved onto complex 2 to this PDB file: every residue
    /// by the superposition of its rigid group (with --rigid: by the one
    /// superposition of the complex); segment ids G1, G2, … name the groups
    #[arg(long, value_name = "FILE", conflicts_with = "pairs")]
    pub out_pdb: Option<PathBuf>,
    /// Write complex 1 moved onto complex 2 by the single whole-complex rigid
    /// superposition to this PDB file (even when flexible rigid groups are found)
    #[arg(long, value_name = "FILE", conflicts_with = "pairs")]
    pub out_rigid_pdb: Option<PathBuf>,
    /// Rigid solution only: one superposition for the whole complex
    #[arg(long)]
    pub rigid: bool,
    /// Overwrite existing output files
    #[arg(long)]
    pub force: bool,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
}

#[derive(Args, Debug)]
pub struct ScoreArgs {
    /// Structure: a file (plain or .gz), a UniProt accession, a MGnify id or a
    /// PDB id
    #[arg(value_name = "STRUCTURE1")]
    pub structure1: Option<PathBuf>,
    /// Structure 2, like structure 1
    #[arg(value_name = "STRUCTURE2")]
    pub structure2: Option<PathBuf>,
    /// Chain of structure 1 (default: first protein chain)
    #[arg(long)]
    pub chain1: Option<String>,
    /// Chain of structure 2 (default: first protein chain)
    #[arg(long)]
    pub chain2: Option<String>,
    /// Model number to read from multi-model PDB/mmCIF files (1-based; default: 1)
    #[arg(long, value_name = "N")]
    pub model: Option<usize>,
    /// Model number of structure 1 (overrides --model)
    #[arg(long, value_name = "N")]
    pub model1: Option<usize>,
    /// Model number of structure 2 (overrides --model)
    #[arg(long, value_name = "N")]
    pub model2: Option<usize>,
    /// Normalisation length (default: shortest chain), at least 1
    #[arg(long, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub len: Option<usize>,
    /// Output columns, comma-separated, or all ("help" lists them); only the
    /// measures of the columns asked for are computed
    #[arg(long, value_name = "COLS", default_value = "tm,tm_search,aligned")]
    pub columns: String,
    /// Print aligned residue pairs
    #[arg(long)]
    pub pairs: bool,
}

#[derive(Args, Debug)]
pub struct CreatedbArgs {
    /// Directory (searched recursively), text file listing structure paths,
    /// one structure (file, UniProt accession, MGnify id or PDB id), or a tar
    /// archive read without unpacking it (X.tar, X.tar.gz, X.tgz; `-` reads a
    /// tar stream on the standard input, e.g. `zstd -dc X.tar.zst | icarus
    /// createdb - X.icdb`; several archives one after the other are read as
    /// one). Its members may be gzipped. The database is the one a folder of
    /// the same files gives: structures in the order of their paths, one file
    /// a structure name (the first path). An archive's structures go through
    /// a temporary file next to the output (X.icdb.spill…) to be put in order
    pub input: PathBuf,
    /// Output database (.icdb)
    #[arg(required_unless_present = "verify")]
    pub output: Option<PathBuf>,
    /// Only verify the database given as input: the hash of its records, recomputed from them (one reading of the
    /// file), against the one its header holds; exit 0 when they agree, 1 otherwise (a database edited in place by
    /// another tool). A search trusts the header; `icarus cluster` and `icarus index` verify it once at their start
    #[arg(long, conflicts_with_all = ["output", "names", "complexes", "all_models", "force"])]
    pub verify: bool,
    /// Keep only the structures named in this file (one name a line, with or
    /// without the file's extensions); the others are not read
    #[arg(long, value_name = "FILE")]
    pub names: Option<PathBuf>,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
    /// Overwrite an existing database
    #[arg(long)]
    pub force: bool,
    /// A database of complexes, for `icarus multimer QUERY DATABASE`: every
    /// file is a complex, each of its chains a structure of the database
    /// (named <file>:<chain>), and the complexes are listed next to the
    /// database (X.icdb -> X.icm)
    #[arg(long, conflicts_with = "min_plddt")]
    pub complexes: bool,
    /// With --complexes: the chains of every model are chains of the complex
    /// (PDB files of biological units, .pdb1, hold one copy of the asymmetric
    /// unit a model); without it only the first model is read
    #[arg(long, requires = "complexes")]
    pub all_models: bool,
    #[command(flatten)]
    pub opts: InputOpts,
}

#[derive(Args, Debug)]
pub struct IndexArgs {
    /// Database (.icdb) to index for `icarus search` (the levels --fast and
    /// default) and `icarus prefilter`; the index is written next to it
    /// (X.icdb -> X.icx)
    pub db: PathBuf,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
    /// Rebuild an existing index
    #[arg(long)]
    pub force: bool,
    /// Write the index in shards of this many structures: a head X.icx
    /// (the keys of the whole database and their counts) and the shards
    /// X.icx.0001, X.icx.0002, ... (each the postings and arrays of its
    /// structures), so that `icarus prefilter` and `icarus search` read one
    /// shard at a time (complex searches with `icarus multimer` use a
    /// single-file index). Its candidates are those of the index in one piece.
    /// Run again, the command builds the shards still missing. Default: one piece
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub shard_size: Option<u64>,
    /// Cap posting lists of common keys (between N and the 2.5% drop limit) by
    /// deterministic SplitMix64 hub subsampling: keys with df <= N keep all
    /// postings, and keys with N < df <= 2.5% keep postings only for models in
    /// the top N / df deterministic hash rank, preserving exact global IDF and
    /// one-piece/sharded parity. Default: no hub cap (exact 2.5%)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub hub_cap: Option<u64>,
}

#[derive(Args, Debug)]
pub struct PrefilterArgs {
    /// Query: one structure (file, plain or .gz), a UniProt accession, a
    /// MGnify id or a PDB id; or a query database (.icdb)
    pub query: String,
    /// Target database (.icdb); its index (X.icx) is built first if missing
    pub target_db: PathBuf,
    /// Chain of a single query (default: first protein chain)
    #[arg(long)]
    pub chain: Option<String>,
    /// Candidates kept for each query (best first)
    #[arg(short = 'n', long, default_value_t = 1000, value_name = "N")]
    pub hits: usize,
    /// Output file (query, target, score, rank) [default: stdout]
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Queries of a query database held in memory at once (read, searched
    /// and written in turn); the candidates do not depend on it
    #[arg(long, default_value_t = 100_000, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub queries_at_once: u64,
    /// Share the queries of a query database between processes (on this
    /// machine or others that see -o's folder): N parts of consecutive
    /// queries in OUT.parts/, each taken by one process, resumable part by
    /// part; the process that sees every part done writes OUT, the file one
    /// process writes. Needs -o OUT
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub parts: Option<u64>,
    /// With --parts: only part K (1 to N), e.g. one task of a job array
    #[arg(long, value_name = "K", requires = "parts")]
    pub part: Option<u64>,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
    #[command(flatten)]
    pub input: InputOpts,
}

#[derive(Args, Debug)]
pub struct SearchArgs {
    /// Query: one structure (file, plain or .gz), a PDB id (RCSB mmCIF), a
    /// UniProt accession (latest AlphaFold DB model) or a MGnify id (ESM Atlas
    /// model, with an API key of the Atlas in BIOHUB_API_KEY); or a query
    /// database (.icdb), all of whose structures are searched
    #[arg(value_name = "QUERY")]
    pub query: Option<String>,
    /// Target: a database (.icdb, see createdb), or a folder of structures,
    /// whose database is built on first use and kept in the cache
    /// ($ICARUS_CACHE, default ~/.cache/icarus) until the folder changes
    #[arg(value_name = "TARGET")]
    pub target_db: Option<PathBuf>,
    /// Search level, fastest: align only each query's best prefilter
    /// candidates (550..1,100 guaranteed, plus Stage-2 hits >= 0.62 up to
    /// 1,800; --rounds 0). Seconds on a large database; misses the relatives
    /// the prefilter ranks low
    #[arg(long, help_heading = LEVEL, conflicts_with_all = ["exhaustive", "pairs"])]
    pub fast: bool,
    /// Search level, slowest: align every structure of the database. Nothing
    /// is missed; the time grows with the database (the level of the
    /// benchmarks). Without --fast, --exhaustive or --pairs, the
    /// default level aligns
    /// each query's best prefilter candidates (--candidates), then --rounds
    /// rounds of the candidates of the relatives found: slower than --fast
    /// and finds more, faster than --exhaustive and finds a little less
    #[arg(long, help_heading = LEVEL, conflicts_with = "pairs")]
    pub exhaustive: bool,
    /// Align the pairs of this list instead of searching (first two columns:
    /// query and target names; the query must be a database)
    #[arg(long, help_heading = LEVEL)]
    pub pairs: Option<PathBuf>,
    /// With --pairs: the list gives the structures by their numbers in their
    /// databases (0, 1, ...; the order of `createdb`) instead of their names;
    /// where a database has a prefilter index, its records are found there
    /// (the database is not read through). With --sort list and --parts,
    /// each part reads its own lines of the list (parts of about equal size
    /// in bytes), never the whole list
    #[arg(long, requires = "pairs", help_heading = LEVEL)]
    pub pairs_by_number: bool,
    /// Prefilter candidates aligned for each query, best first [default:
    /// score-adaptive 550..1,800 with --fast; score-adaptive
    /// 260..360 (growing with the database to 800..1,500 at 100,000 and sqrt
    /// above) in the default search in rounds; with --rounds 0 and no --fast,
    /// 350 (growing to 1,000 at 100,000 and sqrt above)]
    #[arg(long, value_name = "N", help_heading = LEVEL, conflicts_with_all = ["exhaustive", "pairs"])]
    pub candidates: Option<usize>,
    /// Rounds that add, for each query, the candidates of the relatives the
    /// round before found: up to --lenders structures aligned with
    /// tm_rigid_max above --lender-tm, chosen for their diversity (a lender
    /// whose sequence nearly repeats another's counts less), lend their own
    /// best prefilter candidates (--lender-candidates), ranked by the votes of
    /// the lenders. With
    /// --lenders and --lender-candidates left at their defaults, a round adds
    /// a capped number of candidates to a query (300, growing with the
    /// database); giving either option lifts the cap: more time, and more
    /// rows for the column tree to rank. More rounds: more time,
    /// more remote relatives [default: 2; 0 with --fast]
    #[arg(long, value_name = "N", help_heading = LEVEL, conflicts_with_all = ["exhaustive", "pairs"])]
    pub rounds: Option<usize>,
    /// With rounds: lenders a round for each query, at most [default: 40 up
    /// to 47,000 structures, 85 x (structures / 100,000) up to 100,000, and
    /// 85 x sqrt(structures / 100,000) above]
    #[arg(long, value_name = "N", help_heading = LEVEL, conflicts_with_all = ["exhaustive", "pairs"])]
    pub lenders: Option<usize>,
    /// With rounds: tm_rigid_max an alignment must exceed for its structure
    /// to lend its candidates
    /// [default: 0.4]
    #[arg(long, value_name = "TM", help_heading = LEVEL, conflicts_with_all = ["exhaustive", "pairs"])]
    pub lender_tm: Option<f64>,
    /// With rounds: candidates each lender adds (its best by the prefilter)
    /// [default: 100]
    #[arg(long, value_name = "N", help_heading = LEVEL, conflicts_with_all = ["exhaustive", "pairs"])]
    pub lender_candidates: Option<usize>,
    /// Output file; a run writing to a file can be resumed [default:
    /// <query>_vs_<database>.tsv (.jsonl, .m8) when stdout is a terminal, else stdout;
    /// "-o -" writes to stdout]
    #[arg(short, long, help_heading = OUTPUT)]
    pub output: Option<PathBuf>,
    /// Chain of a single query (default: first protein chain)
    #[arg(long, help_heading = INPUT)]
    pub chain: Option<String>,
    /// Order of the rows: best (each query's hits best first: on the first
    /// of the columns tree, prob_logodds, prob, evalue, bits, tm_flex,
    /// tm_rigid_max, tm_rigid, seq_id and rmsd_core the output has, ties on
    /// the next ones, then exact self-hit, then on the target's name; tree is
    /// there when the database has a tree (tsv only); m8: by the E-value,
    /// then the bit score) or database (each query's rows together, in the
    /// order its pairs are aligned in) or list (with --pairs: the order of
    /// the pair list).
    /// Rows for stdout are kept in $TMPDIR until the search ends, except with
    /// --sort database at --fast, --exhaustive and --pairs without a tree
    #[arg(long, value_enum, default_value_t = SortRows::Best, value_name = "ORDER", help_heading = OUTPUT)]
    pub sort: SortRows,
    /// Hits of each query shown on the terminal at the end, best first (0:
    /// none; at most 20 queries are shown)
    #[arg(long, value_name = "N", default_value_t = 10, help_heading = OUTPUT)]
    pub top: usize,
    /// Run even if the memory or disk space available looks insufficient
    #[arg(long, help_heading = ADVANCED)]
    pub no_resource_check: bool,
    /// Do not add the column tree, even when the database has a tree (X.ict,
    /// `icarus cluster`)
    #[arg(long, help_heading = OUTPUT)]
    pub no_tree: bool,
    /// Only report pairs with a rigid TM-score normalised by the longer
    /// chain (tm_rigid_max) >= this value
    #[arg(long, default_value_t = 0.0, help_heading = OUTPUT)]
    pub min_rigid: f64,
    /// E-values count this many structures searched: the number of unrelated
    /// structures expected to score as high in a database of this size
    /// [default: the target database's size, at every search level]
    #[arg(long, value_name = "N", help_heading = ADVANCED)]
    pub db_size: Option<u64>,
    /// Only report pairs with an E-value (the evalue column) <= E
    #[arg(long, value_name = "E", help_heading = OUTPUT)]
    pub max_evalue: Option<f64>,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0, help_heading = SCALE)]
    pub threads: usize,
    /// Output columns, comma-separated ("help" lists them)
    /// [default: the 20 core columns, ms, evalue, bits, evalue_conn, prob,
    /// prob_logodds]. The column tree is not asked for here: it is added by
    /// itself, with the columns it reads, when the database has its tree
    /// (X.ict) (--no-tree leaves it out)
    #[arg(long = "columns", value_name = "COLS", help_heading = OUTPUT)]
    pub format_output: Option<String>,
    /// Output format: tsv (one row a pair, with a header), jsonl (one JSON
    /// object a pair) or m8 (BLAST-tabular, one line per rigid body)
    #[arg(long = "format", value_enum, default_value_t = FormatMode::Tsv, value_name = "FORMAT", help_heading = OUTPUT)]
    pub format_mode: FormatMode,
    /// Start over even if the output exists or belongs to an interrupted run
    #[arg(long, help_heading = OUTPUT)]
    pub force: bool,
    /// Align every pair once, as `icarus align` does. Without it,
    /// --exhaustive aligns every pair first with lighter settings, and the
    /// default level does so for the uncertain candidates (low prefilter
    /// score, or borrowed by few lenders); both align a second time, as
    /// `icarus align` does, only the pairs that may be homologous
    /// (--realign-logodds). The others keep the lighter alignment's values
    /// in every column. --fast and --pairs always align once
    #[arg(long, help_heading = ADVANCED)]
    pub single_pass: bool,
    /// With --exhaustive and at the default level: after the quick first
    /// pass, pairs whose log-odds of homology reach this value are aligned
    /// again as `icarus align` does, and reported from that alignment
    /// [default: -5, a probability of 0.7 %]
    #[arg(long, value_name = "LOGODDS", allow_hyphen_values = true, help_heading = ADVANCED)]
    pub realign_logodds: Option<f64>,
    /// Share the search between processes, on this machine or others (e.g.
    /// one per GPU of every node of a cluster job): the pairs are cut into N
    /// parts of about equal work, kept in OUT.parts/; every process started
    /// with the same command takes parts that no other is aligning, and the
    /// one that completes the last part writes OUT, the same file one process
    /// writes. A part whose process died is taken over after 10 minutes (at
    /// once by a process on the same machine). The same command resumes.
    /// A few times more parts than processes balance their work best. For
    /// --exhaustive, --fast (with --rounds 0) and --pairs; a search in
    /// rounds cannot be shared yet
    #[arg(long, value_name = "N", conflicts_with = "force", help_heading = SCALE)]
    pub parts: Option<usize>,
    /// With --parts: align only part K (1 to N), e.g. one task of a job array
    #[arg(long, value_name = "K", requires = "parts", help_heading = SCALE)]
    pub part: Option<usize>,
    /// With --parts: remove the parts aligned so far (OUT.parts) and start
    /// this split search again (e.g. after its pair list was changed; run it
    /// in one process, before the others). Refused while other processes
    /// hold parts. The process then runs the search, as without the option:
    /// every part it can take (with --part K: part K)
    #[arg(long, requires = "parts", help_heading = SCALE)]
    pub discard_parts: bool,
    /// Pairs aligned between two checkpoints
    #[arg(long, hide = true, default_value_t = 20_000)]
    pub block_size: usize,
    /// Stop after this many blocks as if interrupted (tests)
    #[arg(long, hide = true)]
    pub stop_after_blocks: Option<usize>,
    /// Before the post step (column tree, ranking), create FILE and wait
    /// until it is removed (tests)
    #[arg(long, hide = true, value_name = "FILE")]
    pub wait_before_post: Option<PathBuf>,
    #[command(flatten)]
    pub progress: ProgressOpts,
    /// Hold this structure fixed as the reference frame (auto, 1 = query, 2 = target)
    #[arg(long, value_enum, default_value_t = crate::align::Reference::Auto, help_heading = "Alignment")]
    pub reference: crate::align::Reference,
    #[command(flatten, next_help_heading = "Alignment")]
    pub opts: AlignOpts,
    #[command(flatten, next_help_heading = INPUT)]
    pub input: InputOpts,
}

#[derive(Args, Debug)]
pub struct MsaArgs {
    /// Structures: files (plain or .gz), UniProt accessions, MGnify ids, PDB
    /// ids, directories (searched recursively), text files listing structure
    /// paths, or databases (.icdb; C-alpha only)
    #[arg(required_unless_present_any = ["part", "join"])]
    pub inputs: Vec<PathBuf>,
    /// Output directory (created if needed)
    #[arg(short = 'o', long = "out-dir", value_name = "DIR")]
    pub out_dir: PathBuf,
    /// Method: consensus (a consensus model of seed structures, consistency votes,
    /// re-alignment with a sequence term) or star (every structure aligned
    /// to one center) [default: consensus; star when --center is given or --mode
    /// is not global]
    #[arg(long, value_enum)]
    pub method: Option<crate::mc::Method>,
    /// Center of the alignment (a structure name; chooses --method star)
    /// [default: the medoid, the structure whose alignments cover the others
    /// best]
    #[arg(long, value_name = "NAME")]
    pub center: Option<String>,
    /// With a database input: only the structures named in this file
    #[arg(long, value_name = "FILE")]
    pub names: Option<PathBuf>,
    /// Files to write, comma-separated: report, fasta, core-fasta, a3m,
    /// clustal, sto, pdb, pml, cxc, json, members, or all
    /// [default: report,fasta,a3m,pdb,pml,json;
    /// above 10,000 structures: report,a3m,members, and of the others only
    /// fasta can be asked for]
    #[arg(long, value_name = "LIST")]
    pub formats: Option<String>,
    /// File name prefix
    #[arg(long, default_value = "msa")]
    pub prefix: String,
    /// Rows up to which the alignment is held whole in memory, its insertions
    /// are aligned to each other and every format can be written; above, the
    /// consensus method reads the structures as it aligns them (a test hook:
    /// the large path on a few structures)
    #[arg(long, hide = true, default_value_t = crate::msa::FULL_ROWS)]
    pub full_rows: usize,
    /// Overwrite existing output files
    #[arg(long)]
    pub force: bool,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
    /// Split the alignment in N parts that can run on other machines: build
    /// the consensus model here and save it with the plan of the parts in
    /// DIR/PREFIX.parts; then run every part (--part) and join them (--join).
    /// The files are those of a set above 10,000 structures (report, a3m,
    /// members; fasta on request), the same as one machine writes for that
    /// set
    #[arg(long, value_name = "N", conflicts_with_all = ["part", "join"])]
    pub split: Option<usize>,
    /// Align part K (1 to N) of a split alignment (--split) in DIR, on any
    /// machine that reaches DIR and the structures
    #[arg(long, value_name = "K", conflicts_with_all = ["join", "inputs"])]
    pub part: Option<usize>,
    /// Join the parts of a split alignment in DIR and write the alignment
    #[arg(long, conflicts_with = "inputs")]
    pub join: bool,
    #[command(flatten)]
    pub opts: AlignOpts,
    #[command(flatten)]
    pub input: InputOpts,
}

#[derive(Args, Debug)]
pub struct PeelArgs {
    /// Structure: a file (plain or .gz), a UniProt accession, a MGnify id or a
    /// PDB id
    pub structure: PathBuf,
    /// Chain to read (default: first protein chain)
    #[arg(long)]
    pub chain: Option<String>,
    /// Model number to read from multi-model PDB/mmCIF files (1-based; default: 1)
    #[arg(long, value_name = "N")]
    pub model: Option<usize>,
}

/// Organise a database into a tree of families (`icarus cluster`).
#[derive(Args, Debug)]
pub struct ClusterArgs {
    /// Database (.icdb); its tree is written next to it (X.icdb -> X.ict) and
    /// its families as a table (X.clusters.tsv: representative, member).
    /// Omitted when building from external pairwise scores (--from-scores)
    #[arg(
        required_unless_present = "from_scores",
        conflicts_with = "from_scores"
    )]
    pub db: Option<PathBuf>,
    /// Share the build's searches between processes, on this machine or
    /// others (`icarus search --parts`): every process runs the same command;
    /// one leads (the pair lists, the families, the tree), the others align
    /// parts and wait for it in between (and take its place if it dies);
    /// build the prefilter index first (`icarus index`)
    #[arg(long, value_name = "N", conflicts_with_all = ["force", "from_scores"])]
    pub parts: Option<usize>,
    /// With --parts: this process takes parts of the shared steps only and
    /// never leads (for a node that cannot hold the leader's memory); at
    /// least one process of the build must be able to lead
    #[arg(long, requires = "parts", conflicts_with = "from_scores")]
    pub parts_only: bool,
    /// Threads (0 = all cores)
    #[arg(short, long, default_value_t = 0)]
    pub threads: usize,
    /// Replace an existing tree (and start its searches over)
    #[arg(long)]
    pub force: bool,
    /// Keep the build's searches and lists (X.ict.*)
    #[arg(long, hide = true, conflicts_with = "from_scores")]
    pub keep_files: bool,
    /// Remove the files a finished build kept next to its tree (X.ict.*:
    /// candidates, lists, rows, the representatives' database; a build
    /// with --parts keeps them all), then stop; the tree and the families
    /// stay. Run it once, in one process, after every process of a build
    /// split with --parts has ended (hence not with --parts: a process of a
    /// split build may still be reading those files)
    #[arg(long, conflicts_with_all = ["force", "parts", "from_scores"])]
    pub remove_build_files: bool,
    /// Build a tool-agnostic tree (.ict) directly from a tab-separated file
    /// of pairwise similarity scores (plain or .gz) produced by any aligner
    /// (Foldseek, LoL-align, DALI, TM-align, KPAX, ICARUS2, ...)
    #[arg(long, value_name = "FILE", help_heading = FROM_SCORES)]
    pub from_scores: Option<PathBuf>,
    /// With --from-scores: output tree file (.ict) [default: <FILE>.ict]
    #[arg(short, long, value_name = "FILE", requires = "from_scores", help_heading = FROM_SCORES)]
    pub output: Option<PathBuf>,
    /// With --from-scores: also write family representatives as a TSV table
    /// (representative, member)
    #[arg(long, value_name = "FILE", requires = "from_scores", help_heading = FROM_SCORES)]
    pub clusters: Option<PathBuf>,
    /// With --from-scores: restrict the tree to the structures named in this
    /// file (one name per line, preserving their order)
    #[arg(long, value_name = "FILE", requires = "from_scores", help_heading = FROM_SCORES)]
    pub names: Option<PathBuf>,
    /// With --from-scores: query column name or 0-based index
    /// [default: "query" if present in header, else 0]
    #[arg(long, value_name = "COL", requires = "from_scores", help_heading = FROM_SCORES)]
    pub query_col: Option<String>,
    /// With --from-scores: target column name or 0-based index
    /// [default: "target" if present in header, else 1]
    #[arg(long, value_name = "COL", requires = "from_scores", help_heading = FROM_SCORES)]
    pub target_col: Option<String>,
    /// With --from-scores: similarity score column name or 0-based index
    /// (higher = more similar) [default: "score" or "prob_logodds" if present
    /// in header, else 2]
    #[arg(long, value_name = "COL", requires = "from_scores", help_heading = FROM_SCORES)]
    pub score_col: Option<String>,
    /// With --from-scores: input file has no header row (columns are 0-based
    /// indices)
    #[arg(long, requires = "from_scores", help_heading = FROM_SCORES)]
    pub no_header: bool,
    /// With --from-scores: enable 2-stage clustering by merging families down
    /// to this mean score before upper-tree average linkage (omitted: 1-stage
    /// UPGMA)
    #[arg(long, value_name = "SCORE", allow_hyphen_values = true, requires = "from_scores", help_heading = FROM_SCORES)]
    pub fam_thresh: Option<f64>,
    /// With --fam-thresh: coverage/described column name or 0-based index
    /// (or two comma-separated columns, taking their minimum, e.g.
    /// qtmscore,ttmscore)
    #[arg(long, value_name = "COL", requires = "fam_thresh", help_heading = FROM_SCORES)]
    pub cov_col: Option<String>,
    /// With --fam-thresh and --cov-col: minimum coverage required to join a
    /// family [default: 0.5]
    #[arg(long, value_name = "VAL", allow_hyphen_values = true, requires = "fam_thresh", help_heading = FROM_SCORES)]
    pub cov_min: Option<f64>,
    /// With --from-scores: background floor for unmeasured pairs [default:
    /// median of 3,000 deterministic random pairs]
    #[arg(long, value_name = "SCORE", allow_hyphen_values = true, requires = "from_scores", help_heading = FROM_SCORES)]
    pub floor: Option<f64>,
    /// With --from-scores: keep at most the top N symmetrized neighbours per
    /// structure (0: keep all pairs) [default: 200]
    #[arg(long, value_name = "N", requires = "from_scores", help_heading = FROM_SCORES)]
    pub top_k: Option<usize>,
    /// With --from-scores: how directed scores (u,v) and (v,u) are combined:
    /// avg, max or min [default: avg]
    #[arg(
        long,
        value_enum,
        value_name = "MODE",
        num_args = 0..=1,
        default_missing_value = "avg",
        requires = "from_scores",
        help_heading = FROM_SCORES
    )]
    pub sym: Option<SymMode>,
}

/// Rerank pairwise search hits with a precomputed family tree (`icarus rerank`).
#[derive(Args, Debug)]
pub struct RerankArgs {
    /// Pairwise search hits (TSV, plain or .gz; `-` reads from stdin)
    pub hits: PathBuf,
    /// Precomputed family tree (.ict, built by `icarus cluster DB.icdb` or
    /// `icarus cluster --from-scores`)
    pub tree: PathBuf,
    /// Output TSV [default: stdout; "-o -" writes to stdout]
    #[arg(short, long, value_name = "FILE")]
    pub output: Option<PathBuf>,
    /// Query column name or 0-based index
    /// [default: "query" if present in header, else 0]
    #[arg(long, value_name = "COL")]
    pub query_col: Option<String>,
    /// Target column name or 0-based index
    /// [default: "target" if present in header, else 1]
    #[arg(long, value_name = "COL")]
    pub target_col: Option<String>,
    /// Similarity score column name or 0-based index (higher = more similar)
    /// [default: "score" or "prob_logodds" if present in header, else 2]
    #[arg(long, value_name = "COL")]
    pub score_col: Option<String>,
    /// Input hits file has no header row (columns are 0-based indices)
    #[arg(long)]
    pub no_header: bool,
    /// Queries already belong to the tree: use exact in-tree merge height
    /// (`Tree::joined`) instead of external placement (`Tree::place`);
    /// queries absent from the tree fall back to external placement
    #[arg(long)]
    pub in_tree: bool,
    /// Append the `tree` score column without re-sorting each query's hits
    #[arg(long)]
    pub no_sort: bool,
    /// Overwrite an existing output file
    #[arg(long)]
    pub force: bool,
}

#[derive(Subcommand)]
pub enum Cmd {
    /// Align two structures and print a report
    Align(AlignArgs),
    /// Search a database (or a folder of structures) with one structure or a
    /// query database: each query's hits, best first, with scores, E-values
    /// and a homology score. Three levels: --fast, the default, --exhaustive
    Search(SearchArgs),
    /// Multiple flexible alignment: a consensus model of the structures,
    /// every structure aligned to it (--method star: every structure aligned
    /// to one center structure)
    Msa(MsaArgs),
    /// Make a database (.icdb) of structures for `search` (parse, DSSP,
    /// Protein Peeling), once
    Createdb(CreatedbArgs),
    /// Align a list of pairs of structure files (TSV: id1 id2 per line);
    /// structures are read and preprocessed once, pairs are aligned in parallel
    Pairs(PairsArgs),
    /// Align two complexes (several chains each): which chain goes with
    /// which, one superposition for the whole complex (its TM-score), and the
    /// rigid groups of chains that moved against each other
    Multimer(MultimerArgs),
    /// Step of `search`, on its own: build the prefilter index of a database
    /// (X.icdb -> X.icx); `search` builds it on first use
    Index(IndexArgs),
    /// Step of `search`, on its own: the database structures most like each
    /// query, found through the prefilter index: a list of candidate pairs
    /// (`search --pairs` aligns it)
    Prefilter(PrefilterArgs),
    /// Tool: print the Protein Unit hierarchy of a structure
    Peel(PeelArgs),
    /// Tool: score two structures as they are (no superposition): residues
    /// paired by the ICARUS dynamic programme (in sequence order, no gap
    /// cost), then the TM-score; on request (--columns) the TM-score by each
    /// chain, GDT_TS, GDT_HA, and the RMSD and identity of the pairs within
    /// 5 A. All are measured on the superposition as given: the TM-score program
    /// and LGA search the best superposition, so their values can be higher
    Score(ScoreArgs),
    /// Organise a database into a tree of families (X.icdb -> X.ict, and its
    /// families in X.clusters.tsv), built once from about 100 alignments a
    /// structure — or build a tool-agnostic tree directly from any aligner's
    /// pairwise score TSV (--from-scores); `search` and `rerank` then rank
    /// hits with their branch (the column tree)
    Cluster(ClusterArgs),
    /// Rerank a query-vs-target hit TSV from any structural aligner using a
    /// precomputed family tree (.ict): appends the column `tree` and sorts
    /// each query's hits descending by `tree` score
    Rerank(RerankArgs),
}

/// Parse the command line, run the command, map errors to exit codes.
pub fn run() -> ExitCode {
    let cli = Cli::parse();
    let g = Global {
        quiet: cli.quiet,
        color: cli.color,
    };
    crate::prof::start();
    let res = run_command(cli.cmd, &g);
    // (its claims, if it made any, free at once for the others)
    crate::commands::search_parts::end_of_process(res.is_ok());
    crate::prof::report();
    let quiet = g.quiet;
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.is::<Interrupted>() => {
            if !quiet {
                eprintln!("{e}");
                crate::human::log_line(&e.to_string());
            }
            ExitCode::from(130)
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            crate::human::log_line(&format!("error: {e:#}"));
            ExitCode::FAILURE
        }
    }
}

/// Exit with a standard clap usage error (exit code 2) when required positional
/// arguments are omitted for a subcommand that allows `--columns help` without them.
pub fn missing_required(subcmd: &str, missing: &[&str]) -> ! {
    let mut cmd = Cli::command();
    let sub = cmd
        .find_subcommand_mut(subcmd)
        .expect("subcommand exists in Cli");
    let list = missing
        .iter()
        .map(|s| format!("  {s}"))
        .collect::<Vec<_>>()
        .join("\n");
    sub.error(
        clap::error::ErrorKind::MissingRequiredArgument,
        format!("the following required arguments were not provided:\n{list}"),
    )
    .exit()
}

/// The command asked for.
fn run_command(cmd: Cmd, g: &Global) -> anyhow::Result<()> {
    match cmd {
        Cmd::Align(a) => commands::align::run(a, g),
        Cmd::Pairs(a) => commands::pairs::run(a, g),
        Cmd::Multimer(a) => commands::multimer::run(a, g),
        Cmd::Score(a) => commands::misc::score(a, g),
        Cmd::Createdb(a) => commands::createdb::run(a, g),
        Cmd::Index(a) => commands::prefilter::run_index(a, g),
        Cmd::Prefilter(a) => commands::prefilter::run(a, g),
        Cmd::Search(a) => commands::search::run(a, g),
        Cmd::Cluster(a) => commands::cluster::run(a, g),
        Cmd::Rerank(a) => commands::rerank::run(a, g),
        Cmd::Peel(a) => commands::misc::peel(a, g),
        Cmd::Msa(a) => commands::msa::run(a, g),
    }
}

#[cfg(test)]
mod tests {
    use super::Cli;
    use clap::CommandFactory;

    /// clap's own checks of every subcommand (names that options refer to,
    /// conflicts, requirements). clap compiles them only with debug
    /// assertions: `cargo test` (the dev profile) runs them, `--release` and
    /// `--profile testfast` do not.
    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }
}
