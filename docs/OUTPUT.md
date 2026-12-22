# ICARUS2 outputs

What ICARUS2 2.21.0 prints and writes: the labels used everywhere (1), the findings (2), the files of `icarus align`
and `icarus score` (3), the columns and formats of `icarus pairs` and `icarus search`, with the column that a family
tree adds (4), the files of `icarus msa` (5), the safety rules, resumable runs and environment variables (6), and the
outputs of `icarus multimer` (7). The [wiki](https://github.com/DSIMB/ICARUS2/wiki) says which command to use for what.

## 1. Labels

The same labels are used in the terminal report, every file and every column.

| label | meaning |
|---|---|
| `[1]`, `[2]` | the two structures, in command-line order. Files and columns always list structure 1 first, whichever one was cut into bodies. |
| peeled / moved | the structure cut into rigid bodies and moved onto the other one |
| rigid / fixed | the other structure, kept in its input coordinates |
| `PU1`, `PU2`… | the Protein Units of the peeled structure at the finest Protein Peeling level (at most 10), numbered along its sequence. In one-character tracks, PU10 and above are shown as `a`, `b`… |
| `B1`, `B2`… | the rigid bodies, numbered along the **peeled** structure's sequence. A body is a sequence stretch moved by one rotation + translation; refinement can move its boundaries across the original PU boundaries. |

Body colours, colour-blind safe (Okabe–Ito), identical in the terminal, the
PyMOL and the ChimeraX scripts: B1 `#0072B2` (blue), B2 `#E69F00` (orange),
B3 `#009E73` (green), B4 `#CC79A7` (purple), B5 `#56B4E9` (sky blue),
B6 `#D55E00` (vermillion). Residues of the rigid structure take a lighter
shade of the body aligned to them; unaligned residues are grey.

Residue numbering: human-facing text (report, FASTA/Clustal/Stockholm
descriptions, the `bodies` columns) and viewer selections use the author
residue numbers of the input files. Columns borrowed from BLAST/Foldseek
(`qstart`, `qend`, `tstart`, `tend`, and the `.m8` file) use 1-based
sequence positions, in alignment-column order (not minimum/maximum). For a reordered alignment the start may exceed the end. `pairs.tsv` and JSON give both positions and exact author IDs, including insertion codes, negative numbers and numbering gaps.

## 2. Findings

Findings describe the **computed alignment**, not established evolutionary events.
A fitted body is not necessarily a biological domain; relative rotation is not
proof of a physical hinge; an unmatched stretch is not proof of an insertion or
deletion. The report puts the rigid-score caveat before interpretations.

The JSON type names and compact codes below retain their existing spelling for
compatibility. Their meaning is operational:

| displayed observation | rule | JSON type / code |
|---|---|---|
| circular permutation-like order | bodies with at least 10 aligned pairs within 5 Å occur in a cyclic rotation of their sequence order | `circular_permutation` / `CP+`, `CP-` |
| non-sequential alignment | those bodies occur in another order | `non_sequential` / `NS+`, `NS-` |
| relative body rotation | consecutive bodies remain adjacent in reference order, pass the junction heuristic, and have a relative fitted rotation of at least 10° | `hinge` / `hinge:N` |
| unmatched internal stretch | at least 5 consecutive residues in either input have no partner in this alignment, between matched regions | `insertion` / `ins:N` |
| unmatched terminal stretch | an N- or C-terminal unmatched run of at least 5 residues | `terminal_extension` / `ext:N` |
| unaligned body | a body with no aligned pair within 5 Å | `unaligned_body` / `unaligned:N` |
| improvement from flexible fitting | compare rigid and flexible scores; `gain` requires multiple bodies and `tm_conn − tm_rigid_max ≥ 0.1` (other modes: `tm_conn − tm_rigid` with one normalisation) | `flexibility_gain` / `gain` |
| fold-similarity caveat | `tm_rigid_max < 0.5`: the rigid fit does not establish fold-level similarity; flexible scores can be high for unrelated proteins | `homology_hint` / no code |

`+` means the tested links between topology bodies pass the **junction
compatibility heuristic**. For each link, the last core pair of the first body
and the first core pair of the next provide two anchors in each structure. If
the moved-chain anchors are separated by `sep` sequence steps, the distance
between their partners in the fixed structure must be at most
`min(6 + 1.5 × (max(sep, 1) − 1), 25)` Å. `-` means at least one link fails
(or lacks anchors). This is the rule used by the connected score; it does not
measure a peptide bond or guarantee that the independently transformed body
boundaries form a physically continuous chain. The detailed report and JSON
include the anchor IDs, separation, measured distance and allowed distance.

`sep` counts the residues missing from the loaded chain: those dropped by
`--min-plddt` and those absent from the file (unmodelled loops). Between two
consecutive loaded residues, it adds the difference of their author residue
numbers when the chain is broken there (C-alpha atoms more than 4.2 Å apart)
and the number increases by more than one; otherwise one step. So a
40-residue loop masked between residues 100 and 141 gives `sep` = 41 (limit
25 Å), not 1. Insertion codes (52, 52A, 52B) are one step each, and so are
numbering jumps between bonded residues (a renumbered segment) and
numbering that goes back (a permuted construct keeping its parent's
numbers): there the file does not tell how many residues are missing. Author
numbers are kept in databases, so a structure read from a database gives the
same `sep`.

With `--mode local`, `gloloc` or `locglo`, unmatched residues of a local
structure outside the hit — its unaligned ends, and residues of a peeled local
structure outside every body — are not insertions or terminal extensions: the
report counts them as outside the hit, and JSON marks their gaps
`"outside_hit": true`.

The `findings` column joins codes with `;` (for example `CP+;ins:3;ext:1;gain`);
`-` means no finding. `max_hinge_angle` reports the largest relative rotation
between consecutive fitted bodies, regardless of whether it passes the other
hinge-reporting criteria. A threshold is a screening rule, not proof of ancestry.

## 3. `icarus align`

`icarus align A B` prints the full report only (`--model1` / `--model2` select specific NMR models, and `--reference 1|2` pins the rigid target). Incomplete or unusual inputs (Cα-only files, missing backbone atoms, non-standard residues, alternate conformations resolved by highest occupancy, or chain breaks) are reported as explicit warnings on stderr, in the text report, and in `inputs[k].warnings` in JSON; malformed structures with fewer than 3 usable Cα atoms (or fewer than 10 after `--min-plddt` masking) are rejected with an actionable error. `--report brief` gives a shorter
view with the evidence limit, fit quality, coverage, body order and counts of
unmatched stretches. `--report full` (default) adds all scores, PU/body tables,
junction evidence and residue-level alignment. The text report file uses the
same detail setting. With `--mode` other than `global`, the report names the
mode under STRUCTURES, labels the headline TM-score with its normalisation,
and counts residues outside the hit separately from unmatched stretches.

The topology schematic lists every body in sequence order for the moved input
and reference order for its matched partners. Spacing is **not proportional** to
length; short bodies remain labelled without colour. The ▲ lines count all
unmatched residues. Classification of the order uses only bodies with at least
10 core pairs; the schematic also includes smaller fitted bodies.

`-o DIR` writes files named
`<name1>_vs_<name2>.<suffix>` (`--prefix` changes the name); without
`--formats`, the default set (★) is written. `--formats all` writes every
format. `pml` and `cxc` bring the PDB they open.

| `--formats` key | suffix | content |
|---|---|---|
| `report` ★ | `.report.txt` | the terminal report, without colours |
| `pdb` ★ | `.superposed.pdb` | One model, both structures: chain A = structure 1, chain B = structure 2. The peeled structure is moved body by body and keeps its sequence order; each body has its own segment id (`B1`, `B2`…, columns 73–76), to distinguish the fitted pieces. Independent transforms can leave discontinuities at body boundaries. The rigid structure keeps its input coordinates. B-factors (pLDDT for AlphaFold models) are kept. `REMARK` lines give the source files, the original chains, the role of each chain, the scores, topology and findings, and each body with its range and transform (x' = R x + t). |
| `pml` ★ | `.pml` | PyMOL script: `pymol <prefix>.pml`, run from the output directory. Objects named after the structures (plus a toggled-off `<peeled>_rigid` single-body comparison object for multi-body fits), body colours, selections `B1…`, `B1_partner…` (rigid residues aligned to each body), `G1…` (rigid groups), `PU1…`, `aligned`, `core_5A` (pairs within 5 Å), `indels`, and screw-axis cylinders (`axis_G1_G2` when group turn ≥ 5°). |
| `cxc` | `.cxc` | the same for ChimeraX: `chimerax <prefix>.cxc` (resolves sibling PDB relative to the `.cxc` file, works from any directory; includes `G1…` selections and `axis_G1_G2` cylinders) |
| `fasta` ★ | `.aln.fasta` | the pairwise alignment. Header: name, `[k]`, role, and for the peeled structure its bodies in the order they appear along the rigid one, plus the topology. |
| `clustal` | `.aln` | CLUSTAL W, 60 columns per block, residue counts, standard conservation line (`*` identical, `:` strongly similar, `.` weakly similar) |
| `sto` | `.sto` | Stockholm 1.0: `#=GF` scores, topology and findings; `#=GS` descriptions; per-column tracks `#=GC body`, `#=GC PU` (`.` = none) and `#=GC dist` (`|` ≤ 1 Å, `:` ≤ 2 Å, `+` ≤ 4 Å, `-` > 4 Å, `.` gap) |
| `m8` | `.m8` | BLAST tabular, one line per body: `query target fident alnlen mismatch gapopen qstart qend tstart tend evalue bits body tm_body rmsd`. `evalue` and `bits` are the pair's (section 4.1), repeated on each body's line. `tm_body` is the body's share of `tm_flex` (the shares add up to `tm_flex`). |
| `pairs` | `.pairs.tsv` | one row per alignment column: `col body pu pos1 resid1 aa1 pos2 resid2 aa2 dist` (`pos` = 1-based position, `resid` = author residue id, `dist` = Å after superposition); `-` for gaps |
| `tsv` | `.tsv` | the 25-column one-line summary of `pairs` (header + row: 20 core alignment columns, `ms`, `evalue`, `bits`, `evalue_conn`, `prob`) |
| `json` ★ | `.json` | everything, schema `icarus-align/1` (section 4.3) |

The report gives the E-value under SCORES (section 4.1): the E-value of the
rigid solution with its bits, and the E-value of the connected solution, for
`--db-size N` structures searched (default 1: the significance of this one
comparison). The next line gives its upper limit and what it rests on
(in words, what `table`, `tail` or `range` of `evalue_basis` means):

```text
  E-value 6.51e-04 · 10.6 bits (rigid) · connected score E-value 7.51e-15  1 structure searched
  upper limit of the E-value 3.79e-03 · inside the recalibration table; connected: below the end of the recalibration table (tail model scaled by the end-of-table recalibration factor)
```

`align --tsv` prints a 24-column stdout record: the 20 core alignment columns
followed by the E-value columns (`evalue`, `bits`, `evalue_conn`) and the
homology score (`prob`), omitting `ms` and `prob_logodds`.

**Non-sequential alignments** (e.g. circular permutations): FASTA, Clustal
and Stockholm use the ICARUS chimera order. The columns follow the rigid
structure, and the peeled structure's residues appear body by body in that
order, so its gap-free row is its sequence permuted as the header says. The
`.m8` file gives one line per body, each a sequential local alignment, like
the HSPs of BLAST. `pairs.tsv` is the exact residue mapping.

`--out-pdb FILE` writes the moved structure only, its
residues in the order of the rigid structure (section 4.5). PDB outputs require author numbers within
`-999..9999`. Unrepresentable numbers are rejected before publication rather
than wrapped into ambiguous IDs; alignment and JSON formats remain available.
Viewer selections explicitly list IDs in chains containing insertion codes.

## 4. `icarus pairs` and `icarus search`

### 4.1 Columns (`--format tsv`, the default)

Without `--columns`, `pairs` writes 25 default columns: the 20 core alignment columns (`query … conn_bodies`), `ms`, the E-values (`evalue`, `bits`, `evalue_conn`), and `prob`. `search` appends `prob_logodds` (26 columns), plus `tree` automatically whenever the target database has a tree (`DB.ict`, section 4.7). `--columns c1,c2,…` chooses custom columns; `icarus search --columns help` (or `icarus pairs --columns help`) lists all 68 selectable columns.

| column | meaning |
|---|---|
| `query`, `target` | names of structure 1 and structure 2 |
| `len_q`, `len_t` | lengths of structure 1 and structure 2 (residues) |
| `tm_flex` | flexible TM-score (normalised by the shorter chain in `global` mode, or by the mode's normalisation length) |
| `tm_flex_q`, `tm_flex_t` | flexible TM-score normalised by structure 1 / structure 2 |
| `tm_rigid`, `tm_rigid_max` | best single-body rigid TM-score (mode normalisation / longer chain) |
| `tm_conn`, `n_conn` | connectivity-constrained flexible TM-score (longer chain in `global` mode) and number of bodies in the connected run |
| `n_bodies`, `n_aligned`, `n_core`, `rmsd_core`, `seq_id` | number of fitted bodies, aligned residue pairs, core pairs within 5 Å, core Cα RMSD (Å), and core sequence identity |
| `peeled`, `bodies`, `conn_peeled`, `conn_bodies` | which chain was peeled (`1` or `2`) and body author-residue ranges for the flexible and connected solutions |
| `ms` | alignment time (milliseconds) |
| `transforms` | per-body rotation and translation `r11,…,r33,t1,t2,t3`, bodies separated by `;`, in the rigid structure's order |
| `qlen`, `tlen` | lengths (Foldseek names of `len_q`, `len_t`) |
| `fident` | identical aligned pairs / aligned pairs |
| `alnlen` | alignment columns from the first to the last aligned pair |
| `mismatch` | aligned non-identical pairs |
| `gapopen` | gap openings between the first and the last aligned pair |
| `qstart`, `qend`, `tstart`, `tend` | first / last aligned 1-based position in structure 1 / 2 |
| `qaln`, `taln` | aligned sequences (chimera order, as in the FASTA file) |
| `topology` | `sequential`, `circular_permutation` or `non_sequential` |
| `body_order` | body numbers in the rigid structure's order, e.g. `2,1` |
| `findings` | compact findings (section 2) |
| `n_indels` | internal unmatched stretches of at least 5 residues, both structures |
| `max_hinge_angle` | largest rotation between consecutive bodies (degrees) |
| `mode` | alignment mode: `global`, `local`, `gloloc` or `locglo` (`--mode`) |
| `alntmscore` | flexible TM-score normalised by the hit, with `d0` of the hit length (`tm_flex` in local mode) |
| `qcov`, `tcov` | fraction of structure 1 / 2 aligned within 5 Å (`n_core` divided by its length) |
| `tm_rigid_min` | the rigid solution normalised by the shorter chain, in every mode (`tm_rigid` in global mode) |
| `evalue` | E-value of the rigid solution (its kernel sum, `raw_rigid` of the JSON outputs, section 4.3): the number of unrelated structures, of these lengths and helix and strand contents, expected to score at least as high in a search of N structures |
| `bits` | −log2 of its P-value: `evalue` = N · 2^−`bits`; independent of N |
| `evalue_conn` | E-value of the connected solution (`raw_conn` of the JSON outputs, the one `tm_conn` scores) |
| `evalue_comb` | E-value of the two together: N times twice the smaller of the two P-values (at most N), a Bonferroni bound; not a default column |
| `evalue_upper` | upper limit of `evalue`: its 97.5th percentile when the tail and the recalibration are fitted again on draws of the fold groups. How much the calibration moves with the folds it was made on, not an interval for this pair; not a default column |
| `evalue_basis` | what `evalue` rests on. `table`: inside the recalibration table and the range of the structures the null was fitted on. `tail`: the P-value of the model lies below the end of the recalibration table (10⁻⁴·⁵ to 10⁻⁵·¹ according to the mode and score); it is then multiplied by the ratio the table reached at its end, when that ratio is above 1. `range` (checked first): one of the seven descriptors of one of the structures (length, helix share, strand share, elements per 100 residues, longest helix, compactness, chain breaks) lies outside the range of the structures the null was fitted on (percentiles 0.5 and 99.5; lengths 36 to 867). Not a default column |
| `evalue_conn_upper` | upper limit of `evalue_conn`: 97.5th percentile across fold-group bootstrap refits of the connected null; not a default column (TSV only) |
| `evalue_conn_basis` | what `evalue_conn` rests on (`table`, `tail`, or `range`, as `evalue_basis`); not a default column (TSV only) |
| `pvalue`, `pvalue_conn` | the two P-values, four significant digits (`evalue` = N × `pvalue`); not default columns |
| `prob` | homology score, from 0 to 1, four decimals: ranks pairs by how likely the two structures are to be homologous (a superfamily-level group in common); not a calibrated probability; `NA` outside `--mode global` with the default alignment settings. See *Homology score* below |
| `prob_logodds` | its natural log-odds, three decimals: the order of the pairs (several pairs print `prob` = 1.0000), and the way to move it to another share of homologous pairs (below); a default column of `search` (the rows are ranked on it, section 4.6), not of `pairs` |
| `prob_gate` | weight of the sequence-identity fallback model in the log-odds of `prob`, in place of the superposition model: `1 − m1 / 0.05` clipped to `[0, 1]`, where `m1` is the 3D contacts kept per aligned pair; `0` for most pairs, `1` where no contact is kept, and `0` when no two aligned residues are ≥ 6 apart; not a default column |
| `tm_flex_max` | flexible TM-score normalised by the longer chain (directly comparable to `tm_rigid_max` and `tm_conn`); not a default column |
| `tm_rigid_q`, `tm_rigid_t` | best rigid TM-score normalised by structure 1 (query) / structure 2 (target); not default columns |
| `rigid_n_aligned`, `rigid_n_core`, `rigid_rmsd_core` | aligned pairs, core pairs within 5 Å, and core RMSD (Å) of the single rigid superposition; not default columns |
| `seq_id_global` | identical aligned pairs divided by the shorter chain length; not a default column |
| `n_distant`, `max_dist` | count of aligned residue pairs farther than 5 Å apart after superposition, and the largest Cα distance (Å) among aligned pairs; not default columns |
| `n_groups`, `max_group_turn` | number of distinct rigid groups (superpositions) in the flexible alignment, and the largest screw-axis rotation between rigid groups (degrees); not default columns |

**Rows from the quick alignment** (`search` only). With the default alignment
settings and without `--single-pass`, some pairs are aligned first with
lighter settings (`AlignParams::quick_pass`) and aligned again, as `icarus
align` aligns them, only when the log-odds of homology of that quick
alignment reaches `--realign-logodds` (default −5). The pairs that stay below
are reported from the quick alignment: every column of their row (the
TM-scores, the alignment, `evalue`, `prob`, …) is that alignment's, and
`--min-rigid` and `--max-evalue` read it. Which pairs get the quick pass:

- `--exhaustive`: every pair;
- the default level, on a database of more than 64 structures:
  the uncertain candidates only. In round 0, a candidate whose prefilter
  score is below 0.50; in the later rounds, a candidate lent by fewer than 3
  lenders with votes below 0.22. The others
  are aligned once, as `icarus align` aligns them;
- `--fast` and `--pairs`: none (every pair is aligned once, in full).

The run record says which (`light_pass`, section 6). `ms` counts both
alignments of a pair aligned twice.

**E-values**. Each E-value is N × P. P
estimates the probability that two unrelated structures with the lengths
and the helix and strand contents of these two score at least as high when
aligned in the same mode. Unrelated means: of different folds in CATH, SCOP
and ECOD, with no sequence or Pfam relation. Two folds of one architecture
count as unrelated, so a small E-value says "more alike than two different
folds usually are", not "homologous".

- `evalue` judges the rigid solution. `evalue_conn` is the significance of
  the connected solution; when it is much smaller than `evalue`, the
  significance comes from fitting the bodies separately (on the
  concanavalin A / pea lectin circular permutation, 7.51e-15 against
  6.51e-04).
- N is the number of structures in the target database for `search` (at
  every level, also `--fast`, the default level and `--pairs`, which align
  only part of it), and 1 for
  `align` and `pairs`; `--db-size N` sets it.
- E-values are printed with three significant digits (`1.23e-05`). They
  filter nothing unless `--max-evalue E` is given (pairs with a larger
  `evalue` are not written, in every `--format`). The rows of `search` are
  ranked (section 4.6); those of `pairs` are not sorted.

How far to trust them. The score has a ceiling: each aligned pair adds at most 1 to the kernel sum,
so it never exceeds the length `L` of the shorter structure. Every null (rigid and connected in the four
modes, and the two nulls of `icarus msa`) models both its quantiles and its tail on the log-barrier scale
`T = −ln(1 − S/L)`, so that quantiles always lie strictly below `L`; `L` is floored at the lower spline knot
(33 residues in `global`/`local`/`msa` seed mode, 35 in `gloloc`/`locglo`, 41 for the `msa` model null), so a
chain of about 15 residues or fewer cannot get a small P-value, even against itself (from 20 to 32 residues a
self-match still can, more and more as it nears 33).

- **The word "calibrated" is not claimed.** The wiki shows the [false positives observed against those expected](https://github.com/DSIMB/ICARUS2/wiki/Scores-and-files#the-e-value) on three labelled sets.
- **False positives come as families.** A query that resembles a family by one piece, typically a short chain of one
  or two helices laid on a long helix, gets that family as dozens of hits when the database holds it in many copies:
  such hits should be read as one family, not as independent draws. Short helical chains are the known case where
  E-values are too small.

**Homology score** (`prob`, and its log-odds `prob_logodds`).
The E-value answers "how often would unrelated structures score this high?"; `prob` ranks pairs by how likely they are
to be homologous. It is not a calibrated probability. It reads 34 alignment features (two fixed linear-tail null P-values decoupled from E-value recalibration, TM-scores, sequence identity,
core coverage, core RMSD, chain lengths, body and gap counts, conserved 3D contacts across three sequence-separation
bands, spatial-neighbour alignment fraction, and asymmetric containment features normalised by the shorter chain) via
a strict 26-feature GAM blended smoothly below log-odds −2 with 34-feature twilight analog and homolog models, learned
from 19,574 experimental PDB domains free of SCOPe40 and any 40 % sequence relative of SCOPe40.

- **Contact gate & clean sequence fallback:** where an alignment keeps fewer than 0.05 3D contacts
  per aligned pair (Cα within 8 Å, ≥ 6 residues apart, when contacts are geometrically possible), `prob_gate` shifts
  weight to a sequence-identity fallback model whose background identity (`SEQ_P0 = 0.072971`) and spline curve were
  fitted on 4,000,000 different-fold pairs from the SCOPe40-free 19,574-domain pool.
- **Ranking performance:** `prob` ranks hits substantially better than raw E-values across unseen PDB domains, AlphaFold models, and SCOPe40 (see the [benchmarks](https://github.com/DSIMB/ICARUS2/wiki/Benchmarks)).
- **Its number.** It reflects a search prior in which about 1.52 % of pairs are homologous (the training pool's prior).
  Treat `prob` primarily as a ranking score; for a database with an expected homologous share `s`, shift `prob_logodds` by `ln(s / (1 − s)) − ln(0.0152 / 0.9848)`.
- **Learned in global mode with the default settings:** the column is
  `NA` in the other modes and with non-default body settings (the hidden
  `--shared-bodies`); `search` prints a one-time notice outside `global` mode.
  Learned on experimental PDB domains whose shorter chain had 32
  to 317 residues and longer 64 to 554 (99 % of the pairs): beyond, its
  curves are extended linearly.
- **Where it is written:** in the TSV columns, in the JSON Lines records and
  `icarus align --formats json` (`scores.prob`, `scores.prob_logodds`,
  `scores.prob_gate`; null when not given), and in the report of `icarus
  align` (which says when the sequence decided); not in the m8 format. In the
  msa.json of `icarus msa`, for a set of two only (section 5).
- **What it is not:** an E-value; it does not depend on the size of the
  database (`--db-size`).

With `--mode` other than `global`, `tm_flex`, `tm_rigid` and `tm_conn` use the
normalisation of the mode: structure 1 (`gloloc`), structure 2 (`locglo`) or
the hit (`local`). The other columns keep their
definitions.

Example: all circular permutation-like orders passing the junction heuristic:
`awk -F'\t' 'NR == 1 || $0 ~ /CP\+/' results.tsv` (with the `findings`
column), or `zcat flexible_alignments.tsv.gz | grep -F 'CP+'`.

### 4.2 Modes

- `--format tsv`: one line per pair, with a header.
- `--format jsonl`: one JSON object per pair (schema `icarus-pair/1`).
- `--format m8`: one line per rigid body, as the `.m8` file of `align`,
  with no header.

### 4.3 JSON documents

`icarus-align/1` (`align --formats json`) and `icarus-pair/1` (JSON Lines)
share these keys: `inputs` (`label`, `name`, `path`, `chain`, `model`, `models_total`, `length`, `sequence`, `resid` as an ordered array of author IDs, `warnings`),
`peeled`, `rigid`, `superpositions`, `rigid_peeled`, `rigid_transform`, `rigid_groups` (group transform, bodies, and screw-axis motion relative to Group 1), `local_deviations`, `other_direction` (the solution found by cutting the other structure; with `--mode local` its `tm_flex` is the kernel sum divided by 100 and only `objective` and `chosen_objective` compare),
`scores` (`tm_flex`, `tm_flex_1`, `tm_flex_2`, `tm_flex_max`, `tm_rigid`,
`tm_rigid_1`, `tm_rigid_2`, `tm_rigid_max`, `tm_conn`, `n_conn`, `n_aligned`, `n_core`, `rmsd_core`,
`seq_id`, `fident`, `seq_id_global`, `rigid_n_aligned`, `rigid_n_core`, `rigid_rmsd_core`, `rigid_seq_id`, `n_distant`, `max_dist`, `lnorm`, `alntmscore`, `qcov`, `tcov`, `raw_flex`, `raw_rigid`,
`raw_conn`, `tm_rigid_min`, `evalue`, `bits`, `evalue_conn`, `evalue_comb`,
`evalue_upper`, `evalue_basis`, `db_size`, `prob`, `prob_logodds`, `prob_gate`
— null where the homology score is not given; E-values as numbers, 0 where they fall below
the smallest double; `raw_flex`, `raw_rigid`, `raw_conn` are the kernel sums before normalisation),
`pus`, `pu_levels` (the whole Peeling hierarchy),
`bodies` (number, start/end, `pus`, `rank`, `target` span, counts, RMSD,
identity, `tm_share`, `tm_body`, `tm_body_peeled`, `group`, `transform` as 3 rows of `[R | t]`), `body_order`,
`gaps` (with `"outside_hit": true` for gaps outside a local hit), `junctions` (bodies, connected, distance, angle, colinear,
`peeled_anchors`, `rigid_anchors`, `sequence_separation`, `distance_limit`),
`topology`, `findings`, `mode`, and `alignment` (`columns_follow`, `rows`,
`body_track`, `pu_track`, `columns`). Each alignment column has `residue1`,
`residue2` (null for a gap), `body`, `pu` and `distance` (Å, null for a gap),
always in command-line input order. Residues are `{"pos": 1-based position, "resid":
author id}`. `icarus-align/1` adds `schema`, `icarus_version`, `command`,
`parameters` (`min_plddt`, `mode`, `reference`, `db_size`), `timing` and `files`; `icarus-pair/1` adds `schema` and `ms`.

### 4.4 pLDDT masking

`--min-plddt T` drops the residues whose C-alpha B-factor (the pLDDT of
predicted models) is below `T`, before any preprocessing; `0` keeps every
residue. Masked residues are absent from every output, but their author
numbers still count in the junction heuristic (section 2).

`createdb --min-plddt T` records `T` in the database header (database format
version 3, which also stores the FNV-1a 64-bit content hash of all records;
legacy unhashed format 1/2 databases are refused by `search`/`index`/`cluster` and can be
upgraded once with `icarus createdb OLD.icdb NEW.icdb`). A single `search` query and its database should be masked alike:
the unmasked disordered regions of an AlphaFold query dilute the scores of
its homologues in a masked database (a 77 %-disordered query ranked its known
homologues 13,950th to 170,155th by `tm_rigid_max`, against 1st to 4th once
masked like the database). So `search`:

- applies the database's `T` to an **AlphaFold query** (a UniProt accession,
  a file named like AlphaFold DB models, `AF-…-model_v…`, or a file whose first
  8 KB mention AlphaFold, as the TITLE of AlphaFold DB PDB files does) given
  without `--min-plddt`, and says so; `--min-plddt 0` keeps every residue;
- for another query given without `--min-plddt`, notes the database's `T`
  (a predicted model from elsewhere should be given `--min-plddt T`);
- warns when `--min-plddt` differs from the database's threshold, when the
  query is masked but the database is not, when the database does not
  record its masking (version 1) and the query is an unmasked AlphaFold model,
  and when a query database and a target database are masked differently;
- hashes the masked query for the prefilter (the level `--fast` and the
  default level), as the database's structures were hashed.

The threshold applied to the query is recorded in the run record
(`settings.min_plddt`, section 5). C-alpha coordinates are held in single
precision, as databases store them: a query gives the same results read from
its file or from a database.

### 4.5 Models

`align --out-pdb FILE` writes the moved structure only, in
target order. `align -o DIR --formats pdb` writes both structures superposed
(`<name1>_vs_<name2>.superposed.pdb`, section 3). `pairs` and `search` write no
coordinate files (`search` databases store C-alpha coordinates only).

### 4.6 Order of the rows of `search`: `--sort` and `--top`

Once every pair of a search is aligned, its rows are post-processed once (the column `tree`, then the
order of the rows; section 6), whatever the level, before `OUT` is published: a published `OUT` is always complete. With `--sort best`, the default, the rows of each query are written best first
(`src/rank.rs`); the queries keep their order, and the rows of a query follow each other.

- **TSV**: the rows are compared on the first of `tree`, `prob_logodds`, `prob`, `evalue` (lower is better),
  `bits`, `tm_flex`, `tm_rigid_max`, `tm_rigid`, `seq_id`, `rmsd_core` (lower is better) that the output has; ties break
  on the next available key in that order, then exact self-hits (`target == query`), then target name alphabetically. A
  value `NA` comes last. The columns `tree`, `prob_logodds` and `prob` are not read when the alignment settings are not
  those the homology score was learned with (`--mode` other than global, or another body cost): the rows
  are then ranked by `evalue`.
- **JSON Lines**: the same keys, read from the fields of each record wherever they are nested.
- **m8**: by `evalue`, then `bits`; the lines of a pair (one per rigid body) are kept together.
- An output with none of these columns, or without `query` and `target`, is left in the order aligned, with a
  warning.

`--sort database` keeps each query's rows together in the order its pairs are aligned in; `--sort list` (with `--pairs`) preserves the input pair-list order. The order and the tree are settings of a run: asking the same output with another `--sort`, or with or without `--no-tree`, is refused like any changed setting. Ranking a
ranked file changes nothing. `--top N` (default 10; 0: none) shows on stderr the N best hits of each of the first
20 queries, with those of the columns `target`, `prob`, `evalue`, `tm_flex`, `tm_rigid`, `n_bodies`,
`n_aligned`, `seq_id`, `len_t` that the output has; the table is not shown when the rows themselves go to a
terminal.

### 4.7 The tree of a database: `icarus cluster` and the column `tree`

`icarus cluster DB.icdb` writes the database's tree next to it (`DB.ict`) and its families (`DB.clusters.tsv`:
`representative<TAB>member`, the families together, a structure alone being its own representative), with the
tree's record `DB.ict.made` (the database's identity, the version, the settings, the tree's size and the hash of
its content). Run again with the tree in place: when it is the tree of this database built with these settings,
its size and content as recorded, nothing to do (one line, exit 0, also for every
process of a build split with `--parts`, a late helper included); `--force` builds it again; a tree of another
database or settings, without its record, or changed since (another size, a content that hashes otherwise) is
an error saying so (a search that loads the tree does not hash it). The build
(`src/tree.rs`, `src/commands/cluster.rs`):

1. each structure is aligned with its 100 best prefilter candidates (a pair once), and 3,000 random pairs (fixed by
   a seed) give the **floor**, their median log-odds;
2. **families**: average linkage over the measured pairs in which each structure describes the other (the smaller of
   `tm_flex_q` and `tm_flex_t` at least 0.5), the mean over measured pairs only, while it is at least 8;
3. one **representative** per family: the member with the highest mean measured log-odds inside it (ties, as in every
   family of two: the first tied member in the tree's order of leaves, which for a family of two is the member that
   comes last in the database);
4. two families are compared when a pair of their members was measured, or when one representative is among the
   other's 100 best prefilter candidates among the representatives (a database of the representatives,
   `DB.ict.reps.icdb`, while the build runs); their representatives are aligned unless that pair was, and that
   log-odds counts for every pair of the two families;
5. average linkage goes on over the families, each link weighted by the product of the two families' sizes; when
   only one side of a merge has a link with a third cluster, the other side counts the floor; the
   linkage stops when the best mean falls below the floor, and what is left joins at the floor, one after another,
   the largest first. The heights therefore fall, or stay equal, from the
   leaves to the root within the family step and within this upper step, while across the seam between them a link between
   two families (from their representatives) can still exceed a merge inside one of them. The binary tree file format is `icarus-tree-2`.

The build holds what grows with the number of pairs in files, not in memory: the candidate pairs are sorted in
pieces of 64 Mi pairs (`DB.ict.keys`, `DB.ict.all_keys`), the measured pairs are read in passes from a file of their
own (`DB.ict.measured`, 24 bytes a pair), and the families are computed component by component (`src/families.rs`):
a family lies inside one connected component of the described pairs with a log-odds of at least 8, so the
components are grouped up to 16 million pairs (a larger one alone) in `DB.ict.families/` and computed one group at a
time, then their merges are put in the order and the numbering of one run over the whole database: the same
families, merges, heights and representatives, byte for byte. The representatives' database is copied record by
record. The step above the families (`src/upper.rs`) sorts the pairs of families into a file
(`DB.ict.family_pairs`), lists the pairs of representatives to align from it, and runs the same linkage on sorted
arrays (about 100 bytes a pair of families): the same tree, byte for byte.

The build is resumable (files `DB.ict.*`, removed automatically at the end of a single-process build); `--force` starts over. With `--parts N` (build the prefilter index first), one automatically elected leader process (holding `DB.ict.leader/`) runs the non-sharded steps (pair-list assembly, family clustering, `reps.icdb`/`reps.icx`, and tree joining) while all processes share **both prefilters and both searches** via `--parts N`; pass `--parts-only` on low-memory worker nodes that should not lead. A split build keeps its intermediate `DB.ict.*` files until you run `icarus cluster DB.icdb --remove-build-files` once in a single process after all workers finish. The two lists of pairs (`DB.ict.pairs.tsv`, `DB.ict.rep_pairs.tsv`) and
their rows are ordered by a breadth-first walk of the candidate pairs (`search --sort list`) so each part reads few structures. The tree records the database it was built from (file size, structure count, and the FNV-1a 64 content hash stored in a format-3 database header): a search refuses a tree that does not match its
database (rebuild it, or search with `--no-tree`). The prefilter index (`DB.icx`) records the same
identity and is refused the same way.

| column | |
|---|---|
| `tree` | `(prob_logodds + T) / 2`, `T` the mean log-odds between the query's branch and the target's branch. In a search of the database against itself: `T` is the height at which the two branches join. Any other query is placed as one more leaf, from its own rows (structures it was not aligned with count its lowest log-odds, capped at the tree's floor): it joins the branch X with the highest `min(mean(q, X), height(X))` among the branches still apart at that level; for a target in X, `T = mean(q, X)`; for a target in the branch B its side (n structures) joins at node a, `T = (mean(q, B) + n height(a)) / (n + 1)`. Not a calibrated log-odds: an order of the hits. A target that is not in the tree keeps its log-odds; `NA` where the log-odds is `NA` |

Every search against a database with a tree gets the column `tree`, at every level (`--fast`, the default,
`--exhaustive`, `--pairs`), with the TSV format and the default alignment settings; `--no-tree` leaves the column
out. The tree changes no alignment and no other column, and no level needs it. In a search of the database against
itself a query is read in the tree (and its row with itself keeps its log-odds); any other query, even one whose
name is in the tree, is placed from its rows. The query is placed from the rows the search reports: with
`--min-rigid` or `--max-evalue`, or at a level that aligns only candidates (`--fast`, the default level), it is
placed from fewer rows. At the default level the rounds add at most a capped number of candidates a round; where
more rows would help the tree's ranking, `--lender-candidates 100` lifts the cap.

## 5. `icarus msa`

`icarus msa INPUTS... -o DIR` aligns structures in the chosen `--mode` by one
of two methods.

- **`--method consensus`, the default**: a consensus model of the family is built
  from seed structures and every structure is aligned to it. The model is
  the center, under the name `consensus`; it is not a row of the alignment.
  Two structures get their pairwise alignment, re-aligned, with one of them
  as the center. Above 64 structures, the structures the model does not
  describe (another fold, another arrangement of domains) get models of
  their own: `consensus` then holds
  the positions of every model, the seeds listed are those of every model,
  the first model's first, and the scores of a structure are those of its
  alignment to the model it follows (its E-value is its significance as a
  member, below). The models are named
  `consensus`, `consensus.2`, `consensus.3`…: the `target` column of the
  members' table and structure 2 of `pairwise` in the JSON file say which
  one a structure is aligned to, with that model's length and positions.
- **`--method star`**: every structure is aligned to one of them, the center
  (the medoid, or `--center NAME`). It is also what runs when `--center` is
  given or `--mode` is not global, where the consensus method is not validated; a status line
  says so.

INPUTS
are structure files (plain or `.gz`), directories (searched recursively),
text files listing structure paths, or databases (`.icdb`, C-alpha only;
`--names FILE` keeps the structures it names). Names identify the rows and
must be distinct. The report goes to the terminal and to the report file;
`--prefix` (default `msa`) names the files and `--formats` chooses them
(default ★; `all` for every one; pml and cxc bring the PDB they open).

| `--formats` key | file | content |
|---|---|---|
| `report` ★ | `msa.report.txt` | structures, the center (the consensus model and its seeds, or how the center structure was chosen), the alignment's scores, each member's pairwise scores against the center, its E-value as a member of the set and the structure or model it is closest to (below), and how many E-values do not rest on the recalibration table |
| `fasta` ★ | `msa.fasta` | the alignment; consensus: the structures in input order (the model is not a row); star: the center first, then the members in input order; header: scores of the member against the center |
| `core-fasta` | `msa.core.fasta` | alignment restricted to core columns only (≥ 50 % of members within 5 Å of the center), FASTA format |
| `a3m` ★ | `msa.a3m` | the center's columns only (consensus: the positions of the model): residues paired to the center in upper case or `-`, the member's other residues in lower case after the center residue they follow (residues outside a local hit included) |
| `clustal` | `msa.aln` | Clustal W, 60 columns per block, conservation line over all rows |
| `sto` | `msa.sto` | Stockholm: `#=GF CC` scores, `#=GS` descriptions, a `#=GR <name> body` track per member (its body numbers), `#=GC core` (`*` core column) |
| `pdb` ★ | `msa.pdb` | MODEL 1 is the center (consensus: the consensus model, one C-alpha per position at the centroid of the residues placed on it; star: the center structure with its input coordinates), then one MODEL per member moved body by body onto it (segment ids B1, B2…), chain A; REMARKs name the models |
| `pml` ★ | `msa.pml` | PyMOL: one object per structure, the center grey, members coloured by body, selection `core` |
| `cxc` | `msa.cxc` | ChimeraX: models `#1.1` (center), `#1.2`… renamed after the structures, the same colours, `core` |
| `json` ★ | `msa.json` | everything, schema `icarus-msa/1` (below) |
| `members` | `msa.members.tsv` | one line per member: the 20 core alignment columns, `mode`, `alntmscore`, `qcov`, `tcov`, `tm_rigid_q`, `tm_rigid_t` of its alignment to the center (query = member, target = center; consensus: target `consensus`, or with several models the one the member is aligned to, `consensus.2`…), then its significance: `evalue`, `pvalue`, `bits`, `evalue_upper`, `evalue_basis`, `evalue_by`, `evalue_tests`, `closest` (below) |

**Significance of a member**. It answers one
question: is this structure related to at least one other structure of the
set? It never compares a structure with a model that holds it.

- With the consensus method (global mode), a member is aligned with other
  structures as two seeds are, and with consensus models built without it.
  Each of these alignments has a P-value, from a null fitted for that kind
  of alignment. The P-value of the member is the smallest of them times
  their number (`evalue_tests`): a Bonferroni bound. `evalue_by` says which
  kind the smallest was (`pairs`: with another structure; `model`: with a
  consensus model), and `closest` names that structure or model.
- A set of two: the P-value of the pair, as `icarus align` gives it
  (`evalue_by` = `pair`).
- `--method star`: the P-value of the member's alignment with the center,
  from the null of the mode (`evalue_by` = `center`).
- `--method consensus` forced in another mode than global: no null was
  fitted for it; P = 1 and `evalue_basis` = `none`.

`evalue` is the P-value times the structures of the set. It is not a test
of membership of a family: two strangers of one fold vouch for each other.
On locked sets, a structure unrelated to every structure of a set got
P ≤ 0.01 in 7 of 1,872 cases in sets of up to 64 structures (18.7 announced
at that level) and in 3 of 3,000 above 64 (30 announced); 96.7 % of the true
members had P ≤ 0.01 in the first, 2,399 of 2,400 in the second. At
P ≤ 0.1, above 64, a structure of the architecture of a family is taken
for a member more often than announced (366 of 3,000 for 300; up to 49 of
125 for one family). Members of a family of close relatives usually carry
`evalue_basis` = `tail`: their P-values lie below what the recalibration
table covers.

The alignment's scores (report, Stockholm, JSON): **MSA-LDDT** as FoldMason
computes it (superposition-free, comparable with FoldMason's numbers), the
**mean pairwise TM-score** of the rows in the common frame, and the **core
columns**, where at least half of the members lie within 5 Å of the center
residue (the consensus method with several models: of the position of the model each is
aligned to). Columns follow the center's residues (consensus: the model's positions),
with the residues of members that have no center partner in insertion
columns. With the consensus method every row is in sequence order, and the insertions at one
place are stacked, not aligned to each other. With star the rows of permuted
members are out of sequence order (as for the peeled structure of a
pairwise FASTA), so tools that read an alignment as plain sequences misread
them: the JSON file gives each column's residues.

`icarus-msa/1` keys: `schema`, `icarus_version`, `command`, `mode`, `center`
(`name`, `row`, `chosen`; star: `given` or `medoid`, with `medoid_by`,
`medoid_scores` per input, `medoid_pairs`; consensus: `model`, with `seeds`, the
names of the seed structures, the model being row 0 and absent from `rows`,
and, when the structures the first model does not describe got models of
their own, `models`: the number of seeds of each model, in the order of
`seeds`;
the consensus method with two structures: `pair`), `scores` (`msa_lddt`, `pair_tm`, `core_columns`,
`columns`, `match_columns`, `insert_columns`; above 400 rows `msa_lddt` and
`pair_tm` are null and `sampled` gives their means and standard deviations
over `samples` sub-alignments of `rows` rows; a sub-alignment's MSA-LDDT is
higher than the whole alignment's, which counts every sparse column), `rows` (`row`, `name`, `path`,
`chain`, `length`, `sequence`, `aligned`, `tm_rigid_member`, `model_coverage`, `significance` (`evalue`, `pvalue`, `evalue_upper`, `basis`, `by`, `tests`, `closest`), and for members `pairwise`: the
pairwise alignment to the center with the keys of `icarus-pair/1`, member =
structure 1; the consensus method with several models: to the model the member is aligned
to, whose positions the residue numbers of structure 2 then are), `columns` (`center`: 1-based center position or null, `core`,
`cells`: `[row, 1-based residue position]` pairs) and `timing_ms`.

**A split alignment** (`--split N`, then `--part K` for K = 1 to N, then
`--join`; consensus method only). `--split` writes `DIR/PREFIX.parts/plan.bin.gz`
(the structures, their paths relative to that folder, the settings, the
consensus model and the rows of its seeds); each part writes
`part_KKKKK.bin.gz` (the rows of its structures, the plan's identifier and its
range of structures: `--join` refuses a part of another plan); `--join` writes
the files of a large alignment (`report`, `a3m`, `members`; `fasta` on request:
the formats are those given to `--split`), the same files as one machine
writes with `--full-rows 1`. The folder `PREFIX.parts` can be deleted once the
alignment is joined. Every step must be run by the same version of ICARUS
(the plan records it).

The homology score in `pairwise` (`prob`, `prob_logodds`,
`prob_gate`; section 4.1) was learned on pairs aligned in global mode with
the default settings, and the members are aligned otherwise (star: in one
direction only; consensus: with the method's own settings
and a re-alignment, and onto a model above two structures). It is null for
them, except for a set of two aligned with the default settings: the pair is
aligned once more as `icarus align` aligns it, for its E-value, and `prob`,
`prob_logodds` and `prob_gate` are those of that alignment, the values
`icarus align` prints.

## 6. Safety, progress and resuming

- **Existing outputs** are refused before any work, with the list of files
  and their dates; `--force` overwrites them. An output may not be one of the
  inputs, including referenced structure files and generated sidecars, even with
  `--force`. Missing output directories are created and announced.
- **Atomic writes**: each writer reserves its own
  `<file>.tmp.<host>.<pid>.<token>.<counter>` using exclusive creation.
  Completed files are synced and published atomically; without `--force`,
  publication also refuses a destination created after the initial check.
  Temporary files are removed on normal errors and interruptions; one left by a
  killed writer is removed by the next writer of the same file once that
  writer is known to have ended (a process of this machine that is gone); a
  live writer's is left alone.
- **`createdb`** writes the database only when complete, with its
  `--min-plddt` threshold in the header (section 4.4). Files that cannot be
  read are counted and listed in `<output>.skipped.tsv` (`path`, `reason`).
  The table of complexes (`.icm`) and the skipped list are written before
  the database; a table or list found without its database, and written by
  `createdb` (a table that reads as one, a list with its header), belongs to
  a `createdb` that stopped before the end and is replaced by the next one
  without `--force` (a status line says so); any other file of that name is
  refused as an existing output; `--force` is required only when the
  database itself exists.
- **Unknown names** in a `search --pairs` list, and structures that `pairs`
  cannot read, are counted and reported, with examples. `search` sorts and
  deduplicates pairs, including reversed orientations and self-pairs for a single
  database, retaining deterministic database order (the order of rows with
  `--sort database`; section 4.6). With `--pairs-by-number`, a `search --pairs`
  list gives structures by their 0-based numbers in their databases (`0, 1, …`,
  the order of `createdb`) instead of their names: where a database has a
  prefilter index, its records are found by byte offset without scanning the
  database, and with `--sort list --parts N` each part reads only its own byte
  slice of the list. `pairs` counts duplicates, self-pairs and
  reverse-orientation rows and retains them in the table.
- **Progress**: on a terminal, a bar with rate, elapsed time and time left;
  otherwise a timestamped line every minute (`ICARUS_PROGRESS_INTERVAL`
  seconds). `-q` prints only errors. `--color auto|always|never`; `NO_COLOR`
  is honoured. `search` has hidden options for pipelines that split one job
  into several runs (`--progress-offset`, `--progress-total`,
  `--progress-label`): the bar then shows the progress of the whole job.
- **The identity of a database**: a database of format 3 (the header's
  version field, bytes 4..8) holds the FNV-1a 64 hash of all its records
  (bytes 20..28), computed by `createdb` (and by any other writer of a
  database) as it writes them; legacy unhashed format 1/2 databases hold
  none and are refused with their format named (upgrade once with
  `icarus createdb OLD.icdb NEW.icdb`, which copies the records unchanged
  with the header hash). The size, the structure
  count and this hash identify the database everywhere a file was made from
  it (the prefilter index and its shards, the tree, the table of
  a database of complexes, the run records, the `.made` records of
  `prefilter -o` and of `cluster`), read in constant time; a tree
  of another state of its database is refused by every search that would
  read it (leave its column out with `--no-tree`, or build it again). **A search trusts
  the header**: it does not read the records again to check the hash (that
  would cost a reading of the whole database at every search). The hash is
  verified against the records, one reading of the file, before any command
  writes a file made from the database and kept for reuse (`icarus index`,
  every process of `icarus cluster`, `prefilter -o`, and a
  search that builds the index): once for a state of the database, by the
  first process that claims it (`X.icdb.verify/`), which records it as
  `X.icdb.verified` (with the database's identity, and the file's size,
  modification time, inode and change time, not the device number, which
  differs between the hosts that mount the same NFS export, so an edit in place, an edit
  that puts the modification time back, or a copy put in its place with
  `cp -p` is verified again); the others read that record. A database in a
  folder that cannot be written is verified by each process itself.
  `icarus createdb --verify X.icdb` does only the verification (exit 0 when
  the hash agrees, 1 when the records were changed in place by another
  tool). **A resumed `search --parts` on a database edited in place exits 0
  and may mix rows of both states**: the parts aligned before the edit are
  joined with those aligned after it (a search reads its records as they
  are and trusts the header, which an edit in place leaves as it was). Run
  `icarus createdb --verify X.icdb` before a long split search, and again
  before resuming one, when the database may have been touched. Swiss-Prot (4.46 GB): 7.3 s (6.2 s CPU) with the file in the page cache, 46 s read from NFS the first time.
- **Prefilter index scaling (`icarus index`)**: `--shard-size N` writes a
  large index as a head `DB.icx` and 1-based shards (`DB.icx.0001`,
  `DB.icx.0002`…) read one shard at a time so peak memory stays bounded. `--hub-cap N` caps posting lists of
  frequent keys (between `N` and the 2.5 % drop limit) by deterministic
  SplitMix64 hub subsampling: keys with `df ≤ N` keep all postings, and keys
  with `N < df ≤ 2.5 %` keep postings only for models in the top `N / df`
  deterministic hash rank, preserving exact global IDF weights and
  one-piece/sharded parity (default: no hub cap, exact 2.5 %).
- **Records of reusable files (`FILE.made`)**: written by the process that
  makes FILE before FILE is published; FILE is reused only when its record
  matches the run asking for it (step, version, databases, settings) and
  FILE has the size recorded; otherwise an error, and FILE is left as it is.
  A file swapped by hand for another of the same size is not seen (no hash of
  large intermediate files).
- **Resumable `search -o OUT`**: rows go to `OUT.partial`; after every block of
  20,000 pairs, the rows are flushed and synced, then `OUT.meta.json` (schema
  `icarus-run/1`) is rewritten atomically with: the ICARUS version, the
  command line, the settings that change the output (`shared_bodies`, `min_rigid`, columns, output mode, `alignment_mode` from `--mode`, `reference`, `db_size`
  and `max_evalue` from the E-value options, the chain and `model` of a single query,
  the pLDDT threshold applied to it `min_plddt`, the prefilter and its sizes, `tree`, `sort`, `part`, and `light_pass`:
  `"realign from log-odds −5"` for `--exhaustive`, `"twilight realign from log-odds −5"` for the default level), the databases (canonical path, size, nanosecond modification time, structure count, and `content_hash`),
  the pair list (path, size, FNV-1a hash), `pairs_total`, `pairs_done`,
  `rows_written`, `bytes_written`, `candidate_cap`, `queries_capped`, `cap_reached`, `started`, `updated`, `finished` and
  `status` (`running` / `complete`); `bytes_written` is, once complete, the
  size of the post-processed file (section 4.6). `OUT.lock` prevents two processes from
  writing one output. Its empty file persists after exit so waiting writers
  always lock the same inode; do not delete it to unlock a live job. When every pair is aligned, the rows of
  `OUT.partial` are post-processed under a second name, `OUT.post` (the column tree, the ranking:
  each step writes a new file, so `OUT.partial` keeps the rows); then the record says complete; then `OUT.post`
  becomes `OUT` (publication is the last act: an `OUT` on disk is always complete, in every mode, split or not),
  and the record stays next to it as provenance. A search stopped or failed in its post step leaves no `OUT`;
  the same command does the post step again from `OUT.partial` (nothing is aligned again); one stopped between
  the record and the publication publishes `OUT.post` at its next run. Running the same command again:
  - interrupted run: resumes from the last checkpoint; trailing uncheckpointed
    bytes are discarded, but a file shorter than the checkpoint is refused;
  - finished run: `already complete … nothing to do` (exit 0);
  - other settings, databases or pair list: refused, with the differences and
    the original command; `--force` starts over;
  - an `OUT` or `OUT.partial` without a record: refused unless `--force`;
  - older records lacking database modification times cannot safely identify
    the original input and are refused; use another output or explicitly restart.
- **A search in rounds (the default level)** is resumable too. Each round is
  a resumable run of its own in `OUT.roundK` (K = 0 to `--rounds`), with its
  record `OUT.roundK.meta.json` and `OUT.roundK.gates`: 16 bytes per aligned
  pair (the two structures' indices as u32, `tm_rigid_max` as f64), written
  before each checkpoint, so that the next round can choose its lenders.
  Running the same command again reads a completed round back and resumes an
  interrupted one at its checkpoint. When the last round is done, the rounds
  are merged with each query's rows together, post-processed (section 4.6),
  then published as `OUT`. Rows asked on stdout go through a private temporary folder.
  A search in rounds cannot be shared with `--parts`; the other levels
  (`--fast`, `--exhaustive`, `--pairs`) can. With `--parts N`, `--discard-parts`
  removes the parts aligned so far (`OUT.parts`) and starts the split search
  over (for example after its pair list changed; run once in a single process
  before starting workers — refused while other processes hold parts), then
  aligns parts as normal.
- **Ctrl-C / SIGTERM**: the first signal finishes the current block, saves
  the checkpoint and exits with status 130 and the command that resumes; a
  second signal stops at once (the last checkpoint still holds).
- **Exit status**: 0 success (including "already complete"), 1 error,
  2 usage, 70 fatal GPU/CUDA error mid-search (resume with the same command or
  rerun without `ICARUS_GPU`), 130 interrupted.

### Environment variables

No environment variable of the table changes an alignment or a score. They are:

| variable | effect |
|---|---|
| `NO_COLOR` | no colours on the terminal (`--color auto`) |
| `TMPDIR` | where `search` keeps the rows asked on stdout until the search ends (section 4.6) |
| `ICARUS_GPU` | with a build `--features gpu` only: `1` runs the candidate refinement and seed scoring of `icarus search` (and of the searches of `icarus cluster`) on every NVIDIA GPU it sees, with the CPU's results to the bit; `check` also computes every answer on the CPU and counts the differences ([GPUs and clusters](https://github.com/DSIMB/ICARUS2/wiki/GPUs-and-clusters)) |
| `ICARUS_GPU_SYNC` | with `ICARUS_GPU`: how the threads that feed a GPU wait, `block` (default), `spin` or `yield` |
| `ICARUS_PROGRESS_INTERVAL` | seconds between two progress lines when stderr is not a terminal (default 60) |
| `ICARUS_LOG_FD` | a file descriptor that also receives the status lines and errors |
| `ICARUS_CACHE` | where ICARUS caches downloaded structures and folder databases (`folders/<name>-<hash of the path>-<version>-db<VER>-<hash of the listing>.icdb`, rebuilt when the folder's files change); falls back to `$XDG_CACHE_HOME/icarus`, then `~/.cache/icarus` |
| `BIOHUB_API_KEY` | the user's key for the [ESM Atlas](https://biohub.ai), asked for by its service: with it, a MGnify id (`MGYP…`) given as a structure is downloaded from there |
| `ICARUS_TIMINGS` | profiling: one line on stderr per stage of `icarus msa` (structures read, seed pairs, model, members, layout, scores, each file written): `timing`, the stage, the wall and CPU seconds since the previous stage, the resident memory now and at its peak (MB) |

Developer / profiling switches (not meant for everyday use): `ICARUS_MULTIMER_STAGES` prints stage timings
of `icarus multimer`; with `--features gpu`,
`ICARUS_GPU_FEEDERS`, `ICARUS_GPU_BACKLOG`, `ICARUS_GPU_DP_MAX`, `ICARUS_GPU_INFLIGHT`, `ICARUS_GPU_MIN_BATCH`,
`ICARUS_GPU_ORDER`, `ICARUS_GPU_PARTS`, `ICARUS_GPU_PTX`, `ICARUS_GPU_TILE` and `ICARUS_GPU_PROF` tune or profile the GPU path;
`ICARUS_PROF` and `ICARUS_PROF_US` (sampling period in microseconds, default `1000`) exist only in builds with `--features prof`.

## 7. `icarus multimer`

`icarus multimer A B` aligns two complexes: every protein chain of each file (the first model only; with
`--all-models`, the chains of every model, as the PDB files of biological units hold one copy of the asymmetric
unit a model). A chain whose identifier was met already is named `A-2`, `A-3`, ….
No E-value or homology score is given for complexes.

**The report** (the default output on the terminal) gives the same numbers as the TSV row in words: the chains
paired, the TM-scores of the complex as one rigid body, the rigid groups with what moved (which chains, by how many
degrees, about which axis), and a section "With permuted pieces" only when a chain is a circular permutation of its
partner. `--tsv` prints the header and one TSV row instead.

**The TSV row** (`--tsv`, `--pairs`, and one row a hit in a search):

| column | meaning |
|---|---|
| `query`, `target` | the two complexes (file names) |
| `chains1`, `chains2` | the chains of each complex |
| `len1`, `len2` | the residues of each complex |
| `paired` | the chain pairs of the rigid solution superposed for good (10 residue pairs within d8, or half the shorter chain when that is fewer) |
| `tm1`, `tm2` | TM-score of the rigid solution normalised by complex 1 and by complex 2, residue pairs in sequence order: the numbers to compare with US-align and Foldseek-Multimer |
| `tm1_perm`, `tm2_perm`, `perm_pairs` | the same with the pieces of a chain pair in any order, and the residue pairs this adds (0: no chain is permuted) |
| `tm_chains` | TM-score by the smaller complex when every chain is superposed on its partner alone |
| `tm_rigid` | kernel sum of the rigid solution at d0 of the smaller complex, per residue of it |
| `tm_flex` | the same count for the rigid groups' solution: every residue pair under the superposition of its group |
| `groups`, `group1` | the number of rigid groups, and the share of the residue pairs the first holds |
| `fine_rigid`, `fine_flex` | one group, and the groups chosen, at 3.65 Å: the numbers the choice of the groups was made on |
| `aligned`, `core`, `rmsd` | residue pairs of the rigid solution, those within 5 Å, their RMSD |
| `chain_map` | `A:B,C:D`: the chains paired in the rigid solution |
| `group_map` | `A:B/1,C:D/2`: each chain pair with the groups that hold at least 10 of its residue pairs |
| `group_moves` | for groups 2, 3, …: turn (degrees) / slide along the axis (Å) / shift of the centre (Å), against group 1 |
| `whole_moves` | the same three numbers for every group, against the complex as one rigid body |
| `alignments` | pairwise alignments of chains computed (chain pairs less the copies) |
| `ms` | alignment time (milliseconds) |
| `chains_similar`, `min_chain_tm`, `max_chain_rmsd`, `chain_evidence` | per-chain similarity diagnostics across paired chains: whether paired chains share strong individual fold similarity, the lowest individual chain TM-score, the highest paired-chain core RMSD (Å), and a compact chain-level evidence summary |
| `candidate`, `prefilter` | (search only) the rank of the hit among the query's candidates, and its prefilter score |

**Files of a pair.** `--json FILE` writes the alignment as one JSON object: `icarus` (the version), `complex1` and
`complex2` (`name`, `residues`, `distinct_sequences`, `chains`: each `chain`, `residues`, `copy_of`, `same_sequence_as`), `lnorm`, `paired`, `tm1`, `tm2`,
`tm1_permuted`, `tm2_permuted`, `tm_chains`, `tm_rigid`, `tm_flex`, `groups_scale`, `pairwise_alignments`, `chains_similar`, `min_chain_tm`, `max_chain_rmsd`, and the
three solutions `rigid`, `permuted` and `flex`, each with `raw`, `chance`, its `groups` (`residues`, `n_aligned`, `n_core`, `rmsd`, `rmsd_core`, `rotation`,
`translation`, and with several groups `against_group1` and `against_one_rigid_body`: `turn_deg`, `along_axis`,
`centre_shift`, `axis`, `axis_point`) and its `chain_pairs` (`chain1`, `chain2`, `raw`, `chain_tm_rigid`, `chain_tm_rigid_max`, `in_place_tm1`, `in_place_tm2`, `rmsd`, `n_core`, `rmsd_core`, `similar`, `turn_from_group_deg`, `rmsd_own`, `pairs`: `[[chain, resid],
[chain, resid], group]`). `--out-pdb FILE` writes complex 1 moved onto complex 2, every residue by the superposition
of its rigid group (with `--rigid`, by the one superposition of the complex), with segment ids `G1`, `G2`, … naming
the groups; `--out-rigid-pdb FILE` writes complex 1 moved onto complex 2 by the single whole-complex rigid superposition even when flexible rigid groups are found. Chains keep their identifiers when these are one character each and all different, otherwise they get
`A`, `B`, … and remarks give the names. With `--pairs LIST` (`id1 id2` per line, `--dir`, `--ext`), one TSV row a
pair (`-o` or stdout), and `--alignments FILE` writes the JSON object of every pair, one a line.

**A database of complexes** (`icarus createdb --complexes DIR C.icdb`): every chain of every file is a structure of
`C.icdb`, named `<file>:<chain>`; a chain that is a copy of another chain of its complex (same sequence, RMSD of at
most 1 Å) keeps its own coordinates but holds no hash in the prefilter index. The table `C.icm` (JSON) lists every
complex, its first chain in the database, its residues, which chain each chain copies, and the identity of the
database it describes: a table whose database changed is refused.

**A search** (`icarus multimer QUERY C.icdb`, or a folder of complexes, whose database is built on first use and
kept in the cache; `QUERY` a complex or a database of complexes): one TSV row a hit (`-o FILE` or stdout), with the
two columns `candidate` and `prefilter`; each query's hits together, the best `tm1` first. A hit has the larger of
`tm1` and `tm2` (the TM-score by the smaller complex) at least `--min-tm` (0.5) and pairs at least `--min-chains`
(2) chains of the query (a query with fewer chains: all of them). Without `--groups` each hit is aligned as one
rigid body and the columns of the groups repeat it. By default, up to `--candidates` (3,000) prefilter candidates
are aligned best first, stopping after `--end-after` (150) candidates in a row without a hit; `--exhaustive` aligns
every complex in the database.
