# Reproducing the Manuscript Figures, Tables, Source Data and Benchmarks

This folder contains the scripts that run the **ICARUS2 2.21.0** benchmarks, verify anti-leakage tiers and E-value calibration, compute all paired statistical tests and multiplicity adjustments, draw every data figure (Figs. 1–6, Extended Data Figs. 1–10, and Supplementary Figs. 1–6 and 8; excluding live web-server screenshots in Supplementary Fig. 7), build every worksheet of `Supplementary_Tables.xlsx` and the full `Supplementary Tables 1–12` compendium, verify every plotted and tabulated value against its primary evaluation file, and generate the per-figure `SourceData_*.xlsx` workbooks.

## Requirements

- **ICARUS2 2.21.0** (`icarus` in `PATH`, or set `ICARUS_BIN=/path/to/icarus`)
- **Python 3.10+** with `numpy`, `scipy`, `pandas`, `matplotlib`, `Pillow`, and `openpyxl`
- **System utilities** (for the SCOPe40 benchmark scoring scripts): `bash`, `mawk` (or `awk`), `gzip`, `sort`
- **Optional** (only if compiling the standalone `tree_rerank.rs` reference implementation instead of using `icarus cluster --from-scores` and `icarus rerank`): `rustc` (Rust 2021 edition)
- **Optional** (only when re-rendering 3D molecular panels from scratch): open-source `PyMOL` (`pymol -cq ...`)

## Benchmark Archive and Precomputed Databases

- **Zenodo benchmark and evaluation archive** (DOI recorded in the manuscript *Data availability* section): frozen benchmark structure sets with structural annotations and SHA-256 checksums, specification of the pre-registered evaluation, raw outputs of all compared programs, anti-leakage and evaluation logs, tables of consensus metafolds, leave-out splits, and figure/table value tables.
- **Precomputed reference databases and searches** (~491 GiB across 437 files): hosted at **https://www.dsimb.inserm.fr/ICARUS2/downloads** (49 indexed and tree-clustered monomer databases covering `7,022,165` structures, `250,651` PDB biological assemblies, 140 precomputed search archives, 49 Protein Unit boundary tables, and 48 family alignment archives, with `SHA256SUMS`).

Point `ICARUS_BENCHMARK_ROOT` at the unpacked benchmark archive directory, `ICARUS_FIG_OUT` at the output directory for regenerated figures and `SourceData_*.xlsx` workbooks, and `ICARUS_TABLES_OUT` at the output directory for regenerated supplementary tables and paired statistics:

```bash
export ICARUS_BENCHMARK_ROOT=/path/to/icarus2_benchmarks_v221
export ICARUS_FIG_OUT=/tmp/icarus2_figures
export ICARUS_TABLES_OUT=/tmp/icarus2_tables
```

## Display-Item Mapping

### Main Figures (`Fig. 1` – `Fig. 6`)

| Display item | Script(s) | Optional 3D render helper | Output files (`$ICARUS_FIG_OUT/`) |
|---|---|---|---|
| **Fig. 1** — Overview across 22 benchmarks & ABL1/CRKL swapped domains | `paper/figures/fig1_overview.py` | `paper/figures/fig1_render_v221.py` | `fig1.{pdf,png}`, `fig1_values.tsv` |
| **Fig. 2** — Pairwise accuracy across classical, conformational & non-sequential sets | `paper/figures/fig2_pairwise.py` | `paper/figures/fig2_render_v221.py` | `fig2.{pdf,png}`, `fig2_values.tsv` |
| **Fig. 3** — Remote homology search sensitivity, symmetric family-tree gain & CPU speed | `paper/figures/fig3_search.py` | — | `fig3.{pdf,png}`, `fig3_values.tsv` |
| **Fig. 4** — Composition-conditioned E-value calibration & multi-node / GPU scaling | `paper/figures/fig4_stats_scale.py` | — | `fig4.{pdf,png}`, `fig4_values.tsv` |
| **Fig. 5** — Multiple structural alignment accuracy, kinase & GSH synthase examples | `paper/figures/fig5_msa.py`, `paper/figures/fig5_examples_data.py`, `paper/figures/fig5_examples.py` | `paper/figures/fig5_render_examples.py` | `fig5.{pdf,png}`, `fig5_values.tsv` |
| **Fig. 6** — Multimeric protein complex comparison & 3DComplex V7 search | `paper/figures/fig6_multimer.py` | `paper/figures/fig6_render_ccmk.py`, `paper/figures/fig6_render_fsmm.py`, `paper/figures/fig6_render_usalign.py` | `fig6.{pdf,png}`, `fig6_values.tsv` |

### Extended Data Figures (`Extended Data Fig. 1` – `Extended Data Fig. 10`)

| Display item | Script | Output files (`$ICARUS_FIG_OUT/`) |
|---|---|---|
| **Extended Data Fig. 1** — Pairwise accuracy across 14 methods on standard benchmarks | `paper/figures/ed1_standard.py` | `ed/ed1_standard.{pdf,png}`, `ed1_standard_values.tsv` |
| **Extended Data Fig. 2** — Eight challenging conformational, permuted & flexible pairs | `paper/figures/ed2_examples.py` | `ed/ed2_examples.{pdf,png}`, `ed2_examples_values.tsv` |
| **Extended Data Fig. 3** — Five giant single-chain protein pairs up to 4,534 residues | `paper/benchmarks/big_proteins/build_showcase_figure.py` (3D helper: `render_big_pymol.py`) | `ed_fig11.{pdf,png}`, `ed_fig11_values.tsv` |
| **Extended Data Fig. 4** — Held-out PDB domains of unseen folds (`PDB-test-5k`) | `paper/figures/ed_clean.py` | `ed/ed4_h2.{pdf,png}`, `ed/ed4-5_values_as_drawn.tsv` |
| **Extended Data Fig. 5** — Held-out AlphaFold domains/chains (`AF-dom-test-8k`, `AF-test-2k`) & Swiss-Prot | `paper/figures/ed_clean.py` | `ed/ed5_h1_swissprot.{pdf,png}`, `ed/ed4-5_values_as_drawn.tsv` |
| **Extended Data Fig. 6** — Post-2025 PDB domains (`PDB-2025`) | `paper/figures/ed_search.py` | `ed/ed7_new_pdb.{pdf,png}`, `ed/ed6-9_search_values_as_drawn.tsv` |
| **Extended Data Fig. 7** — Reranking of Foldseek candidates on 99,204 AlphaFold models | `paper/figures/ed_search.py` | `ed/ed9_alphafold.{pdf,png}`, `ed/ed6-9_search_values_as_drawn.tsv` |
| **Extended Data Fig. 8** — Homolog retention & prefiltering resources on Swiss-Prot | `paper/figures/ed10_index.py` | `ed10_prefilter_cost.{pdf,png}`, `ed10_prefilter_cost_values.tsv` |
| **Extended Data Fig. 9** — SCOPe40 benchmark under consensus metafolds | `paper/figures/ed_search.py` | `ed/ed6_scope40.{pdf,png}`, `ed/ed6-9_search_values_as_drawn.tsv` |
| **Extended Data Fig. 10** — Summary heatmap across 28 pairwise, repeat & search benchmarks | `paper/figures/fig7_summary.py` | `fig7.{pdf,png}`, `fig7_values.tsv` |

### Supplementary Figures (`Supplementary Fig. 1` – `Supplementary Fig. 8`)

| Display item | Script(s) | Output files (`$ICARUS_FIG_OUT/`) |
|---|---|---|
| **Supplementary Fig. 1** — Analogous repeat proteins across 1,189 RepeatsDB pairs | `paper/figures/ed3_repeats.py` | `ed/ed3_repeats.{pdf,png}`, `ed3_repeats_values.tsv` |
| **Supplementary Fig. 2** — `PDB-2025` 300-query subset including rigid & flexible FATCAT | `paper/figures/ed_search.py` | `ed/supp3_new_pdb_300.{pdf,png}` |
| **Supplementary Fig. 3** — Cost and sensitivity of the two-pass exhaustive search | `paper/figures/s4_two_pass.py` | `ed/s4_two_pass.{pdf,png}`, `ed/s4_values.tsv` |
| **Supplementary Fig. 4** — SCOPe40 with each structural group weighted equally | `paper/figures/ed_search.py` | `ed/supp1_scope40_weighted.{pdf,png}` |
| **Supplementary Fig. 5** — 250-query SCOP40 sample including slower flexible aligners | `paper/figures/ed_search.py` | `ed/ed8_scop40_sample.{pdf,png}` |
| **Supplementary Fig. 6** — 250-query SCOP40 sample with each structural group weighted equally | `paper/figures/ed_search.py` | `ed/supp2_scop40_sample_weighted.{pdf,png}` |
| **Supplementary Fig. 7** — Interactive workflows and biological annotations of the web server | *Excluded from offline reproduction (captures of the live web server at `https://www.dsimb.inserm.fr/ICARUS2`)* | — |
| **Supplementary Fig. 8** — Symmetric UPGMA family-tree reranking generality across six search benchmarks | `paper/figures/supp8_tree_generality.py` | `ed/supp8_tree_generality.{pdf,png}`, `ed/supp8_tree_generality_values.tsv` |

### Regenerating All Data Figures & Per-Figure Source Data Workbooks

```bash
# 1. Regenerate all 23 data figures (Figs. 1-6, Extended Data Figs. 1-10, Supplementary Figs. 1-6 and 8) and *_values.tsv tables
for s in fig1_overview.py fig2_pairwise.py fig3_search.py fig4_stats_scale.py \
         fig5_msa.py fig5_examples.py fig6_multimer.py ed1_standard.py ed2_examples.py \
         ed3_repeats.py ed_clean.py ed_search.py ed10_index.py fig7_summary.py \
         s4_two_pass.py supp8_tree_generality.py; do
  python3 "paper/figures/$s"
done
python3 paper/benchmarks/big_proteins/build_showcase_figure.py

# 2. Independently verify every value in *_values.tsv against primary benchmark files
python3 paper/figures/check_values.py

# 3. Build SourceData_Fig1..6.xlsx and SourceData_EDFig1..10.xlsx
python3 paper/figures/build_source_data_xlsx.py
```

### Regenerating All Supplementary Tables & Paired Statistical Analyses

| Output artifact | Script | Contents |
|---|---|---|
| `paired_pvalues_fdr.{tsv,json}` | `paper/tables/compute_paired_statistics.py` | All `1,762` two-sided paired statistical comparisons (`43` columns: paired Wilcoxon signed-rank `P`, paired sign-flip permutation `P`, fold-cluster permutation and cluster-bootstrap `P`, exact McNemar `P` for binary complex endpoints, and Benjamini–Hochberg FDR `q`-values and Holm–Bonferroni adjusted `P`-values within each benchmark family, table family, and globally across all `1,762` comparisons) |
| `Supplementary_Tables.xlsx` | `paper/tables/build_supplementary_tables.py` | Multi-page workbook with all 7 worksheets: `Supp_Table_1` (pairwise alignment across 12 sets + ordered HOMSTRAD), `Supp_Table_2` (RepeatsDB analogous repeats), `Supp_Table_3` (five giant single-chain protein pairs), `Supp_Table_4` (reused search benchmarks + Controls 1–3), `Supp_Table_5` (independent test datasets & Swiss-Prot 546k, pairwise and symmetric tree differences), `Supp_Table_7` (multiple alignment), and `Paired_Pvalues_FDR` (`1,762 × 43`) |
| `Supplementary_Tables_1-12.md` | `paper/tables/build_supplementary_tables.py` | Complete Markdown compendium of **Supplementary Tables 1–12** (including inline `Supplementary Tables 6, 8, 9, 10, 11, 12`) plus the `Supplementary Note 2` mathematical symbol table, `Supplementary Note 5` 34-feature definitions and 5-fold leak-free CV ablation table, and `Supplementary Note 9` MSA constants table |

```bash
# 1. Compute all 1,762 paired statistical tests and multiplicity adjustments
python3 paper/tables/compute_paired_statistics.py

# 2. Build Supplementary_Tables.xlsx and Supplementary_Tables_1-12.md
python3 paper/tables/build_supplementary_tables.py

# 3. Verify workbook structure, 1,762 x 43 parity, BH/Holm invariants, and table completeness
python3 paper/tables/verify_tables.py
```

## Benchmark Suites (`Supplementary Tables 1–12`)

- `paper/benchmarks/run_icarus_v221.sh` and `paper/benchmarks/recompute_exhaustive_v221.sh`: build format-3 `.icdb` databases, `.icx` indexes and `.ict` family trees with `icarus 2.21.0`, run strictly one-way (`--fast`, default, default + tree) and all-pairs (`--exhaustive`, `--exhaustive` + tree) searches on SCOPe40, `PDB-test-5k` (`h2`), `AF-dom-test-8k` (`h1_domains`), `AF-test-2k` (`h1_chains`), and Swiss-Prot (`546,223` models), and score SCOPe40 under both consensus metafolds and strict SCOP folds.
- `paper/benchmarks/run_fair_competitors.sh`: run native Foldseek (`--mask-bfactor-threshold 70`, `.pdb` symlinks preserving dotted SCOPe40 IDs) and un-starved LoL-align (`--alignment-type 3 -s 9.5 -e inf`, with `--max-seqs 4000` primary and `--max-seqs 2000` candidate-cap sensitivity check on Swiss-Prot, and `--max-seqs 2000` on `AF-dom-test-8k` and `AF-test-2k`) baselines, followed by sequence and 3D anti-leakage verification.
- `paper/benchmarks/purge_leakage.py` and `paper/benchmarks/score_v221.py`: screen all test sets against every training and tuning pool (exact ID, MMseqs2 `-s 7.5`, Foldseek TM-align 3D search, and CATH/SCOP/ECOD fold keys) and score all four anti-leakage tiers (`tier0_full` through `tier3_unseen_tm50`) with 2,000-draw paired bootstrap confidence intervals (`Supplementary Tables 4, 5, 8`).
- `paper/benchmarks/leaveout_tree/`: rebuild reduced databases, indexes, and `.ict` trees from scratch **without** held-out queries (`make_draws.py`, `run_leaveout.sh`, `derive_exhaustive.py`, `compare_exhaustive.py`, `score_leaveout.py`, `external_check.py`, `md_tables.py`) to evaluate out-of-tree query placement (`Supplementary Table 11`).
- `paper/benchmarks/tree_generality/`: build and evaluate symmetric UPGMA family trees across ICARUS2 and competing aligners (`tree_rerank.rs`, `bench_h_and_partA.py`, `run_scope40_lol_missing.py`, `bench_scope40.py`, `bench_swissprot_xtree.py`) across `PDB-test-5k`, `AF-dom-test-8k`, `AF-test-2k`, `PDB-2025`, full 11,211-domain `SCOPe40` (in-tree and external leave-out), and `Swiss-Prot` 546k cross-tree transfer (`Fig. 3d`, `Supplementary Fig. 8`, `Supplementary Tables 4, 5, 11`).
- `paper/benchmarks/controls/`: run the strictly disjoint AlphaFold test-subset control excluding the 100,000-model unlabelled tuning pool and 200 tuning queries (`eval_disjoint_alphafold.py`; `Supplementary Table 4, Control 1`) and the five-fold leak-free 34-feature group ablation of the homology classifier (`eval_feature_ablations.py`; `Supplementary Note 5`).
- `paper/benchmarks/eval_evalue_v221.py` and `paper/benchmarks/apply_tree_and_evalue.py`: evaluate bounded-scale composition-conditioned E-value calibration across locked pairwise and Swiss-Prot search arms (`Supplementary Table 6`).
- `paper/benchmarks/big_proteins/`: download, probe, benchmark (1-core CPU time, peak RSS, unified `icarus score` TM-scores across 13 methods, including C++ FATCAT 2.0), and render the five giant single-chain protein pairs (`prepare_and_probe.py`, `run_big_benchmark.py`, `render_big_pymol.py`, `build_showcase_figure.py`; `Extended Data Fig. 3` and `Supplementary Table 3`).
- `paper/benchmarks/helpers/`: bundled scoring utilities (`curves.py`, `weights.py`, `make_metafold_map.py`, `lol_scope40_meta.sh`, `final_score.py`, `score.py`, and the metafold-extended SCOPe40 AWK scorers `bench_meta.noselfhit.awk` and `bench_meta.fdr.dense2.awk` adapted from `github.com/soedinglab/LoLalign-analysis` under GPL-3.0).
