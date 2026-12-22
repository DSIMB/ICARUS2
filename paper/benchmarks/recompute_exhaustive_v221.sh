#!/usr/bin/env bash
# Fresh, 100% genuine ICARUS v2.21.0 --exhaustive recomputation for all 4 datasets
# that previously used shortcut/symlinked pre-v2.21 exhaustive TSVs:
#   1. H2 (5,544 PDB domains)
#   2. H1 domains (8,000 AlphaFold domains, --min-plddt 70)
#   3. SCOPe40 (3,566 queries x 11,211 targets) + eval & eval_strict rescoring
#   4. Swiss-Prot (99 queries x 99,204 labelled targets, --db-size 546223)
# (H1 chains was already freshly run with v2.21.0 and verified 0.00% mismatch.)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${ICARUS_BENCHMARK_ROOT:-$(cd "$HERE/../.." && pwd)}
BIN=${ICARUS_BIN:-icarus}
HELPERS=$HERE/helpers
OUT=$R/data/v221_bench/icarus
T=${THREADS:-36}
LOG=$OUT/recompute_exhaustive_v221.log

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
col_idx() { head -n 1 "$1" | tr '\t' '\n' | awk -v c="$2" '$0==c{print NR; exit}'; }

log "=== START fresh v2.21.0 --exhaustive recomputation (threads=$T, bin=$("$BIN" --version)) ==="

# 1. H2 (5,544 PDB domains, 15.37M unordered pairs)
D="$OUT/h2"
if [ ! -e "$D/EXHAUSTIVE_V221_FRESH" ]; then
  log "START h2 --exhaustive"
  rm -f "$D/exhaustive_tree.fresh.tsv" "$D/exhaustive_tree.fresh.tsv".*
  "$BIN" search "$D/db.icdb" "$D/db.icdb" --exhaustive \
    -o "$D/exhaustive_tree.fresh.tsv" -t "$T" --top 0 --mode global \
    --columns query,target,tm_rigid_max,tm_conn,evalue,evalue_conn,prob,prob_logodds -q
  mv -f "$D/exhaustive_tree.fresh.tsv" "$D/exhaustive_tree.tsv"
  [ -e "$D/exhaustive_tree.fresh.tsv.meta.json" ] && mv -f "$D/exhaustive_tree.fresh.tsv.meta.json" "$D/exhaustive_tree.tsv.meta.json"
  rm -f "$D/exhaustive_tree.fresh.tsv.lock"
  ln -sf exhaustive_tree.tsv "$D/exhaustive.tsv"
  touch "$D/EXHAUSTIVE_V221_FRESH"
  log "DONE h2 --exhaustive (rows=$(( $(wc -l < "$D/exhaustive_tree.tsv") - 1 )))"
fi

# 2. H1 domains (8,000 AlphaFold domains, 32.00M unordered pairs)
D="$OUT/h1_domains"
if [ ! -e "$D/EXHAUSTIVE_V221_FRESH" ]; then
  log "START h1_domains --exhaustive"
  rm -f "$D/exhaustive_tree.fresh.tsv" "$D/exhaustive_tree.fresh.tsv".*
  "$BIN" search "$D/db.icdb" "$D/db.icdb" --exhaustive \
    -o "$D/exhaustive_tree.fresh.tsv" -t "$T" --top 0 --mode global \
    --columns query,target,tm_rigid_max,tm_conn,evalue,evalue_conn,prob,prob_logodds -q
  mv -f "$D/exhaustive_tree.fresh.tsv" "$D/exhaustive_tree.tsv"
  [ -e "$D/exhaustive_tree.fresh.tsv.meta.json" ] && mv -f "$D/exhaustive_tree.fresh.tsv.meta.json" "$D/exhaustive_tree.tsv.meta.json"
  rm -f "$D/exhaustive_tree.fresh.tsv.lock"
  ln -sf exhaustive_tree.tsv "$D/exhaustive.tsv"
  touch "$D/EXHAUSTIVE_V221_FRESH"
  log "DONE h1_domains --exhaustive (rows=$(( $(wc -l < "$D/exhaustive_tree.tsv") - 1 )))"
fi

# 3. Swiss-Prot (99 queries x 99,204 labelled targets, --db-size 546223)
D="$OUT/swissprot"
if [ ! -e "$D/EXHAUSTIVE_V221_FRESH" ]; then
  log "START swissprot --exhaustive"
  rm -f "$D/exhaustive.fresh.tsv" "$D/exhaustive.fresh.tsv".*
  "$BIN" search "$D/q.icdb" "$D/targets99k.icdb" --exhaustive --db-size 546223 \
    -o "$D/exhaustive.fresh.tsv" -t "$T" --no-tree --top 0 --mode global \
    --columns query,target,evalue,evalue_conn,prob,prob_logodds -q
  rm -f "$D/exhaustive.tsv"
  mv -f "$D/exhaustive.fresh.tsv" "$D/exhaustive.tsv"
  [ -e "$D/exhaustive.fresh.tsv.meta.json" ] && mv -f "$D/exhaustive.fresh.tsv.meta.json" "$D/exhaustive.tsv.meta.json"
  rm -f "$D/exhaustive.fresh.tsv.lock"
  touch "$D/EXHAUSTIVE_V221_FRESH"
  log "DONE swissprot --exhaustive (rows=$(( $(wc -l < "$D/exhaustive.tsv") - 1 )))"
fi

# 4. SCOPe40 (3,566 queries x 11,211 targets = 39.98M pairs) + rescore eval & eval_strict
D="$OUT/scope40"
if [ ! -e "$D/EXHAUSTIVE_V221_FRESH" ]; then
  log "START scope40 --exhaustive"
  rm -f "$D/exhaustive_tree.fresh.tsv" "$D/exhaustive_tree.fresh.tsv".*
  "$BIN" search "$D/q.icdb" "$D/db.icdb" --exhaustive \
    -o "$D/exhaustive_tree.fresh.tsv" -t "$T" --top 0 --mode global \
    --columns query,target,evalue,evalue_conn,prob,prob_logodds -q
  mv -f "$D/exhaustive_tree.fresh.tsv" "$D/exhaustive_tree.tsv"
  [ -e "$D/exhaustive_tree.fresh.tsv.meta.json" ] && mv -f "$D/exhaustive_tree.fresh.tsv.meta.json" "$D/exhaustive_tree.tsv.meta.json"
  rm -f "$D/exhaustive_tree.fresh.tsv.lock"
  log "DONE scope40 --exhaustive (rows=$(( $(wc -l < "$D/exhaustive_tree.tsv") - 1 )))"

  log "START scope40 rescoring (eval + eval_strict)"
  METAFOLDS="$R/data/METAFOLDS_CATH_SCOP_MERGED_scop_repr.propellers.txt" \
    python3 "$HELPERS/make_metafold_map.py" "$D/eval/metafold_of_fold.tsv"
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" prob_logodds)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive_tree "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" tree)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_evalue "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" evalue)" -1
  mkdir -p "$D/eval_strict"
  : > "$D/eval_strict/metafold_of_fold.tsv"
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" prob_logodds)" 1
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive_tree "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" tree)" 1
  touch "$D/EXHAUSTIVE_V221_FRESH"
  log "DONE scope40 rescoring"
fi

log "=== ALL 4 FRESH v2.21.0 --exhaustive RUNS COMPLETE ==="
