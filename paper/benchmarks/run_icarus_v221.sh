#!/usr/bin/env bash
# Fair, leakage-transparent ICARUS v2.21.0 benchmark suite:
#   - H2, H1-domains, H1-chains: rebuilt DB/index/tree with v2.21.0; strictly ONE-WAY queries
#     (q1/q2 halves != db.icdb so same==false, zero cross-query mirroring!) for default, --fast,
#     and default+tree; plus --exhaustive and --exhaustive+tree.
#   - SCOPe40: rebuilt DB/index/tree with v2.21.0; default, --fast, --exhaustive, + tree; scored
#     with lol_scope40_meta.sh.
#   - Swiss-Prot 546k (99 queries): rebuilt v2.21.0 index on 546,223 targets; default, --fast,
#     default+tree, and --exhaustive (on the 99,204 labelled targets).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${ICARUS_BENCHMARK_ROOT:-$(cd "$HERE/../.." && pwd)}
BIN=${ICARUS_BIN:-icarus}
HELPERS=$HERE/helpers
OUT=$R/data/v221_bench/icarus
T=${THREADS:-32}
mkdir -p "$OUT"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/driver.log"; }

concat_tsv() {
  local out=$1; shift
  head -n 1 "$1" > "$out.part"
  for f in "$@"; do tail -n +2 "$f" >> "$out.part"; done
  mv "$out.part" "$out"
}

run_h_set() {
  local SET=$1
  local MASK_FLAG=$2   # "" or "--min-plddt 70"
  local D="$OUT/$SET"
  [ -e "$D/DONE" ] && { log "SKIP $SET (already done)"; return 0; }
  log "START $SET (threads=$T, mask='$MASK_FLAG')"
  mkdir -p "$D"
  local SRC="$R/data/evalue/probtest/structs/$SET"
  find "$SRC" -maxdepth 1 \( -type f -o -type l \) | sort > "$D/all.list"
  local n=$(wc -l < "$D/all.list")
  local half=$(( (n + 1) / 2 ))
  head -n "$half" "$D/all.list" > "$D/q1.list"
  tail -n +$(( half + 1 )) "$D/all.list" > "$D/q2.list"
  log "$SET: $n files (q1=$(wc -l < "$D/q1.list"), q2=$(wc -l < "$D/q2.list"))"

  [ -e "$D/db.icdb" ] || "$BIN" createdb "$D/all.list" "$D/db.icdb" $MASK_FLAG -t "$T" -q
  [ -e "$D/q1.icdb" ] || "$BIN" createdb "$D/q1.list" "$D/q1.icdb" $MASK_FLAG -t "$T" -q
  [ -e "$D/q2.icdb" ] || "$BIN" createdb "$D/q2.list" "$D/q2.icdb" $MASK_FLAG -t "$T" -q
  [ -e "$D/db.icx" ]  || "$BIN" index "$D/db.icdb" -t "$T" -q

  # Build v2.21.0 tree (monotone UPGMA + floor cap + DbId) first so default_tree.tsv gives both prob_logodds and tree in one pass
  if [ ! -e "$D/db.ict" ]; then
    "$BIN" cluster "$D/db.icdb" -t "$T" -q
    log "$SET cluster built db.ict"
  fi
  # Strictly one-way default (+ tree) and --fast (q1/q2 have distinct DbId from db.icdb -> same=false)
  if [ ! -e "$D/default_tree.tsv" ]; then
    "$BIN" search "$D/q1.icdb" "$D/db.icdb" -o "$D/default_tree.q1.tsv" -t "$T" --top 0 --mode global -q
    "$BIN" search "$D/q2.icdb" "$D/db.icdb" -o "$D/default_tree.q2.tsv" -t "$T" --top 0 --mode global -q
    concat_tsv "$D/default_tree.tsv" "$D/default_tree.q1.tsv" "$D/default_tree.q2.tsv"
    rm -f "$D/default_tree.q1.tsv" "$D/default_tree.q2.tsv" "$D/default_tree.q1.tsv".* "$D/default_tree.q2.tsv".*
    ln -sf default_tree.tsv "$D/default.tsv"
    log "$SET default_tree.tsv rows: $(( $(wc -l < "$D/default_tree.tsv") - 1 ))"
  fi
  if [ ! -e "$D/fast.tsv" ]; then
    "$BIN" search "$D/q1.icdb" "$D/db.icdb" --fast -o "$D/fast.q1.tsv" -t "$T" --no-tree --top 0 --mode global -q
    "$BIN" search "$D/q2.icdb" "$D/db.icdb" --fast -o "$D/fast.q2.tsv" -t "$T" --no-tree --top 0 --mode global -q
    concat_tsv "$D/fast.tsv" "$D/fast.q1.tsv" "$D/fast.q2.tsv"
    rm -f "$D/fast.q1.tsv" "$D/fast.q2.tsv" "$D/fast.q1.tsv".* "$D/fast.q2.tsv".*
    log "$SET fast.tsv rows: $(( $(wc -l < "$D/fast.tsv") - 1 ))"
  fi

  # Exhaustive (+ tree): all N*(N-1)/2 unordered pairs; column `tree` is added automatically alongside prob_logodds & evalue
  if [ ! -e "$D/exhaustive_tree.tsv" ]; then
    "$BIN" search "$D/db.icdb" "$D/db.icdb" --exhaustive -o "$D/exhaustive_tree.tsv" -t "$T" --top 0 --mode global \
      --columns query,target,tm_rigid_max,tm_conn,evalue,evalue_conn,prob,prob_logodds -q
    ln -sf exhaustive_tree.tsv "$D/exhaustive.tsv"
    log "$SET exhaustive_tree.tsv rows: $(( $(wc -l < "$D/exhaustive_tree.tsv") - 1 ))"
  fi

  touch "$D/DONE"
  log "DONE $SET"
}

# ------------------------------------------------------------------ 1. SCOPe40
if [ ! -e "$OUT/scope40/DONE" ]; then
  D="$OUT/scope40"
  mkdir -p "$D" "$D/eval"
  log "START scope40 (threads=$T)"
  P=$R/data/scop40/pdb
  find "$P" -maxdepth 1 -type f | sort > "$D/all.list"
  awk -v P="$P" '{print P "/" $1}' "$R/data/lolalign/scope40/queries.txt" > "$D/q.list"
  [ -e "$D/db.icdb" ] || "$BIN" createdb "$D/all.list" "$D/db.icdb" -t "$T" -q
  [ -e "$D/q.icdb" ]  || "$BIN" createdb "$D/q.list" "$D/q.icdb" -t "$T" -q
  [ -e "$D/db.icx" ]  || "$BIN" index "$D/db.icdb" -t "$T" -q
  [ -e "$D/db.ict" ]  || "$BIN" cluster "$D/db.icdb" -t "$T" -q
  [ -e "$D/fast.tsv" ]         || "$BIN" search "$D/q.icdb" "$D/db.icdb" --fast -o "$D/fast.tsv" -t "$T" --no-tree --top 0 --mode global -q
  [ -e "$D/default_tree.tsv" ] || "$BIN" search "$D/q.icdb" "$D/db.icdb" -o "$D/default_tree.tsv" -t "$T" --top 0 --mode global -q
  [ -e "$D/exhaustive_tree.tsv" ] || "$BIN" search "$D/q.icdb" "$D/db.icdb" --exhaustive -o "$D/exhaustive_tree.tsv" -t "$T" --top 0 --mode global \
    --columns query,target,evalue,evalue_conn,prob,prob_logodds -q

  # Score all SCOPe40 variants with lol_scope40_meta.sh using canonical merged beta-propeller metafold map
  METAFOLDS="$R/data/METAFOLDS_CATH_SCOP_MERGED_scop_repr.propellers.txt" python3 "$HELPERS/make_metafold_map.py" "$D/eval/metafold_of_fold.tsv"
  # Find exact 1-based column indices dynamically from headers
  col_idx() { head -n 1 "$1" | tr '\t' '\n' | awk -v c="$2" '$0==c{print NR; exit}'; }
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_fast "$D/fast.tsv" "$(col_idx "$D/fast.tsv" prob_logodds)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_default "$D/default_tree.tsv" "$(col_idx "$D/default_tree.tsv" prob_logodds)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_default_tree "$D/default_tree.tsv" "$(col_idx "$D/default_tree.tsv" tree)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" prob_logodds)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive_tree "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" tree)" 1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" icarus_evalue "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" evalue)" -1
  # Also strict SCOP fold rule (empty metafold map)
  mkdir -p "$D/eval_strict"
  : > "$D/eval_strict/metafold_of_fold.tsv"
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_fast "$D/fast.tsv" "$(col_idx "$D/fast.tsv" prob_logodds)" 1
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_default "$D/default_tree.tsv" "$(col_idx "$D/default_tree.tsv" prob_logodds)" 1
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_default_tree "$D/default_tree.tsv" "$(col_idx "$D/default_tree.tsv" tree)" 1
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" prob_logodds)" 1
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_exhaustive_tree "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" tree)" 1
  OUT="$D/eval_strict" bash "$HELPERS/lol_scope40_meta.sh" icarus_evalue "$D/exhaustive_tree.tsv" "$(col_idx "$D/exhaustive_tree.tsv" evalue)" -1
  touch "$D/DONE"
  log "DONE scope40"
fi

# ------------------------------------------------------------------ 2-4. H1 chains, H2, H1 domains
run_h_set h1_chains "--min-plddt 70"
run_h_set h2 ""
run_h_set h1_domains "--min-plddt 70"

# ------------------------------------------------------------------ 5. Swiss-Prot 546k (99 queries)
if [ ! -e "$OUT/swissprot/DONE" ]; then
  D="$OUT/swissprot"
  mkdir -p "$D"
  log "START swissprot 546k (threads=$T)"
  QLIST=$R/data/report_2026-11/runs/comp/work/swissprot/queries.list
  TLIST=$R/data/report_2026-11/runs/comp/work/swissprot/targets.list
  T99LIST=$R/data/report_2026-11/runs/swissprot_full/targets.list
  [ -e "$D/q.icdb" ]      || "$BIN" createdb "$QLIST" "$D/q.icdb" --min-plddt 70 -t "$T" -q
  [ -e "$D/db.icdb" ]     || "$BIN" createdb "$TLIST" "$D/db.icdb" --min-plddt 70 -t "$T" -q
  [ -e "$D/db.icx" ]      || "$BIN" index "$D/db.icdb" -t "$T" -q
  [ -e "$D/fast.tsv" ]    || "$BIN" search "$D/q.icdb" "$D/db.icdb" --fast -o "$D/fast.tsv" -t "$T" --no-tree --top 0 --mode global -q
  [ -e "$D/default.tsv" ] || "$BIN" search "$D/q.icdb" "$D/db.icdb" -o "$D/default.tsv" -t "$T" --no-tree --top 0 --mode global -q
  # Exhaustive on the 99,204 labelled targets (fresh v2.21.0 format-3 DB, only targets read by the Swiss-Prot scorer)
  [ -e "$D/targets99k.icdb" ] || "$BIN" createdb "$T99LIST" "$D/targets99k.icdb" --min-plddt 70 -t "$T" -q
  if [ ! -e "$D/exhaustive.tsv" ]; then
    "$BIN" search "$D/q.icdb" "$D/targets99k.icdb" --exhaustive \
      -o "$D/exhaustive.tsv" -t "$T" --no-tree --top 0 --mode global \
      --columns query,target,evalue,evalue_conn,prob,prob_logodds -q
  fi
  touch "$D/DONE"
  log "DONE swissprot 546k"
fi

log "ALL ICARUS v2.21.0 BENCHMARKS DONE"
