#!/usr/bin/env bash
# Fair, native competitor benchmarks + blameless anti-leakage verification for ICARUS v2.21.0:
#   1. (2.5) Foldseek on SCOPe40 with .pdb symlinks (fixing 51 dotted-ID truncations)
#   2. (2.4 + 2.3) H1 chains: native Foldseek --mask-bfactor-threshold 70 + fair LoL-align (-e inf, --max-seqs 2000)
#   3. (2.4 + 2.3) H1 domains: native Foldseek --mask-bfactor-threshold 70 + fair LoL-align (-e inf, --max-seqs 2000)
#   4. (2.6) Blameless Sequence + 3D Structural Anti-Leakage Verification on H2, H1-domains, H1-chains
#   5. (2.4 + 2.3) Swiss-Prot 546k: native Foldseek --mask-bfactor-threshold 70 + fair LoL-align (-e inf, --max-seqs 4000 primary & --max-seqs 2000 reference)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${ICARUS_BENCHMARK_ROOT:-$(cd "$HERE/../.." && pwd)}
FS=${FOLDSEEK_BIN:-$(command -v foldseek || echo "$R/data/tools/foldseek")}
HELPERS=$HERE/helpers
OUT=$R/data/v221_bench/comp
T=${THREADS:-16}
mkdir -p "$OUT"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/driver.log"; }

# ------------------------------------------------------------------ 1. SCOPe40 Foldseek (.pdb symlinks)
if [ ! -e "$OUT/scope40_foldseek/DONE" ]; then
  log "START 1: SCOPe40 Foldseek with .pdb symlinks (threads=$T)"
  D="$OUT/scope40_foldseek"
  W=/tmp/v221_s40_fs_$$
  mkdir -p "$D" "$W/q" "$W/t"
  trap 'rm -rf "$W"' EXIT
  P=$R/data/scop40/pdb
  while read -r q; do [ -n "$q" ] && ln -sf "$P/$q" "$W/q/$q.pdb"; done < "$R/data/lolalign/scope40/queries.txt"
  for f in "$P"/*; do b=$(basename "$f"); ln -sf "$f" "$W/t/$b.pdb"; done
  "$FS" createdb "$W/q" "$W/qdb" --threads "$T" -v 1
  "$FS" createdb "$W/t" "$W/tdb" --threads "$T" -v 1
  # Verify dotted IDs survived intact
  ndot=$(grep -c '\.' "$W/tdb.lookup" || true)
  log "SCOPe40 tdb entries: $(wc -l < "$W/tdb.lookup"), dotted names preserved: $ndot"
  "$FS" search "$W/qdb" "$W/tdb" "$W/aln_def" "$W/tmp_def" --threads "$T" -v 1
  "$FS" convertalis "$W/qdb" "$W/tdb" "$W/aln_def" "$D/foldseek.default.m8" --threads "$T" -v 1
  "$FS" search "$W/qdb" "$W/tdb" "$W/aln_exh" "$W/tmp_exh" --exhaustive-search 1 -e inf --threads "$T" -v 1
  "$FS" convertalis "$W/qdb" "$W/tdb" "$W/aln_exh" "$D/foldseek.exhaustive.m8" --threads "$T" -v 1
  rm -rf "$W"
  trap - EXIT
  # Score with lol_scope40_meta.sh
  mkdir -p "$D/eval"
  cp "$R/data/remote_homology/eval_271/scope40_meta/metafold_of_fold.tsv" "$D/eval/metafold_of_fold.tsv"
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" foldseek "$D/foldseek.default.m8" 11 -1
  OUT="$D/eval" WEIGHTED=1 bash "$HELPERS/lol_scope40_meta.sh" foldseek_exhaustive "$D/foldseek.exhaustive.m8" 11 -1
  touch "$D/DONE"
  log "DONE 1: SCOPe40 Foldseek"
fi

run_h1_set() {
  local SET=$1
  local MD=$2
  local D="$OUT/$SET"
  [ -e "$D/DONE" ] && return 0
  log "START H1 $SET (native --mask-bfactor-threshold 70, fair LoL-align -e inf --max-seqs 2000, MD=$MD)"
  local W=/tmp/v221_${SET}_$$
  mkdir -p "$D" "$W"
  trap 'rm -rf "$W"' EXIT
  local SRC="$R/data/evalue/probtest/structs/$SET"
  "$FS" createdb "$SRC" "$W/db" --mask-bfactor-threshold 70 --threads "$T" -v 1
  log "$SET db entries: $(wc -l < "$W/db.index")"
  # Foldseek default
  "$FS" search "$W/db" "$W/db" "$W/aln_def" "$W/tmp_def" --threads "$T" -v 1
  "$FS" convertalis "$W/db" "$W/db" "$W/aln_def" "$W/foldseek.default.m8" --threads "$T" -v 1
  gzip -c "$W/foldseek.default.m8" > "$D/foldseek.default.m8.gz.part" && mv "$D/foldseek.default.m8.gz.part" "$D/foldseek.default.m8.gz"
  rm -rf "$W/tmp_def" "$W/aln_def"* "$W/foldseek.default.m8"
  # Foldseek exhaustive
  "$FS" search "$W/db" "$W/db" "$W/aln_exh" "$W/tmp_exh" --exhaustive-search 1 -e inf --threads "$T" -v 1
  "$FS" convertalis "$W/db" "$W/db" "$W/aln_exh" "$W/foldseek.exhaustive.m8" --threads "$T" -v 1
  gzip -c "$W/foldseek.exhaustive.m8" > "$D/foldseek.exhaustive.m8.gz.part" && mv "$D/foldseek.exhaustive.m8.gz.part" "$D/foldseek.exhaustive.m8.gz"
  rm -rf "$W/tmp_exh" "$W/aln_exh"* "$W/foldseek.exhaustive.m8"
  # Fair LoL-align: native --alignment-type 3 -s 9.5 -e inf --max-seqs 2000 (NO -e 10 candidate starvation!)
  "$FS" search "$W/db" "$W/db" "$W/aln_lol" "$W/tmp_lol" \
    --alignment-type 3 -s 9.5 -e inf --max-seqs 2000 --lolalign-multidomain "$MD" -a --threads "$T" -v 1
  "$FS" convertalis "$W/db" "$W/db" "$W/aln_lol" "$W/lol.m8" --threads "$T" -v 1 \
    --format-output query,target,evalue,prob,bits,alntmscore,qtmscore,ttmscore,lddt,rmsd,alnlen,fident,qlen,tlen
  { printf 'query\ttarget\tlolscore\tprob\talntmscore\tqtmscore\tttmscore\tlddt\trmsd\talnlen\tfident\tqlen\ttlen\n'
    cut -f1-4,6- "$W/lol.m8"; } | gzip -c > "$D/lolalign.tsv.gz.part"
  mv "$D/lolalign.tsv.gz.part" "$D/lolalign.tsv.gz"
  log "$SET fair LoL-align rows: $(wc -l < "$W/lol.m8")"
  rm -rf "$W"
  trap - EXIT
  touch "$D/DONE"
  log "DONE H1 $SET"
}

# ------------------------------------------------------------------ 2 & 3. H1 chains & H1 domains
run_h1_set h1_chains 1
run_h1_set h1_domains 0

# ------------------------------------------------------------------ 4. Blameless Sequence + 3D Leakage Purge
if [ ! -e "$R/data/v221_bench/purge/summary.json" ]; then
  log "START 4: Blameless Sequence + 3D Structural Anti-Leakage Verification (threads=$T)"
  python3 "$HERE/purge_leakage.py" -t "$T"
  log "DONE 4: Anti-leakage verification complete"
fi

# ------------------------------------------------------------------ 5. Swiss-Prot 546k native Foldseek + fair LoL-align
if [ ! -e "$OUT/swissprot/DONE" ]; then
  log "START 5: Swiss-Prot 546k native Foldseek --mask-bfactor-threshold 70 + fair LoL-align (threads=$T)"
  D="$OUT/swissprot"
  W=/tmp/v221_sp_$$
  mkdir -p "$D" "$W"
  trap 'rm -rf "$W"' EXIT
  QLIST=$R/data/report_2026-11/runs/comp/work/swissprot/queries.list
  TLIST=$R/data/report_2026-11/runs/comp/work/swissprot/targets.list
  ln -sf "$QLIST" "$W/queries.tsv"
  ln -sf "$TLIST" "$W/targets.tsv"
  "$FS" createdb "$W/queries.tsv" "$W/qdb" --mask-bfactor-threshold 70 --threads "$T" -v 1
  "$FS" createdb "$W/targets.tsv" "$W/tdb" --mask-bfactor-threshold 70 --threads "$T" -v 1
  log "Swiss-Prot qdb=$(wc -l < "$W/qdb.index") tdb=$(wc -l < "$W/tdb.index")"
  # Foldseek standard (-s 9.5 -e 10 --max-seqs 2000)
  "$FS" search "$W/qdb" "$W/tdb" "$W/aln_fs" "$W/tmp_fs" -s 9.5 -e 10 --max-seqs 2000 -a --threads "$T" -v 1
  COLS_FS=query,target,evalue,bits,prob,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,alntmscore,qtmscore,ttmscore,lddt
  "$FS" convertalis "$W/qdb" "$W/tdb" "$W/aln_fs" "$W/foldseek.m8" --format-output "$COLS_FS" --threads "$T" -v 1
  gzip -c "$W/foldseek.m8" > "$D/foldseek.m8.gz.part" && mv "$D/foldseek.m8.gz.part" "$D/foldseek.m8.gz"
  log "Swiss-Prot Foldseek rows: $(wc -l < "$W/foldseek.m8")"
  rm -rf "$W/tmp_fs" "$W/aln_fs"* "$W/foldseek.m8"
  # Fair LoL-align primary (-s 9.5 -e inf --max-seqs 4000 --alignment-type 3 --lolalign-multidomain 1)
  "$FS" search "$W/qdb" "$W/tdb" "$W/aln_lol4k" "$W/tmp_lol4k" \
    --alignment-type 3 -s 9.5 -e inf --max-seqs 4000 --lolalign-multidomain 1 -a --threads "$T" -v 1
  "$FS" convertalis "$W/qdb" "$W/tdb" "$W/aln_lol4k" "$W/lol4k.m8" --threads "$T" -v 1 \
    --format-output query,target,evalue,prob,bits,alntmscore,qtmscore,ttmscore,lddt,rmsd,alnlen,fident,qlen,tlen
  { printf 'query\ttarget\tlolscore\tprob\talntmscore\tqtmscore\tttmscore\tlddt\trmsd\talnlen\tfident\tqlen\ttlen\n'
    cut -f1-4,6- "$W/lol4k.m8"; } | gzip -c > "$D/lolalign_max4000.tsv.gz.part"
  mv "$D/lolalign_max4000.tsv.gz.part" "$D/lolalign_max4000.tsv.gz"
  cp -f "$D/lolalign_max4000.tsv.gz" "$D/lolalign.tsv.gz"
  log "Swiss-Prot fair LoL-align (--max-seqs 4000, primary) rows: $(wc -l < "$W/lol4k.m8")"
  rm -rf "$W/tmp_lol4k" "$W/aln_lol4k"* "$W/lol4k.m8"
  # Fair LoL-align reference cap (-s 9.5 -e inf --max-seqs 2000 --alignment-type 3 --lolalign-multidomain 1)
  "$FS" search "$W/qdb" "$W/tdb" "$W/aln_lol2k" "$W/tmp_lol2k" \
    --alignment-type 3 -s 9.5 -e inf --max-seqs 2000 --lolalign-multidomain 1 -a --threads "$T" -v 1
  "$FS" convertalis "$W/qdb" "$W/tdb" "$W/aln_lol2k" "$W/lol2k.m8" --threads "$T" -v 1 \
    --format-output query,target,evalue,prob,bits,alntmscore,qtmscore,ttmscore,lddt,rmsd,alnlen,fident,qlen,tlen
  { printf 'query\ttarget\tlolscore\tprob\talntmscore\tqtmscore\tttmscore\tlddt\trmsd\talnlen\tfident\tqlen\ttlen\n'
    cut -f1-4,6- "$W/lol2k.m8"; } | gzip -c > "$D/lolalign_max2000.tsv.gz.part"
  mv "$D/lolalign_max2000.tsv.gz.part" "$D/lolalign_max2000.tsv.gz"
  log "Swiss-Prot fair LoL-align (--max-seqs 2000, reference) rows: $(wc -l < "$W/lol2k.m8")"
  rm -rf "$W"
  trap - EXIT
  touch "$D/DONE"
  log "DONE 5: Swiss-Prot native Foldseek + fair LoL-align"
fi

log "ALL FAIR COMPETITOR BENCHMARKS + PURGE DONE"
