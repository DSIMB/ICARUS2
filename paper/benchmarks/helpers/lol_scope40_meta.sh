#!/bin/bash
# lol_scope40.sh with the METAFOLD level (Ghouzam et al., Bioinformatics 31:3782, 2015, 2.6; fold -> metafold map written by
# make_metafold_map.py into $O/metafold_of_fold.tsv): a wrong hit is a domain of another metafold, and the awk scripts are
# bench_meta.*.awk (the authors' with that change and a metafold level). Output: data/remote_homology/eval/scope40_meta/.
# EXCL=file: pairs `query<TAB>target` (query * = every query) scored as if the program had never reported them (counterfactuals).
# Order of equal scores: another-metafold hit first (the conservative rule).
# The SCOPe40 benchmark of the LoL-align paper (Reifenrath et al., Nat Methods 2026; the Foldseek protocol), scored
# with the authors' own awk scripts (github.com/soedinglab/LoLalign-analysis, scope_benchmark/: bench.noselfhit.awk
# for the sensitivity up to the first false positive per query, bench.fdr.dense2.awk for precision and recall),
# copied unchanged into data/lolalign/analysis_repo/.
#   lol_scope40.sh NAME HITS SCORECOL SIGN [TIECOL]
#     HITS: the program's hits, one file or several separated by commas (tab-separated, query in column 1, target
#           in column 2; a header line is skipped; names with or without .pdb; .gz read through zcat); SCORECOL: the
#           column of its ranking score (1-based); SIGN: 1 if larger is better, -1 if smaller is better (E-values,
#           P-values); TIECOL: a column that breaks the score's ties (score + 1e-6 x TIECOL; for LoL-align's
#           probability, stored with 4 decimals, its LoL-score, which is below 1, so the probability's order is kept).
#     The score is written with 12 significant digits (mawk's default, 6, would undo the tie-break).
# Out: data/lolalign/eval/scope40/NAME.rocx (one line per query with a family, superfamily and fold relative: the
# share of each found before the first other-fold hit) and NAME.pr (precision and recall, every 2,000 hits).
# Order of the hits: by score, best first; at equal scores an other-fold hit comes first (the conservative rule of
# benchmark/eval_scop.py), the same for every program. Only the 3,566 queries the scripts count are kept, and the
# self-hit is dropped (the scripts skip it too).
set -euo pipefail
export LC_ALL=C
NAME=$1 HITS=$2 COL=$3 SIGN=$4 TIE=${5:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${ICARUS_BENCHMARK_ROOT:-$(cd "$HERE/../../.." && pwd)}
D=$R/data/lolalign
A=$D/analysis_repo
O=${OUT:-$R/data/v221_bench/eval_scope40_meta}
T=${TMPDIR:-/tmp}/lolsc.$$
mkdir -p $O $T
trap 'rm -rf $T' EXIT
LOOK=$A/scop_lookup.fix.tsv
cat_hits() { for h in ${HITS//,/ }; do case $h in *.gz) zcat "$h" ;; *) cat "$h" ;; esac; done; }
# query, target, score (larger is better), 1 if the target is of another fold
cat_hits | mawk -v col=$COL -v sign=$SIGN -v tie=$TIE -v Q=$D/scope40/queries.txt -v L=$LOOK -v META=$O/metafold_of_fold.tsv -v X=${EXCL:-/dev/null} '
  BEGIN { FS = OFS = "\t"
          while ((getline l < X) > 0) { split(l, e, "\t"); ex[e[1] SUBSEP e[2]] = 1 }
          while ((getline l < META) > 0) { split(l, m, "\t"); mf[m[1]] = m[2] }
          while ((getline l < Q) > 0) q[l] = 1
          while ((getline l < L) > 0) { split(l, a, "\t"); s = a[2]; sub(/\.[0-9]+$/, "", s); sub(/\.[0-9]+$/, "", s); fold[a[1]] = (s in mf) ? mf[s] : s } }
  { x = $1; y = $2; sub(/\.pdb$/, "", x); sub(/\.pdb$/, "", y)
    if (!(x in q) || x == y) next
    if ((x SUBSEP y) in ex || ("*" SUBSEP y) in ex) next
    v = $col + 0
    if (tie > 0) v = v + 1e-6 * $tie
    printf "%s\t%s\t%.12g\t%d\n", x, y, sign * v, ((y in fold) && fold[x] == fold[y]) ? 0 : 1 }' > $T/hits.tsv
n=$(wc -l < $T/hits.tsv)
# per query, best first, other-fold hits first at a tie
LC_ALL=C sort -S 8G --parallel=4 -T $T -t$'\t' -k1,1 -k3,3gr -k4,4nr $T/hits.tsv | cut -f1-3 > $T/byquery.tsv
mawk -v META=$O/metafold_of_fold.tsv -f $HERE/bench_meta.noselfhit.awk $LOOK $T/byquery.tsv > $O/$NAME.rocx
# all hits pooled, best first, other-fold hits first at a tie
LC_ALL=C sort -S 8G --parallel=4 -T $T -t$'\t' -k3,3gr -k4,4nr $T/hits.tsv | cut -f1-3 > $T/global.tsv
mawk -v META=$O/metafold_of_fold.tsv -f $HERE/bench_meta.fdr.dense2.awk $LOOK $T/global.tsv > $O/$NAME.pr
# group-weighted precision and recall (WEIGHTED=1; WEIGHTS_ONES=1: every weight 1, a check that must give the .pr back)
if [ "${WEIGHTED:-0}" = 1 ]; then
    python3 $HERE/weights.py --write $O/$NAME.rocx $T/w.tsv ${WEIGHTS_ONES:+--ones}
    mawk -v META=$O/metafold_of_fold.tsv -v W=$T/w.tsv -f $HERE/bench_meta.fdr.dense2.awk $LOOK $T/global.tsv > $O/$NAME.wpr
fi
for h in ${HITS//,/ }; do
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$NAME" "$h" "$COL" "$SIGN" "$TIE" "$n" "$(sha256sum "$h" | cut -c1-64)" >> $O/sources.tsv
done
echo "$NAME: $n hits of the 3,566 queries; $(tail -n +2 $O/$NAME.rocx | wc -l) queries in the rocx"
