#!/bin/sh
# Runs each command of an `icarus` binary once, on the structures of tests/, and compares the scores that can be
# compared. Takes a few seconds. CI runs it on every build of a release before it is published.
#
#   scripts/smoke_test.sh [ICARUS]     (default: the `icarus` of the PATH)
set -eu

icarus=${1:-icarus}
tests=$(cd "$(dirname "$0")/../tests" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fail() {
    echo "FAILED: $*" >&2
    exit 1
}
ok() { echo "ok  $*"; }

"$icarus" --version

# two structures: concanavalin A and pea lectin, a circular permutation
"$icarus" align "$tests/data/d1nls__.pdb" "$tests/data/d2bqpa_.pdb" --tsv -q | cut -f 1-20 > "$work/align.tsv"
cmp "$work/align.tsv" "$tests/data/golden/align.tsv" || fail "align does not give the expected scores"
"$icarus" align "$tests/data/d1nls__.pdb" "$tests/data/d2bqpa_.pdb" -q -o "$work/out" --formats all
grep -q 'circular permutation' "$work"/out/*.report.txt || fail "the report does not name the permutation"
ok align

# a small database: its index, the three levels of search, its tree
mkdir "$work/in"
cp "$tests"/data/*.pdb "$tests"/gate/*.pdb "$work/in/"
"$icarus" createdb "$work/in" "$work/db.icdb" -q
for level in --fast '' --exhaustive; do
    # shellcheck disable=SC2086 # no argument at all for the default level
    "$icarus" search "$tests/data/d1nls__.pdb" "$work/db.icdb" $level -q -o "$work/hits$level.tsv"
    [ "$(sed -n 2p "$work/hits$level.tsv" | cut -f 2)" = d1nls__ ] || fail "search $level: the query is not its own best hit"
    [ "$(sed -n 3p "$work/hits$level.tsv" | cut -f 2)" = d2bqpa_ ] || fail "search $level: pea lectin is not next"
done
ok "createdb, search"
"$icarus" cluster "$work/db.icdb" -q
"$icarus" search "$tests/data/d1nls__.pdb" "$work/db.icdb" -q -o "$work/tree.tsv"
head -n 1 "$work/tree.tsv" | grep -q 'tree$' || fail "the search does not read the tree of the database"
ok cluster

"$icarus" msa "$tests/data/d1nls__.pdb" "$tests/data/d2bqpa_.pdb" -o "$work/msa" --method star -q
[ "$(grep -c '^>' "$work/msa/msa.fasta")" = 2 ] || fail "msa does not write its two rows"
ok msa

# a complex of two chains against itself
{
    grep '^ATOM' "$tests/data/d1nls__.pdb"
    echo TER
    grep '^ATOM' "$tests/gate/d1q90r_.pdb"
    echo END
} > "$work/complex.pdb"
tm=$("$icarus" multimer "$work/complex.pdb" "$work/complex.pdb" --tsv -q |
    awk -F '\t' 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "tm1") c = i } NR == 2 { print $c }')
case $tm in 1.0* | 0.99*) ok multimer ;; *) fail "multimer gives a complex $tm against itself" ;; esac

echo "all good"
