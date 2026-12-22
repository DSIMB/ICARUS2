"""Labels of the leave-out arms in the text (shared by md_tables.py and score_leaveout.py)."""
# Labels of the arms in the text (2026-12-01, after the independent check): three readings, three labels.
LABEL = {
    'default + tree, query outside the tree': 'default + tree, query left out of the tree',
    '--exhaustive + tree, query outside the tree': '--exhaustive + tree, query left out of the tree',
    'default + tree, query in the tree': 'default + tree, query read in the tree',
    '--exhaustive + tree, query in the tree': '--exhaustive + tree, query read in the tree',
    'old run: default + tree (report rows)': 'report rows: default + tree, query in the tree, placed from its own rows',
    'old run: default (report rows)': 'report rows: default',
    'old run: --exhaustive + tree (report rows)': 'report rows: --exhaustive + tree (H: read in the tree; SCOPe40: placed from its own rows)',
}
DERIVED = {'scope40', 'h1_domains'}   # their --exhaustive rows come from derive_exhaustive.py


def lab(x, set_name=None):
    y = LABEL.get(x, x)
    if set_name in DERIVED and '--exhaustive' in x and not x.startswith('old run'):
        y += ' (derived rows)'
    return y

