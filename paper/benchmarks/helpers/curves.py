"""The search measures of the LoL-align paper (Reifenrath et al., Nat Methods 2026, Fig. 2a-c), for any benchmark given
as a rank matrix (smaller is better, inf = not reported), a matrix of relatives T and a matrix of wrong hits F (pairs
in neither are not counted). Rows are the queries.

- per_query_first_fp: for each query with at least one relative, the share of its relatives ranked before its best
  wrong hit ("sensitivity up to the first FP"); `ties` says how a relative tied with that wrong hit counts (0.5 = half,
  the comparison's rule; 0 = the wrong hit first, eval_scop.py's rule).
- pr_curve: precision and recall over all pairs pooled, every distinct score a threshold. As in the paper, each query
  weighs 1: its relatives count 1 / (its number of relatives) each, so recall = the mean share of a query's
  relatives found; its wrong hits count with the same weight (the paper divides a wrong hit by the size of the
  query's own relative set too). Only queries with a relative take part. Pairs tied at a threshold enter together.
- pr_auc: trapezoidal area under precision(recall), over the points of the curve (as the paper's regen_sfam.py).
- found_at: the share of related pairs (pooled) listed before the threshold at which the queries return on average v
  wrong hits each (the comparison's measure, research/evalue/explore/wcount.py: ties with the threshold count half).
"""
import numpy as np


def per_query_first_fp(R, T, F, ties=0.5, nrel=None):
    """nrel: per query, the number of its relatives (default: those in T); larger when some relatives are not among
    the pairs scored (the AlphaFold search: relatives outside the candidates are missed by every program)."""
    out = []
    for q in range(R.shape[0]):
        t = T[q]
        n = t.sum() if nrel is None else nrel[q]
        if n == 0:
            continue
        fp = R[q][F[q]]
        best = fp.min() if fp.size else np.inf
        r = R[q][t]
        hit = (r < best).sum() + ties * ((r == best) & np.isfinite(r)).sum()
        out.append(float(hit) / n)
    return np.array(out)


def pr_curve(R, T, F, fp_norm=None, nrel=None, qweight=None):
    """fp_norm: per query, the number a wrong hit is divided by (default: the query's number of relatives); the
    paper's SCOPe script divides by max(the query's fold-only relatives, its family relatives) at every level.
    nrel: per query, its number of relatives (default: those in T).
    qweight: per query, its weight (default 1): the group-weighted evaluation (weights.py), in which every group weighs the
    same; relatives and wrong hits count with the query's weight and recall divides by the sum of the weights of the queries
    that take part (the number of groups)."""
    nrel = T.sum(1) if nrel is None else np.asarray(nrel, float)
    keep = nrel > 0
    qw = np.ones(R.shape[0]) if qweight is None else np.asarray(qweight, float)
    keep = keep & (qw > 0)
    w = np.zeros(R.shape[0])
    w[keep] = qw[keep] / nrel[keep]
    wfp = w.copy()
    if fp_norm is not None:
        wfp = np.where(keep, qw / np.maximum(np.asarray(fp_norm, float), 1.0), 0.0)
    nq = float(qw[keep].sum())
    qt, tt = np.nonzero(T & keep[:, None])
    qf, tf = np.nonzero(F & keep[:, None])
    r = np.concatenate([R[qt, tt], R[qf, tf]])
    wt = np.concatenate([w[qt], np.zeros(len(qf))])
    wf = np.concatenate([np.zeros(len(qt)), wfp[qf]])
    ok = np.isfinite(r)
    r, wt, wf = r[ok], wt[ok], wf[ok]
    o = np.argsort(r, kind='stable')
    r, wt, wf = r[o], wt[o], wf[o]
    ct, cf = np.cumsum(wt), np.cumsum(wf)
    last = np.r_[r[1:] != r[:-1], True]                  # the end of each group of equal scores
    ct, cf, thr = ct[last], cf[last], r[last]
    prec = np.where(ct + cf > 0, ct / np.maximum(ct + cf, 1e-300), 1.0)
    rec = ct / max(nq, 1e-300)
    # the curve starts at recall 0 with the precision of its first threshold (when many pairs tie at the top, the
    # first threshold already reaches a high recall; without this point the area would leave that part out)
    if len(rec):
        prec, rec, thr = np.r_[prec[0], prec], np.r_[0.0, rec], np.r_[thr[0], thr]
    return prec, rec, thr


def thin_curve(prec, rec, tol=0.002):
    """The points of a precision-recall curve to draw: a point is kept when its recall or its precision has moved by
    tol since the last point kept (first and last always kept), so a stretch where many thresholds change little is
    not drawn with more points than a stretch reached by one tie block. (Points spaced by threshold rank, as before
    2026-11-03, drew such tie blocks as straight lines.) Returns two lists rounded to 5 decimals."""
    prec, rec = np.asarray(prec, float), np.asarray(rec, float)
    if len(rec) == 0:
        return [], []
    keep = [0]
    for i in range(1, len(rec) - 1):
        j = keep[-1]
        if abs(rec[i] - rec[j]) >= tol or abs(prec[i] - prec[j]) >= tol:
            keep.append(i)
    if len(rec) > 1:
        keep.append(len(rec) - 1)
    return [round(float(prec[i]), 5) for i in keep], [round(float(rec[i]), 5) for i in keep]


def pr_auc(prec, rec):
    if len(rec) == 0:
        return 0.0
    o = np.argsort(rec, kind='stable')
    return float(np.trapz(prec[o], rec[o]))


def found_at(R, T, F, v, total=None):
    """total: the number of related pairs (default: those in T)."""
    n = R.shape[0]
    fp = np.sort(R[F])
    k = int(round(v * n))
    if k < 1 or k > fp.size or not np.isfinite(fp[k - 1]):
        return None
    thr = fp[k - 1]
    r = R[T]
    return float(((r < thr).sum() + 0.5 * (r == thr).sum()) / (r.size if total is None else total))


def boot_mean(x, draws=2000, seed=20261023):
    """Mean and 95 % bootstrap interval of a per-query vector."""
    x = np.asarray(x, float)
    g = np.random.default_rng(seed)
    m = np.array([x[g.integers(0, len(x), len(x))].mean() for _ in range(draws)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
