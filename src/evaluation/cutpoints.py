"""Ordinal cut-point analysis: is external under-grading a cut-point (threshold) problem?

Every model outputs class probabilities P (N, 5). Its expected grade E = sum_k k * P_k is a single
severity score; for the rank-consistent coral_src head E is a monotone function of the learned latent
score, so cut-points on E and cut-points on the latent score partition images identically.

  fit_cutpoints(E, y)   4 ordered cut-points that maximise QWK on labelled images (coordinate search)
  apply_cutpoints(E, c) grades 0..4
  devcal(...)           cut-points fitted on a dataset's DEV split, applied to its TEST split
  fewshot_curve(...)    the same with only n labelled DEV images (n = 10, 25, 50, 100; repeated draws)

If refitting four numbers on a site's own DEV images recovers most of the external QWK / mild-recall
gap while the referable AUROC (a ranking metric, unchanged by cut-points) is already high, the
under-grading is a cut-point shift rather than a feature failure.
"""

import numpy as np

K_DEFAULT = 5
DEFAULT_CUTS = np.array([0.5, 1.5, 2.5, 3.5])


def expected_grade(P):
    P = np.asarray(P, dtype=float)
    return P @ np.arange(P.shape[1], dtype=float)


def qwk_from_pred(y, pred, K=K_DEFAULT):
    """Quadratic weighted kappa from integer labels (identical to sklearn's quadratic kappa)."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    n = len(y)
    if n == 0:
        return float('nan')
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K).astype(float)
    W = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2.0
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    den = (W * expected).sum()
    if den == 0:
        return 1.0 if (W * cm).sum() == 0 else 0.0
    return float(1.0 - (W * cm).sum() / den)


def apply_cutpoints(E, cuts):
    return np.digitize(np.asarray(E, dtype=float), np.asarray(cuts, dtype=float)).astype(int)


def fit_cutpoints(E, y, K=K_DEFAULT, n_grid=200, max_iter=10, prior=None, lam=0.0):
    """Ordered cut-points c_1 < ... < c_{K-1} maximising QWK of apply_cutpoints(E, c) against y.

    Coordinate search over a grid of candidate values (quantiles of E plus the default half-integer
    cut-points), starting from the default cut-points 0.5, 1.5, 2.5, 3.5. Deterministic.

    Shrinkage (used by the few-shot adaptation analysis): with lam > 0 the objective is
    QWK - lam * sum_k (c_k - prior_k)^2, the search starts from `prior` (default: 0.5 .. 3.5) and the grid
    also holds a regular grid over [0, K-1], so a cut-point can stop between the prior and the data
    optimum. lam = 0 (the default) is exactly the unpenalised fit.
    """
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=int)
    prior = DEFAULT_CUTS[:K - 1].copy() if prior is None else np.asarray(prior, dtype=float).copy()
    lam = float(lam)
    cuts = (prior if lam > 0 else DEFAULT_CUTS[:K - 1]).copy()
    if len(np.unique(y)) < 2 or len(y) < 2:
        return cuts
    parts = [np.quantile(E, np.linspace(0, 1, n_grid)), DEFAULT_CUTS[:K - 1], [E.min() - 1e-6, E.max() + 1e-6]]
    if lam > 0:
        parts += [prior, np.linspace(0.0, K - 1.0, 8 * (K - 1) + 1)]
    grid = np.unique(np.concatenate(parts))

    def objective(c):
        q = qwk_from_pred(y, apply_cutpoints(E, c), K)
        return q - lam * float(((c - prior) ** 2).sum()) if lam > 0 else q

    best = objective(cuts)
    for _ in range(max_iter):
        improved = False
        for j in range(K - 1):
            lo = cuts[j - 1] if j > 0 else -np.inf
            hi = cuts[j + 1] if j < K - 2 else np.inf
            cand = grid[(grid > lo) & (grid < hi)]
            for v in cand:
                trial = cuts.copy()
                trial[j] = v
                q = objective(trial)
                if q > best + 1e-12:
                    best, cuts, improved = q, trial, True
        if not improved:
            break
    return cuts


def _constraint_violation(y, pred, min_recall, min_ref_sens):
    """Total shortfall below the clinical constraints on labelled images (0 = every constraint holds).

    min_recall {grade: value}: recall of that grade >= value (a grade absent from y imposes nothing);
    min_ref_sens: sensitivity of pred >= 2 among y >= 2 (nothing when y has no referable image)."""
    v = 0.0
    for g, m in (min_recall or {}).items():
        sel = y == int(g)
        if sel.any() and m is not None and np.isfinite(m):
            v += max(0.0, float(m) - float((pred[sel] == int(g)).mean()))
    if min_ref_sens is not None and np.isfinite(min_ref_sens):
        sel = y >= 2
        if sel.any():
            v += max(0.0, float(min_ref_sens) - float((pred[sel] >= 2).mean()))
    return v


def _exhaustive_constrained(E, y, min_recall, min_ref_sens, K=K_DEFAULT, n_coarse=30):
    """Exhaustive search over every ordered (K-1)-tuple of a coarse grid (n_coarse quantiles of E, the default
    cut-points and two cut-points outside the range of E): (best feasible tuple by QWK, ties -> first tuple in
    lexicographic grid order) or None when no tuple is feasible. Vectorised: images with the same position
    among the grid values get the same grade under every tuple, so each tuple's confusion matrix is a
    difference of cumulative class counts over grid positions."""
    from itertools import combinations
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=int)
    g = np.unique(np.concatenate([np.quantile(E, np.linspace(0, 1, n_coarse)), DEFAULT_CUTS[:K - 1],
                                  [E.min() - 1e-6, E.max() + 1e-6]]))
    G = len(g)
    if G < K - 1:
        return None
    r = np.searchsorted(g, E, side='right')                   # number of grid values <= E (cut c <= E -> grade up)
    H = np.zeros((G + 1, K))
    np.add.at(H, (r, y), 1.0)
    S = np.vstack([np.zeros((1, K)), np.cumsum(H, axis=0)])   # S[t] = class counts of positions < t
    T = np.array(list(combinations(range(G), K - 1)), dtype=int)
    M = len(T)
    bounds = np.hstack([np.zeros((M, 1), int), T + 1, np.full((M, 1), G + 1)])
    cm = S[bounds[:, 1:]] - S[bounds[:, :-1]]                # (M, predicted grade, true grade)
    n = float(len(y))
    n_true = cm.sum(1)                                        # (M, K) identical rows
    n_pred = cm.sum(2)
    Wq = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2.0     # [pred, true]
    obs = (cm * Wq).sum((1, 2))
    exp = (n_pred[:, :, None] * n_true[:, None, :] * Wq).sum((1, 2)) / n
    with np.errstate(divide='ignore', invalid='ignore'):
        qwk = np.where(exp > 0, 1.0 - obs / exp, np.where(obs == 0, 1.0, 0.0))
    viol = np.zeros(M)
    for gr, m in (min_recall or {}).items():
        gr = int(gr)
        if m is not None and np.isfinite(m) and n_true[0, gr] > 0:
            viol += np.maximum(0.0, float(m) - cm[:, gr, gr] / n_true[0, gr])
    if min_ref_sens is not None and np.isfinite(min_ref_sens):
        nref = n_true[0, 2:].sum()
        if nref > 0:
            viol += np.maximum(0.0, float(min_ref_sens) - cm[:, 2:, 2:].sum((1, 2)) / nref)
    ok = np.flatnonzero(viol <= 1e-12)
    if not len(ok):
        return None
    best = ok[np.argmax(qwk[ok])]                             # first maximum = first in lexicographic order
    return g[T[best]]


def fit_cutpoints_constrained(E, y, min_recall=None, min_ref_sens=None, K=K_DEFAULT, n_grid=200, max_iter=10,
                              exhaustive_fallback=True):
    """QWK-optimal ordered cut-points subject to clinical constraints on the FITTING data (E, y).

    min_recall    {grade: minimum recall} (e.g. {1: r1, 4: r4}); a grade without fitting images imposes nothing
    min_ref_sens  minimum referable sensitivity (pred >= 2 among y >= 2)

    Candidates that violate a constraint on (E, y) are rejected. Search: the coordinate search of
    fit_cutpoints over the same candidate grid, with the lexicographic objective (smallest total constraint
    shortfall, then largest QWK), so an infeasible start moves towards feasibility and, once feasible, a
    constraint-violating candidate is never accepted. Two starts, the default cut-points and the unconstrained
    optimum fit_cutpoints(E, y); the better result is kept (ties -> the first start). Deterministic.

    When neither start reaches a feasible point (the coordinate search can get stuck), an exhaustive search over
    every ordered tuple of a coarse grid (_exhaustive_constrained: 30 quantiles of E plus the default cut-points)
    gives the best feasible tuple, and the coordinate search is restarted from it (exhaustive_fallback=False
    switches this off; for tests only).

    Returns (cuts, feasible). With no feasible candidate: (DEFAULT_CUTS, False). With no constraint the result
    is fit_cutpoints(E, y) and feasible=True. fit_cutpoints itself is unchanged.
    """
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=int)
    default = DEFAULT_CUTS[:K - 1].copy()
    free = fit_cutpoints(E, y, K=K, n_grid=n_grid, max_iter=max_iter)
    no_constraint = not any(m is not None and np.isfinite(m) for m in (min_recall or {}).values()) and \
        (min_ref_sens is None or not np.isfinite(min_ref_sens))
    if no_constraint:
        return free, True
    if len(y) < 1:
        return default, False
    if len(np.unique(y)) < 2:
        ok = _constraint_violation(y, apply_cutpoints(E, default), min_recall, min_ref_sens) <= 1e-12
        return default, bool(ok)
    grid = np.unique(np.concatenate([np.quantile(E, np.linspace(0, 1, n_grid)), DEFAULT_CUTS[:K - 1],
                                     [E.min() - 1e-6, E.max() + 1e-6]]))

    def objective(c):
        pred = apply_cutpoints(E, c)
        return -_constraint_violation(y, pred, min_recall, min_ref_sens), qwk_from_pred(y, pred, K)

    def better(a, b):                                   # lexicographic, with the tolerance of fit_cutpoints
        if a[0] > b[0] + 1e-12:
            return True
        return abs(a[0] - b[0]) <= 1e-12 and a[1] > b[1] + 1e-12

    def search(start):
        cuts = np.asarray(start, dtype=float).copy()
        best = objective(cuts)
        for _ in range(max_iter):
            improved = False
            for j in range(K - 1):
                lo = cuts[j - 1] if j > 0 else -np.inf
                hi = cuts[j + 1] if j < K - 2 else np.inf
                for v in grid[(grid > lo) & (grid < hi)]:
                    trial = cuts.copy()
                    trial[j] = v
                    q = objective(trial)
                    if better(q, best):
                        best, cuts, improved = q, trial, True
            if not improved:
                break
        return cuts, best

    res = [search(default), search(free)]
    cuts, best = res[0] if not better(res[1][1], res[0][1]) else res[1]
    if best[0] < -1e-12 and exhaustive_fallback:
        start = _exhaustive_constrained(E, y, min_recall, min_ref_sens, K)
        if start is not None:
            cuts, best = search(start)
    if best[0] < -1e-12:
        return default, False
    return cuts, True


def prevalence_cutpoints(E_unlabelled, proportions, K=K_DEFAULT):
    """Label-free cut-points: the predicted grade shares on unlabelled images match known grade shares.

    `proportions` = the site's grade distribution (length K, sums to 1; only counts are needed, no image
    labels). c_k = quantile of E at the cumulative share of grades <= k. Strictly increasing.
    """
    E = np.asarray(E_unlabelled, dtype=float)
    p = np.asarray(proportions, dtype=float)
    p = p / p.sum()
    cum = np.clip(np.cumsum(p)[:K - 1], 0.0, 1.0)
    cuts = np.quantile(E, cum)
    for k in range(1, K - 1):                         # ties (empty grades) -> keep the order strict
        if cuts[k] <= cuts[k - 1]:
            cuts[k] = cuts[k - 1] + 1e-6
    return cuts


def grade_metrics(y, pred, K=K_DEFAULT):
    """Grade-level metrics for hard predictions (used for cut-point recalibrated predictions)."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    n = max(1, len(y))
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K).astype(float)
    tp = np.diag(cm)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(K), where=cm.sum(1) > 0)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(K), where=cm.sum(0) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    yb, pb = (y >= 2).astype(int), (pred >= 2).astype(int)
    out = {
        'acc': 100.0 * tp.sum() / n,
        'qwk': qwk_from_pred(y, pred, K),
        'f1_macro': float(f1.mean()),
        'mild_recall': float(rec[1]),
        'pred_nodr_share': 100.0 * float((pred == 0).mean()) if len(pred) else float('nan'),
        'bin_sens': float(pb[yb == 1].mean()) if (yb == 1).any() else float('nan'),
        'bin_spec': float(1 - pb[yb == 0].mean()) if (yb == 0).any() else float('nan'),
    }
    for c in range(K):
        out[f'rec_c{c}'] = float(rec[c])
    return out


def devcal(P_dev, y_dev, P_test, y_test, K=K_DEFAULT):
    """Cut-points fitted on DEV, applied to TEST. Returns (cuts, metrics on TEST)."""
    cuts = fit_cutpoints(expected_grade(P_dev), y_dev, K)
    pred = apply_cutpoints(expected_grade(P_test), cuts)
    return cuts, grade_metrics(y_test, pred, K)


def fewshot_curve(P_dev, y_dev, P_test, y_test, ns=(10, 25, 50, 100), draws=20, seed=0, K=K_DEFAULT):
    """Few-shot cut-point refit: n random labelled DEV images -> 4 cut-points -> metrics on TEST.

    Rows: n=0 'argmax' (no target labels, the model's own prediction), n=0 'default_cuts'
    (E with cut-points 0.5..3.5), every n in ns (mean and SD over `draws` random draws), and
    n=len(DEV) 'all' (full DEV refit = devcal).
    """
    P_dev = np.asarray(P_dev, dtype=float)
    P_test = np.asarray(P_test, dtype=float)
    y_dev = np.asarray(y_dev, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    E_dev, E_test = expected_grade(P_dev), expected_grade(P_test)
    rows = []

    def _row(n, kind, mets_list):
        r = {'n': int(n), 'kind': kind, 'draws': len(mets_list)}
        for key in ('qwk', 'acc', 'mild_recall', 'pred_nodr_share', 'f1_macro', 'bin_sens', 'bin_spec'):
            vals = np.array([m[key] for m in mets_list], dtype=float)
            r[f'{key}_mean'] = float(np.nanmean(vals))
            r[f'{key}_sd'] = float(np.nanstd(vals)) if len(vals) > 1 else 0.0
        return r

    rows.append(_row(0, 'argmax', [grade_metrics(y_test, P_test.argmax(1), K)]))
    rows.append(_row(0, 'default_cuts', [grade_metrics(y_test, apply_cutpoints(E_test, DEFAULT_CUTS[:K - 1]), K)]))
    rng = np.random.default_rng(seed)
    for n in ns:
        if n >= len(y_dev):
            continue
        mets = []
        for _ in range(int(draws)):
            idx = rng.choice(len(y_dev), size=int(n), replace=False)
            cuts = fit_cutpoints(E_dev[idx], y_dev[idx], K)
            mets.append(grade_metrics(y_test, apply_cutpoints(E_test, cuts), K))
        rows.append(_row(n, 'fewshot', mets))
    cuts = fit_cutpoints(E_dev, y_dev, K)
    rows.append(_row(len(y_dev), 'all', [grade_metrics(y_test, apply_cutpoints(E_test, cuts), K)]))
    return rows
