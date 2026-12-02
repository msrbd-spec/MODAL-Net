"""Gap decomposition at each external site's grade mix (post hoc, CPU, reporting only; review-1 item C2a).

Question: how much of the internal-to-external QWK gap of the main model is a cut-point (grade boundary) problem
that a frozen network can repair, once the internal QWK is compared at the SAME grade mix as the site?
QWK depends on the grade marginals, so the raw internal APTOS QWK is not a like-for-like reference.

Per (tag, external site s), on saved predictions only (the network is never touched):
  1. q_internal          QWK of the argmax prediction on the APTOS test set (no weighting)
     q_internal_std      PREVALENCE-STANDARDISED internal QWK: the same APTOS test predictions, every image of
                         true grade k weighted by w_k = pi_s,k / pi_aptos_test,k, with pi_s = the grade shares of
                         the site's DEV labels (never its TEST labels). Equivalently: the APTOS confusion matrix
                         with every row rescaled to the site's grade share. Computed with weighted_qwk below
                         (unit weights give exactly cutpoints.qwk_from_pred).
  2. q_argmax            argmax TEST QWK of the site
     q_all_dev_cuts      cut-points fitted on all labelled DEV images (cutpoints.fit_cutpoints on E = sum_k k P_k),
                         applied to TEST: identical to method all_dev_cuts of tools/recalibration_suite.py
     q_test_oracle_cuts  cut-points fitted AND applied on TEST (an upper bound for any rule that only moves the
                         four cut-points; REPORTING ONLY, never a method). The fit is the best (on TEST) of
                         fit_cutpoints(E_test, y_test) and the same coordinate search started from the all-DEV
                         cut-points, so q_test_oracle_cuts >= q_all_dev_cuts by construction.
     q_head_ft_n<N>      few-label head fine-tuning with N labelled DEV images (method fewshot_head_ft, n = N) and
     q_all_dev_head_ft   all-DEV head fine-tuning (method all_dev_head_ft, n = -1), both OPTIONAL: read from
                         --recal_summary (qwk_mean) when that file exists; skipped with a note otherwise
  3. gap_std = q_internal_std - q_argmax   (prevalence_effect = q_internal - q_internal_std; gap_raw = their sum)
     share_<m> = (q_<m> - q_argmax) / gap_std   the share of the standardised gap recovered by method m

Intervals: paired bootstrap, B resamples (default 1000), fixed seed. TEST resamples are EXACTLY those of the
recalibration suite's Scorer (cluster bootstrap with the `group` column of splits/external/<s>_test.csv,
rng = default_rng([seed, sum(map(ord, s)), 101])), so q_argmax / q_all_dev_cuts intervals equal the suite's.
The APTOS test images are resampled image-level (rng = default_rng([seed, sum(map(ord, 'aptos_test')), 303]));
the same APTOS resample b is used for every site (it is one test set), and the standardisation weights are
recomputed inside every resample (rows rescaled to pi_s). The site's DEV grade shares pi_s themselves are HELD
FIXED in the bootstrap (they define the target grade mix; DEV images are not resampled). Fitted cut-points (all-DEV and TEST-oracle) are held
fixed across resamples. Head fine-tuning: when the stored TEST predictions of every draw exist
(--head_preds_dir/head_preds_<tag>_<s>_n<n>.npz, keys ids, pred (draws, N_test)), the interval is JOINT over
draws and TEST resamples (resample b scored with draw b mod D, as recalibration_suite.Scorer.boot_cycled) and
the point is the mean over draws; otherwise the point is recal_summary's qwk_mean and the interval is NaN
(column src_<m> says which). Shares: ratio per resample; percentile 95 % interval.
share_defined (per row) and share_<m>_defined (per row and rule; same value, the denominator is the gap) are True
iff the lower bound of the 95 % interval of gap_std is > 0. A share is a ratio with the gap as denominator, so it
is ONLY INTERPRETABLE when share_defined is True: with a gap whose interval reaches 0 the ratio is unstable (its
point estimate can even fall outside its own percentile interval). The headline number is the MEAN row's
ratio-of-means share; per-site shares are reported for completeness and must be read with share_defined.
dataset 'MEAN' = unweighted mean over the run's held-out sites (only when all were analysed): every q_* is
averaged per resample, and share_<m> = mean(q_m - q_argmax) / mean(gap_std) (a ratio of means); column
share_<m>_site_mean holds the plain mean of the per-site shares for reference.

Inputs (server paths, repo root as cwd):
  results/<phase>/<tag>/predictions_<s>_{dev,test}.npz   (temperature-scaled y_prob; legacy Messidor-2 names ok)
  results/<phase>/<tag>/predictions_aptos_test.npz        (or the legacy predictions_test.npz)
  results/<phase>/<tag>/summary.csv                       (train sources -> held-out sites)
  splits/external/<s>_test.csv                            (optional `group` column -> cluster bootstrap)
  results/master/recal_r1/recal_summary.csv               (OPTIONAL: head fine-tuning rows; default --recal_summary)
  results/master/recal_r1/head_preds/                     (OPTIONAL: stored head TEST predictions; default
                                                           --head_preds_dir; tools/fewshot_head.py --save_preds)
  Order of use: run AFTER tools/fewshot_head.py and tools/recalibration_suite.py --out_dir results/master/recal_r1,
  so that the head fine-tuning rows / predictions exist (otherwise those columns are skipped with a note).
Outputs:
  --out (default results/master/gap_decomposition.csv): one row per (tag, site) + MEAN
  --draws_out (optional): long-format per-resample values (tag, dataset, b, q_*)
  Existing output files are never overwritten unless --overwrite is given.

Usage:
  env/bin/python tools/gap_decomposition.py --tags p3b_joint --out results/master/gap_decomposition.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import clinical as cl  # noqa: E402
from src.evaluation.cutpoints import (DEFAULT_CUTS, apply_cutpoints, expected_grade, fit_cutpoints,  # noqa: E402
                                      qwk_from_pred)
from src.utils.config import find_exp  # noqa: E402
from tools.adaptation_curve import DATASETS, _heldout, _load  # noqa: E402

K = 5
APTOS_SEED_TAG = 303
TEST_SEED_TAG = 101          # = recalibration_suite.analyse_tag (Scorer resamples)
DEFAULT_SUMMARY = os.path.join('results', 'master', 'recal_r1', 'recal_summary.csv')
DEFAULT_HEAD_PREDS = os.path.join('results', 'master', 'recal_r1', 'head_preds')
DEFAULT_OUT = os.path.join('results', 'master', 'gap_decomposition.csv')
CUT_METHODS = ('all_dev_cuts', 'test_oracle_cuts')


# ---------------------------------------------------------------------------
# Weighted / standardised QWK
# ---------------------------------------------------------------------------

def _qwk_from_cm(cm):
    """QWK of one (K, K) or many (..., K, K) confusion matrices with real-valued entries (the formula of
    cutpoints.qwk_from_pred; den == 0 -> 1 if no weighted disagreement else 0; empty -> NaN)."""
    cm = np.asarray(cm, dtype=float)
    k = cm.shape[-1]
    Wq = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2.0
    n = cm.sum((-1, -2))
    row, col = cm.sum(-1), cm.sum(-2)
    with np.errstate(divide='ignore', invalid='ignore'):
        exp = row[..., :, None] * col[..., None, :] / np.where(n > 0, n, 1.0)[..., None, None]
        num = (cm * Wq).sum((-1, -2))
        den = (exp * Wq).sum((-1, -2))
        q = np.where(den > 0, 1.0 - num / np.where(den > 0, den, 1.0), np.where(num == 0, 1.0, 0.0))
    q = np.where(n > 0, q, np.nan)
    return float(q) if np.ndim(q) == 0 else q


def weighted_qwk(y, pred, w, K=K):
    """Quadratic weighted kappa with per-IMAGE weights w (length N, >= 0): the confusion matrix counts image i
    with weight w_i. Unit weights give exactly cutpoints.qwk_from_pred; integer weights give the QWK of the
    images repeated w_i times. For per-grade weights v (length K) pass w = v[y]."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    w = np.asarray(w, dtype=float)
    if len(w) != len(y):
        raise ValueError(f'weighted_qwk: {len(w)} weights for {len(y)} images (per-image weights expected)')
    if len(y) == 0:
        return float('nan')
    cm = np.bincount(y * K + pred, weights=w, minlength=K * K).reshape(K, K)
    return _qwk_from_cm(cm)


def standardisation_weights(y, target_shares, K=K):
    """Per-image weights w_i = target_k / share_k(y) for true grade k = y_i (share_k = empirical share of
    grade k in y). Raises when the target puts mass on a grade absent from y."""
    y = np.asarray(y, dtype=int)
    t = np.asarray(target_shares, dtype=float)
    t = t / t.sum()
    sh = np.bincount(y, minlength=K)[:K] / float(max(len(y), 1))
    bad = (t > 0) & (sh == 0)
    if bad.any():
        raise ValueError(f'grades {list(np.flatnonzero(bad))} have target share > 0 but no reference image')
    v = np.divide(t, sh, out=np.zeros(K), where=sh > 0)
    return v[y]


def standardised_qwk(y, pred, target_shares, K=K):
    """QWK of (y, pred) re-weighted to the grade shares `target_shares` (= weighted_qwk with
    standardisation_weights)."""
    return weighted_qwk(y, pred, standardisation_weights(y, target_shares, K), K)


def batch_standardised_qwk(y, pred, W, target_shares, K=K):
    """standardised_qwk for every resample (row) of the multiplicity matrix W (B, N). The weights are
    recomputed inside each resample: every confusion row is rescaled to target_k (a row empty in the resample
    while target_k > 0 stays empty, and the remaining rows keep their target shares)."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    t = np.asarray(target_shares, dtype=float)
    t = t / t.sum()
    onehot = np.zeros((len(y), K * K))
    onehot[np.arange(len(y)), y * K + pred] = 1.0
    cm = (np.asarray(W, dtype=float) @ onehot).reshape(-1, K, K)
    rows = cm.sum(2, keepdims=True)
    cm_std = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0) * t[None, :, None]
    return _qwk_from_cm(cm_std)


# ---------------------------------------------------------------------------
# TEST-oracle cut-points (reporting only)
# ---------------------------------------------------------------------------

def _coordinate_search(E, y, start, n_grid=200, max_iter=10):
    """The coordinate search of cutpoints.fit_cutpoints (same grid, same acceptance rule), started from
    `start`. Never returns cut-points with a lower QWK than `start` on (E, y)."""
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=int)
    cuts = np.sort(np.asarray(start, dtype=float)).copy()
    grid = np.unique(np.concatenate([np.quantile(E, np.linspace(0, 1, n_grid)), DEFAULT_CUTS[:K - 1],
                                     [E.min() - 1e-6, E.max() + 1e-6]]))
    best = qwk_from_pred(y, apply_cutpoints(E, cuts), K)
    for _ in range(max_iter):
        improved = False
        for j in range(K - 1):
            lo = cuts[j - 1] if j > 0 else -np.inf
            hi = cuts[j + 1] if j < K - 2 else np.inf
            for v in grid[(grid > lo) & (grid < hi)]:
                trial = cuts.copy()
                trial[j] = v
                q = qwk_from_pred(y, apply_cutpoints(E, trial), K)
                if q > best + 1e-12:
                    best, cuts, improved = q, trial, True
        if not improved:
            break
    return cuts


def oracle_cutpoints(E_test, y_test, start_cuts=None):
    """TEST-oracle cut-points (REPORTING ONLY): best on (E_test, y_test) of fit_cutpoints and of the same
    search started from `start_cuts` (e.g. the all-DEV cut-points). Ties -> the plain fit_cutpoints result."""
    cands = [fit_cutpoints(E_test, y_test, K)]
    if start_cuts is not None:
        cands.append(_coordinate_search(E_test, y_test, start_cuts))
    q = [qwk_from_pred(y_test, apply_cutpoints(E_test, c), K) for c in cands]
    return cands[int(np.argmax(q))]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _aptos_test(exp_dir):
    from tools.recalibration_suite import _load_file, _pred_path
    p = _pred_path(exp_dir, 'aptos', 'test')
    if p is None:
        return None
    ids, y, P, _ = _load_file(p)
    return ids, y, P


def _test_resamples(ds, ids_test, B, seed, tag, notes):
    """(W (B, N), unit): the TEST resamples of recalibration_suite's Scorer for this site."""
    from tools.recalibration_suite import _test_groups
    groups, unit = _test_groups(ds, ids_test, tag, notes)
    W = cl.cluster_bootstrap_weights(groups, B, np.random.default_rng([seed, sum(map(ord, ds)), TEST_SEED_TAG]))
    return W, unit


def _aptos_resamples(n, B, seed):
    rng = np.random.default_rng([seed, sum(map(ord, 'aptos_test')), APTOS_SEED_TAG])
    return cl.cluster_bootstrap_weights(np.arange(n).astype(str), B, rng)


def head_specs(head_n):
    """[(label, method, n)] of the optional head fine-tuning rows."""
    return [(f'head_ft_n{int(head_n)}', 'fewshot_head_ft', int(head_n)), ('all_dev_head_ft', 'all_dev_head_ft', -1)]


def _summary_qwk(summ, tag, ds, method, n):
    if summ is None:
        return None
    r = summ[(summ['tag'] == tag) & (summ['dataset'] == ds) & (summ['method'] == method) & (summ['n'] == n)]
    if not len(r) or 'qwk_mean' not in r.columns or not np.isfinite(float(r['qwk_mean'].iloc[0])):
        return None
    return float(r['qwk_mean'].iloc[0])


def _head_preds(head_dir, tag, ds, n, ids_test):
    """(D, N_test) TEST predictions of every draw aligned to ids_test, or (None, reason)."""
    if not head_dir:
        return None, 'no --head_preds_dir'
    p = os.path.join(head_dir, f'head_preds_{tag}_{ds}_n{int(n)}.npz')
    if not os.path.isfile(p):
        return None, f'{p} absent'
    with np.load(p, allow_pickle=True) as f:
        if 'ids' not in f.files or 'pred' not in f.files:
            return None, f'{p} lacks ids / pred'
        ids = np.array([str(i) for i in f['ids']])
        pred = np.atleast_2d(np.asarray(f['pred'], dtype=int))
    if pred.shape[1] != len(ids) or len(ids) != len(ids_test) or set(ids) != set(map(str, ids_test)):
        return None, f'{p}: TEST ids differ from the prediction file'
    pos = {k: i for i, k in enumerate(ids)}
    return pred[:, [pos[str(i)] for i in ids_test]], ''


def _cycled_qwk(y, preds, W):
    """(B,) QWK: resample b scored with preds[b mod D] (recalibration_suite.Scorer.boot_cycled)."""
    B, D = W.shape[0], len(preds)
    out = np.full(B, np.nan)
    for d in range(min(D, B)):
        rows = np.arange(d, B, D)
        out[rows] = cl.batch_metrics_from_weights(y, preds[d], W[rows], K)['qwk']
    return out


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _ci(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def _share(q_m, q_arg, q_std):
    with np.errstate(divide='ignore', invalid='ignore'):
        return (np.asarray(q_m, float) - np.asarray(q_arg, float)) / (np.asarray(q_std, float)
                                                                      - np.asarray(q_arg, float))


def analyse_tag(tag, B, seed, summ, head_dir, head_n, notes):
    """Returns (rows, long rows). Every site: point values + (B,) resample arrays."""
    try:
        exp_dir = find_exp(tag)
    except FileNotFoundError as e:
        raise SystemExit(f'gap_decomposition: {e}')
    apt = _aptos_test(exp_dir)
    if apt is None:
        raise SystemExit(f'gap_decomposition: {tag}: APTOS test predictions missing in {exp_dir} '
                         '(predictions_aptos_test.npz / predictions_test.npz): required')
    ids_a, y_a, P_a = apt
    pred_a = P_a.argmax(1)
    W_a = _aptos_resamples(len(y_a), B, seed)
    q_int = qwk_from_pred(y_a, pred_a)
    q_int_b = cl.batch_metrics_from_weights(y_a, pred_a, W_a, K)['qwk'] if B else np.zeros(0)
    pi_a = np.bincount(y_a, minlength=K)[:K] / float(len(y_a))
    heldout = _heldout(exp_dir)
    specs = head_specs(head_n)
    per = {}
    for ds in heldout:
        dev, test = _load(exp_dir, ds, 'dev'), _load(exp_dir, ds, 'test')
        if dev is None or test is None:
            notes.append((tag, ds, f'no {ds} dev/test predictions: site skipped (no MEAN row)'))
            print(f'gap_decomposition: {tag}: no {ds} dev/test predictions -> skipped')
            continue
        _, y_dev, P_dev = dev
        ids_t, y_t, P_t = test
        pi_s = np.bincount(y_dev, minlength=K)[:K] / float(len(y_dev))       # DEV labels only
        try:
            q_std = standardised_qwk(y_a, pred_a, pi_s)
        except ValueError as e:
            notes.append((tag, ds, f'standardisation impossible: {e}'))
            q_std = np.nan
        q_std_b = batch_standardised_qwk(y_a, pred_a, W_a, pi_s) if B and np.isfinite(q_std) \
            else np.full(B, np.nan)
        W_t, unit = _test_resamples(ds, ids_t, B, seed, tag, _SuiteNotes(notes))
        E_dev, E_t = expected_grade(P_dev), expected_grade(P_t)
        c_dev = fit_cutpoints(E_dev, y_dev)                                   # DEV labels only
        c_or = oracle_cutpoints(E_t, y_t, start_cuts=c_dev)                   # TEST labels: reporting only
        preds = {'argmax': P_t.argmax(1), 'all_dev_cuts': apply_cutpoints(E_t, c_dev),
                 'test_oracle_cuts': apply_cutpoints(E_t, c_or)}
        q = {m: qwk_from_pred(y_t, p) for m, p in preds.items()}
        qb = {m: (cl.batch_metrics_from_weights(y_t, p, W_t, K)['qwk'] if B else np.zeros(0))
              for m, p in preds.items()}
        src = {}
        for label, method, n in specs:
            hp, why = _head_preds(head_dir, tag, ds, n, ids_t)
            if hp is not None:
                q[label] = float(np.mean([qwk_from_pred(y_t, p) for p in hp]))
                qb[label] = _cycled_qwk(y_t, hp, W_t) if B else np.zeros(0)
                src[label] = f'stored head predictions ({len(hp)} draws); joint draws x TEST resamples'
                sv = _summary_qwk(summ, tag, ds, method, n)
                if sv is not None and abs(sv - q[label]) > 1e-4:
                    notes.append((tag, ds, f'{label}: mean QWK of stored predictions {q[label]:.4f} != '
                                           f'recal_summary qwk_mean {sv:.4f}'))
                continue
            sv = _summary_qwk(summ, tag, ds, method, n)
            if sv is None:
                continue
            q[label] = sv
            qb[label] = np.full(B, np.nan)
            src[label] = f'recal_summary qwk_mean (point only; {why})'
        for m in ('argmax', 'all_dev_cuts'):                          # sanity: equal to the suite's numbers
            sv = _summary_qwk(summ, tag, ds, m, 0 if m == 'argmax' else -1)
            if sv is not None and abs(sv - q[m]) > 1e-4:
                notes.append((tag, ds, f'{m}: QWK {q[m]:.4f} differs from recal_summary {sv:.4f}'))
                print(f'gap_decomposition: WARNING {tag} {ds} {m}: QWK {q[m]:.4f} != recal_summary {sv:.4f}')
        per[ds] = {'q_std': q_std, 'q_std_b': q_std_b, 'q': q, 'qb': qb, 'src': src, 'unit': unit,
                   'n_dev': len(y_dev), 'n_test': len(y_t), 'pi_s': pi_s, 'c_dev': c_dev, 'c_or': c_or}

    labels = list(CUT_METHODS) + [s[0] for s in specs]
    rows, long_rows = [], []

    def make_row(ds, sites, q_std, q_std_b, q, qb, src, unit, extra, site_shares=None):
        r = {'tag': tag, 'dataset': ds, 'sites': ','.join(sites), **extra,
             'n_aptos_test': len(y_a), 'q_internal': q_int}
        r['q_internal_lo'], r['q_internal_hi'] = _ci(q_int_b)
        r['q_internal_std'] = q_std
        r['q_internal_std_lo'], r['q_internal_std_hi'] = _ci(q_std_b)
        for m in ['argmax'] + labels:
            if m not in q:
                continue
            r[f'q_{m}'] = q[m]
            r[f'q_{m}_lo'], r[f'q_{m}_hi'] = _ci(qb[m])
        r['gap_raw'] = q_int - q['argmax']
        r['prevalence_effect'] = q_int - q_std
        r['gap_std'] = q_std - q['argmax']
        r['gap_std_lo'], r['gap_std_hi'] = _ci(q_std_b - qb['argmax'])
        defined = bool(np.isfinite(r['gap_std_lo']) and r['gap_std_lo'] > 0)
        r['share_defined'] = defined
        for m in labels:
            if m not in q:
                continue
            r[f'share_{m}'] = float(_share(q[m], q['argmax'], q_std))
            r[f'share_{m}_lo'], r[f'share_{m}_hi'] = _ci(_share(qb[m], qb['argmax'], q_std_b))
            if site_shares is not None:
                r[f'share_{m}_site_mean'] = float(np.mean(site_shares[m]))
            r[f'share_{m}_defined'] = defined
            r[f'src_{m}'] = src.get(m, 'TEST bootstrap (Scorer resamples; fitted cut-points fixed)')
        r['B'], r['seed'], r['bootstrap_unit'] = B, seed, unit
        r['standardisation'] = 'APTOS test rows rescaled to the DEV grade shares of the site'
        return r

    for ds, d in per.items():
        extra = {'n_dev': d['n_dev'], 'n_test': d['n_test'],
                 **{f'dev_share_{k}': float(d['pi_s'][k]) for k in range(K)},
                 **{f'aptos_test_share_{k}': float(pi_a[k]) for k in range(K)},
                 **{f'cut_all_dev_c{j + 1}': float(v) for j, v in enumerate(d['c_dev'])},
                 **{f'cut_test_oracle_c{j + 1}': float(v) for j, v in enumerate(d['c_or'])}}
        rows.append(make_row(ds, [ds], d['q_std'], d['q_std_b'], d['q'], d['qb'], d['src'], d['unit'], extra))
        for b in range(B):
            long_rows.append({'tag': tag, 'dataset': ds, 'b': b, 'q_internal': q_int_b[b],
                              'q_internal_std': d['q_std_b'][b],
                              **{f'q_{m}': d['qb'][m][b] for m in ['argmax'] + labels if m in d['qb']}})
    if per and len(per) == len(heldout):
        sites = [s for s in DATASETS if s in per] + sorted(s for s in per if s not in DATASETS)
        common = [m for m in labels if all(m in per[s]['q'] for s in sites)]
        q = {m: float(np.mean([per[s]['q'][m] for s in sites])) for m in ['argmax'] + common}
        qb = {m: np.mean([per[s]['qb'][m] for s in sites], axis=0) for m in ['argmax'] + common}
        q_std = float(np.mean([per[s]['q_std'] for s in sites]))
        q_std_b = np.mean([per[s]['q_std_b'] for s in sites], axis=0)
        src = {m: '; '.join(sorted({per[s]['src'][m] for s in sites if m in per[s]['src']})) for m in common}
        src = {m: v for m, v in src.items() if v}
        site_shares = {m: [_share(per[s]['q'][m], per[s]['q']['argmax'], per[s]['q_std']) for s in sites]
                       for m in common}
        extra = {'n_dev': int(sum(per[s]['n_dev'] for s in sites)),
                 'n_test': int(sum(per[s]['n_test'] for s in sites))}
        rows.append(make_row('MEAN', sites, q_std, q_std_b, q, qb, src,
                             'mean over sites per resample index b (independent per-site TEST resamples; '
                             'one shared APTOS resample)', extra, site_shares))
        missing = [m for m in labels if m not in common and any(m in per[s]['q'] for s in sites)]
        if missing:
            notes.append((tag, 'MEAN', f'{missing}: not present for every site, no MEAN value'))
    elif per:
        notes.append((tag, 'MEAN', f'only {sorted(per)} of {heldout} analysed: no MEAN row'))
    return rows, long_rows


class _SuiteNotes:
    """Adapter: recalibration_suite helpers call notes.add(tag, dataset, method, note)."""

    def __init__(self, sink):
        self.sink = sink

    def add(self, tag, dataset, method, note, echo=False):
        self.sink.append((tag, dataset, f'{method}: {note}'))


def _guard(path, overwrite):
    if path and os.path.exists(path) and not overwrite:
        raise SystemExit(f'gap_decomposition: {path} exists; refusing to overwrite (pass --overwrite or choose '
                         'another --out / --draws_out)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', required=True, help='comma-separated run tags (main model: p3b_joint)')
    ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples (TEST and APTOS test)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--recal_summary', default=DEFAULT_SUMMARY,
                    help='recal_summary.csv with the head fine-tuning rows (optional; skipped when absent)')
    ap.add_argument('--head_preds_dir', default=DEFAULT_HEAD_PREDS,
                    help='stored head TEST predictions head_preds_<tag>_<ds>_n<n>.npz (optional)')
    ap.add_argument('--head_n', type=int, default=100, help='n of the few-label head fine-tuning row')
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--draws_out', default='', help='optional long-format file of the per-resample values')
    ap.add_argument('--overwrite', action='store_true', help='allow replacing existing output files')
    a = ap.parse_args(argv)
    _guard(a.out, a.overwrite)
    _guard(a.draws_out, a.overwrite)
    tags = [t.strip() for t in a.tags.split(',') if t.strip()]
    summ = None
    if a.recal_summary and os.path.isfile(a.recal_summary):
        summ = pd.read_csv(a.recal_summary)
        print(f'gap_decomposition: head fine-tuning rows read from {a.recal_summary} (when present)')
    else:
        print(f'gap_decomposition: note: {a.recal_summary} absent -> head fine-tuning shares skipped')
    head_dir = a.head_preds_dir if a.head_preds_dir and os.path.isdir(a.head_preds_dir) else ''
    notes, rows, long_rows = [], [], []
    for tag in tags:
        r, lr = analyse_tag(tag, a.B, a.seed, summ, head_dir, a.head_n, notes)
        rows += r
        long_rows += lr
    if not rows:
        raise SystemExit('gap_decomposition: no held-out dev/test predictions found for any tag')
    df = pd.DataFrame(rows)
    df['note'] = ['; '.join(n for t, d, n in notes if t == r['tag'] and d in (r['dataset'], '-'))
                  for _, r in df.iterrows()]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    df.round(6).to_csv(a.out, index=False)
    if a.draws_out:
        os.makedirs(os.path.dirname(a.draws_out) or '.', exist_ok=True)
        pd.DataFrame(long_rows).round(6).to_csv(a.draws_out, index=False)
    hc = f'share_head_ft_n{a.head_n}'

    def pct(r, c):
        return f'{100 * r[c]:.0f}%' if c in r.index and np.isfinite(r[c]) else 'n/a'

    def ival(r, c):
        lo, hi = r.get(c + '_lo', np.nan), r.get(c + '_hi', np.nan)
        return f' [{100 * lo:.0f}, {100 * hi:.0f}]' if np.isfinite(lo) and np.isfinite(hi) else ''

    print('\nHEADLINE (MEAN over sites, ratio of means: mean(q_m - q_argmax) / mean(gap_std)):')
    for _, r in df[df['dataset'] == 'MEAN'].iterrows():
        msg = (f'  {r["tag"]}: internal QWK {r["q_internal"]:.3f}, at the sites\' grade mix '
               f'{r["q_internal_std"]:.3f}; argmax {r["q_argmax"]:.3f}; standardised gap {r["gap_std"]:.3f} '
               f'[{r["gap_std_lo"]:.3f}, {r["gap_std_hi"]:.3f}]; recovered by all-DEV cut-points '
               f'{pct(r, "share_all_dev_cuts")}{ival(r, "share_all_dev_cuts")}')
        if hc in r.index:
            msg += f'; head fine-tuning n={a.head_n} {pct(r, hc)}{ival(r, hc)}'
        msg += f'; TEST-oracle cut-points (reporting only) {pct(r, "share_test_oracle_cuts")}'
        if not r['share_defined']:
            msg += '  [share_defined False: gap interval reaches 0, shares not interpretable]'
        print(msg)
    if not (df['dataset'] == 'MEAN').any():
        print('  (no MEAN row: not every held-out site was analysed)')
    show = ['tag', 'dataset', 'q_internal', 'q_internal_std', 'q_argmax', 'q_all_dev_cuts', 'q_test_oracle_cuts']
    show += [c for c in df.columns if c.startswith('q_head_ft') and not c.endswith(('_lo', '_hi'))]
    show += ['gap_std', 'gap_std_lo', 'share_defined']
    show += [c for c in df.columns if c.startswith('share_') and not c.endswith(('_lo', '_hi', '_site_mean',
                                                                                 '_defined'))]
    print('\nPer site (shares interpretable only where share_defined is True):')
    with pd.option_context('display.width', 240, 'display.max_columns', 40):
        print(df[[c for c in show if c in df.columns]].round(3).to_string(index=False))
    if notes:
        print(f'\n{len(notes)} notes:')
        for t, d, n in notes:
            print(f'  {t} {d}: {n}')
    print(f'written: {a.out}' + (f', {a.draws_out}' if a.draws_out else ''))


if __name__ == '__main__':
    main()
