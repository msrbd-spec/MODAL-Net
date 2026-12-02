"""Label-shift diagnostics for the MLLS / EM / BBSE prior estimates (review item C7a; CPU only, no network
is touched; the predictions are read exactly as tools/recalibration_suite.py reads them).

Question: when MLLS (EM after BCTS) puts (near-)zero mass on grade 0 at a site, is that a numerical
artefact of EM, or the true maximum-likelihood solution of a label-shift model whose assumption
(class-conditional invariance, p_target(x | y) = p_source(x | y)) is violated? The tool gives the evidence for
three statements:
  (a) EM convergence: iterations, final step, log-likelihood (diagnostic runs up to --max_iter 100000
      iterations; the suite's own 1000-iteration call is reported as suite_call_*), and the solution reached
      from many starts
      (source prior, uniform, true DEV prior and --n_dirichlet Dirichlet(1) starts, fixed seed); all starts
      equal within --same_tol (default 1e-4)? A direct constrained optimiser (SLSQP on the simplex) gives an
      independent MLE, and the KKT gradient g_k = dLL/dpi_k (= 1 on the support of the MLE, <= 1 where
      pi_k = 0) certifies a boundary solution: g_0 < 1 at pi_0 = 0 means that moving mass back to grade 0
      LOWERS the likelihood.
  (b) Log-likelihood at the MLE against the log-likelihood at the true DEV grade shares (and at the source
      prior), LL = mean_i log sum_k P_ik pi_k / pi_src_k (label_shift.mlls_loglik), with the likelihood-
      ratio statistic 2 N (LL_mle - LL_dev) and its chi2(K-1) p-value (approximate: boundary parameter, and
      the DEV shares are the empirical shares of the same images).
  (c) Class-conditional check (the label-shift assumption itself): M[j, k] = mean calibrated P(grade k)
      over images whose TRUE grade is j, on the site's DEV split against the APTOS out-of-fold (OOF)
      predictions on which BCTS was fitted. Under pure label shift M_dev = M_oof (p(x | y) is unchanged, so
      E[P_s(k | x) | y = j] is unchanged). Bootstrap 95 % interval of M_dev - M_oof (DEV: cluster-level with
      the `group` column of splits/external/<ds>_dev.csv, else image level; OOF: image level; independent
      resamples, --B, fixed seed). Key cell: P(grade 1 | true grade 0). Residual of the label-shift model at
      the true DEV prior: mean_dev P - sum_j dev_share_j M_oof[j, :] (what EM has to explain by moving pi).
Also: BCTS fit (T, b, converged, NLL) with the OOF NLL / ECE before (temperature-scaled) and after BCTS;
the BBSE soft-confusion condition number; the full prior vectors (MLLS, EM-raw, BBSE with bootstrap
intervals, and the DEV shares) copied from the recalibration suite's prevalence_estimates.csv.

Estimators analysed: mlls_bcts (EM on BCTS-calibrated DEV probabilities) and em_raw (EM on the temperature-
scaled DEV probabilities), both with pi_src = APTOS OOF grade shares, as in recalibration_suite.analyse_tag.
Only DEV images are used (DEV labels for the diagnostics only, never for an estimate). TEST files are opened
only to recover the temperature exactly as the suite does (their probabilities; no TEST label is read).

Inputs (server paths relative to the repo root):
  results/phase*/<tag>/oof.npz, summary.csv, predictions_<ds>_{dev,test}.npz   (required per tag)
  splits/external/<ds>_dev.csv  (optional: `group` column for the cluster bootstrap)
  results/master/recal/prevalence_estimates.csv  (optional, --prev_csv: prior vectors with intervals)
Outputs (--out_dir, default results/master/ls_diag; a new folder, nothing else is written):
  ls_diagnostics.csv     one row per (tag, dataset, estimator in mlls_bcts / em_raw): EM (iterations,
                         converged, final step, LL), multi-start (n_starts, n_starts_converged, max_dev_starts,
                         starts_agree), direct MLE + KKT gradient kkt_g_k, kkt_ok, mle_confirmed (direct MLE
                         within same_tol AND KKT hold), suite_call_* (the suite's 1000-iteration EM), LL at
                         MLE / DEV prior / source
                         prior with the LR statistic, boundary_grades (pi_hat < 1e-3), key class-conditional
                         cell p1_given0_{oof,dev,diff,lo,hi}, residual of the model at the DEV prior, the
                         source-calibration check src_mean_prob_vs_pi_src_l1, BCTS and BBSE (cond) columns,
                         suite_pi_max_abs_diff (vs prevalence_estimates.csv)
  em_starts.csv          one row per EM start (pi reached, iterations, converged, LL, dev_from_default =
                         max_k |pi_start - pi_default|, pi_default = EM from pi_src as in the suite)
  class_conditional.csv  M_oof, M_dev, difference and interval per (tag, dataset, prob, true j, grade k);
                         prob = bcts (BCTS-calibrated, used by MLLS/BBSE-Bayes) or temp (used by EM-raw)
  prior_vectors.csv      the prevalence_estimates.csv rows of mlls_bcts, em_raw, bbse, source_prior and
                         dev_labels_oracle (TEST-share columns dropped); skipped with a note when absent
  ls_notes.csv           everything skipped and why

Usage:
  env/bin/python tools/label_shift_diagnostics.py --tags p3b_joint --out_dir results/master/ls_diag
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import label_shift as ls  # noqa: E402
from src.evaluation.metrics import ece as _ece  # noqa: E402
from src.evaluation.metrics import nll as _nll  # noqa: E402
from src.utils.config import find_exp  # noqa: E402
from tools.adaptation_curve import DATASETS  # noqa: E402
from tools.recalibration_suite import Notes as _SuiteNotes  # noqa: E402
from tools.recalibration_suite import _load_file, _pred_path, _split_groups, load_source  # noqa: E402

K = 5
ESTIMATORS = ('mlls_bcts', 'em_raw')
PRIOR_ESTIMATORS = ('mlls_bcts', 'em_raw', 'bbse', 'source_prior', 'dev_labels_oracle')
BOUNDARY = 1e-3                  # a grade whose estimated mass is below this is reported as "at the boundary"
DIAG_MAX_ITER = 100000           # EM iterations of the diagnostic runs (mlls_em's own default stays 1000)
ZERO_MASS = 1e-6                 # KKT check: grades below this mass are treated as zero-mass (g_k <= 1 + tol)


class Notes(_SuiteNotes):
    """The suite's note collector (the suite's loaders write into it), echoing with this tool's name."""

    def add(self, tag, dataset, method, note, echo=False):
        self.rows.append({'tag': tag, 'dataset': dataset, 'method': method, 'note': note})
        if echo:
            print(f'label_shift_diagnostics: {tag} {dataset} {method}: {note}')


# ---------------------------------------------------------------------------
# Pure functions (tested on synthetic data)
# ---------------------------------------------------------------------------

def kkt_gradient(P, pi_src, pi):
    """g_k = d LL / d pi_k = mean_i (P_ik / pi_src_k) / sum_j P_ij pi_j / pi_src_j  (LL = ls.mlls_loglik).

    sum_k pi_k g_k = 1, so at the MLE on the simplex g_k = 1 where pi_k > 0 and g_k <= 1 where pi_k = 0.
    The EM update is pi_k <- pi_k g_k (its fixed points satisfy pi_k (g_k - 1) = 0)."""
    P = ls._as_prob(P)
    inv = 1.0 / np.clip(ls._as_simplex(pi_src), ls.EPS, None)
    r = np.clip(ls._as_simplex(pi), ls.EPS, None) * inv
    s = np.clip(P @ r, ls.EPS, None)
    return (P * inv[None, :] / s[:, None]).mean(0)


def kkt_ok(g, pi, tol=1e-4, support_tol=ZERO_MASS):
    """KKT conditions of the simplex-constrained MLE: |g_k - 1| <= tol where pi_k >= support_tol (positive
    mass) and g_k <= 1 + tol where pi_k < support_tol (zero mass)."""
    g, pi = np.asarray(g, float), np.asarray(pi, float)
    on = pi >= support_tol
    return bool(np.all(np.abs(g[on] - 1.0) <= tol) and np.all(g[~on] <= 1.0 + tol))


def kkt_violation(g, pi, support_tol=ZERO_MASS):
    """max(max_k (g_k - 1), max over the support pi_k > support_tol of |g_k - 1|); ~0 at the MLE."""
    g, pi = np.asarray(g, float), np.asarray(pi, float)
    v = float(np.max(g - 1.0))
    on = pi > support_tol
    if on.any():
        v = max(v, float(np.max(np.abs(g[on] - 1.0))))
    return max(v, 0.0)


def direct_mle(P, pi_src, x0=None):
    """MLE of the label-shift prior by a direct constrained optimiser (SLSQP, bounds [0, 1], sum 1, analytic
    gradient), independent of EM. Returns (pi, LL, success)."""
    P = ls._as_prob(P)
    Kc = P.shape[1]
    inv = 1.0 / np.clip(ls._as_simplex(pi_src), ls.EPS, None)
    A = P * inv[None, :]

    def f(x):
        s = np.clip(A @ np.clip(x, 0.0, None), ls.EPS, None)
        return -float(np.log(s).mean()), -(A / s[:, None]).mean(0)

    x0 = np.full(Kc, 1.0 / Kc) if x0 is None else ls._as_simplex(x0)
    res = minimize(f, x0, jac=True, method='SLSQP', bounds=[(0.0, 1.0)] * Kc,
                   constraints=[{'type': 'eq', 'fun': lambda x: x.sum() - 1.0, 'jac': lambda x: np.ones(Kc)}],
                   options={'ftol': 1e-15, 'maxiter': 2000})
    pi = ls._as_simplex(res.x)
    return pi, ls.mlls_loglik(P, pi_src, pi), bool(res.success)


def em_starts(K_, pi_src, dev_shares, n_dirichlet, rng):
    """[(name, start)]: source prior, uniform, true DEV prior, then n_dirichlet Dirichlet(1) draws."""
    out = [('source_prior', ls._as_simplex(pi_src)), ('uniform', np.full(K_, 1.0 / K_))]
    if dev_shares is not None:
        out.append(('dev_prior', ls._as_simplex(dev_shares)))
    out += [(f'dirichlet_{i:02d}', rng.dirichlet(np.ones(K_))) for i in range(int(n_dirichlet))]
    return out


def multistart_em(P, pi_src, starts, max_iter=DIAG_MAX_ITER, tol=1e-8):
    """EM from every start. Returns (rows, solutions (S, K))."""
    rows, sols = [], []
    for name, s in starts:
        pi, _, info = ls.mlls_em(P, pi_src, max_iter=max_iter, tol=tol, init=s, return_info=True)
        sols.append(pi)
        path = info['loglik_path']
        rows.append({'start': name, **{f'start_{k}': float(v) for k, v in enumerate(s)},
                     **{f'pi_{k}': float(v) for k, v in enumerate(pi)}, 'iterations': info['iterations'],
                     'converged': info['converged'], 'final_step': info['final_step'], 'loglik': float(path[-1]),
                     'loglik_start': float(path[0]),
                     'monotone': bool(np.all(np.diff(path) >= -1e-10 * max(1.0, abs(path[-1]))))})
    return rows, np.array(sols)


def class_conditional(P, y, K_=K):
    """M[j, k] = mean of P[:, k] over images with true grade j (NaN row when grade j is absent); counts."""
    P, y = np.asarray(P, float), np.asarray(y, int)
    n = np.bincount(y, minlength=K_)[:K_].astype(float)
    Y = np.eye(K_)[y]
    with np.errstate(invalid='ignore', divide='ignore'):
        M = (Y.T @ P) / n[:, None]
    M[n == 0] = np.nan
    return M, n.astype(int)


def _boot_M(P, y, idx_list, K_=K):
    """(B, K, K) class-conditional matrices on the given resamples (multiplicity weights)."""
    Y = np.eye(K_)[np.asarray(y, int)]
    out = np.empty((len(idx_list), K_, K_))
    for b, idx in enumerate(idx_list):
        w = np.bincount(idx, minlength=len(y)).astype(float)
        n = (Y * w[:, None]).sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            M = ((Y * w[:, None]).T @ P) / n[:, None]
        M[n == 0] = np.nan
        out[b] = M
    return out


def class_conditional_shift(P_src, y_src, P_dev, y_dev, B, rng, dev_groups=None, alpha=0.05):
    """M_oof, M_dev, M_dev - M_oof and percentile intervals of the difference (independent bootstrap of the
    DEV images - cluster level with dev_groups - and of the OOF images). Returns a dict of (K, K) arrays."""
    M_s, n_s = class_conditional(P_src, y_src)
    M_d, n_d = class_conditional(P_dev, y_dev)
    out = {'M_oof': M_s, 'M_dev': M_d, 'diff': M_d - M_s, 'n_oof': n_s, 'n_dev': n_d,
           'lo': np.full((K, K), np.nan), 'hi': np.full((K, K), np.nan), 'B': int(B), 'unit': 'none (B = 0)'}
    if B >= 2:
        idx_d, unit = ls.bootstrap_indices(len(y_dev), B, rng, dev_groups)
        idx_s, _ = ls.bootstrap_indices(len(y_src), B, rng)
        D = _boot_M(P_dev, y_dev, idx_d) - _boot_M(P_src, y_src, idx_s)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # all-NaN cells (grade absent) stay NaN
            out['lo'], out['hi'] = np.nanpercentile(D, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
        out['unit'] = unit
    return out


def model_residual(P_dev, M_src, dev_shares):
    """mean_dev P - sum_j dev_share_j M_src[j, :]: the part of the mean DEV posterior that the label-shift
    model cannot reproduce at the TRUE DEV prior (absent source grades contribute nothing)."""
    M = np.nan_to_num(np.asarray(M_src, float))
    return np.asarray(P_dev, float).mean(0) - np.asarray(dev_shares, float) @ M


def diagnose_prior(P, pi_src, dev_shares, n_dirichlet=20, rng=None, max_iter=DIAG_MAX_ITER, tol=1e-8,
                   same_tol=1e-4, kkt_tol=1e-4):
    """Every EM / likelihood diagnostic of one (site, estimator). P calibrated to pi_src. Returns
    (summary dict, per-start rows).

    pi_hat = EM from pi_src run for up to max_iter (default 100000) iterations: the diagnostic reference.
    pi_suite = the suite's own call mlls_em(P, pi_src) (mlls_em defaults, 1000 iterations), reported next to
    it (suite_call_*), because at a boundary MLE EM converges slowly and may stop at 1000 iterations before
    the step tolerance is met. Statements supported by the columns:
      n_starts_converged  starts whose EM step fell below tol within max_iter ("EM converged")
      starts_agree        max deviation between the solutions of all starts < same_tol
      mle_confirmed       the direct SLSQP MLE is within same_tol of pi_hat AND the KKT conditions hold
                          at pi_hat (kkt_ok, tolerance kkt_tol): pi_hat is the maximum-likelihood solution
    """
    rng = np.random.default_rng(0) if rng is None else rng
    N = len(P)
    pi_suite, _, info_s = ls.mlls_em(P, pi_src, return_info=True)        # exactly the suite's call
    pi, _, info = ls.mlls_em(P, pi_src, max_iter=max_iter, tol=tol, return_info=True)
    pi_src = ls._as_simplex(pi_src)
    starts = em_starts(P.shape[1], pi_src, dev_shares, n_dirichlet, rng)
    rows, sols = multistart_em(P, pi_src, starts, max_iter=max_iter, tol=tol)
    for x, s in zip(rows, sols):
        x['dev_from_default'] = float(np.abs(s - pi).max())
    max_dev = float(np.abs(sols - pi[None, :]).max())
    pi_d, ll_d, ok_d = direct_mle(P, pi_src)
    ll_mle = ls.mlls_loglik(P, pi_src, pi)
    g = kkt_gradient(P, pi_src, pi)
    max_dev_direct = float(np.abs(pi_d - pi).max())
    k_ok = kkt_ok(g, pi, kkt_tol)
    r = {'n_images': int(N), **{f'pi_src_{k}': float(v) for k, v in enumerate(pi_src)},
         **{f'pi_hat_{k}': float(v) for k, v in enumerate(pi)},
         **{f'pi_suite_{k}': float(v) for k, v in enumerate(pi_suite)},
         'suite_call_iterations': info_s['iterations'], 'suite_call_converged': info_s['converged'],
         'suite_call_final_step': info_s['final_step'], 'suite_call_vs_pi_hat': float(np.abs(pi_suite - pi).max()),
         'em_max_iter': int(max_iter),
         'em_iterations': info['iterations'], 'em_converged': info['converged'], 'em_final_step': info['final_step'],
         'em_loglik_monotone': bool(np.all(np.diff(info['loglik_path']) >= -1e-10 * max(1.0, abs(ll_mle)))),
         'll_mle': ll_mle, 'll_src': ls.mlls_loglik(P, pi_src, pi_src),
         'n_starts': len(rows), 'n_starts_converged': int(sum(x['converged'] for x in rows)),
         'max_dev_starts': max_dev, 'starts_agree': bool(max_dev < same_tol),
         'all_starts_same': bool(max_dev < same_tol), 'same_tol': same_tol,
         **{f'pi_direct_{k}': float(v) for k, v in enumerate(pi_d)}, 'direct_success': ok_d, 'll_direct': ll_d,
         'max_dev_direct': max_dev_direct, 'll_direct_minus_em': ll_d - ll_mle,
         **{f'kkt_g_{k}': float(v) for k, v in enumerate(g)}, 'kkt_violation': kkt_violation(g, pi),
         'kkt_ok': k_ok, 'kkt_tol': kkt_tol, 'mle_confirmed': bool(max_dev_direct < same_tol and k_ok),
         'min_pi_hat': float(pi.min()), 'argmin_pi_hat': int(pi.argmin()),
         'boundary_grades': ','.join(str(k) for k in np.flatnonzero(pi < BOUNDARY))}
    if dev_shares is not None:
        dev = ls._as_simplex(dev_shares)
        ll_dev = ls.mlls_loglik(P, pi_src, dev)
        lr = max(2.0 * N * (ll_mle - ll_dev), 0.0)
        r.update({**{f'dev_share_{k}': float(v) for k, v in enumerate(dev)}, 'll_dev': ll_dev,
                  'll_mle_minus_dev': ll_mle - ll_dev, 'lr_stat_vs_dev': lr,
                  'lr_p_vs_dev': float(chi2.sf(lr, len(dev) - 1)), 'tv_hat_vs_dev': ls.tv_distance(pi, dev),
                  **{f'kkt_g_at_dev_{k}': float(v) for k, v in enumerate(kkt_gradient(P, pi_src, dev))}})
    return r, rows


def bcts_diagnostics(P_src, y_src, bcts):
    """BCTS parameters and the OOF NLL / ECE before (temperature-scaled input) and after BCTS."""
    Pb = ls.apply_bcts(P_src, bcts)
    y = np.asarray(y_src, int)
    return {'bcts_T': float(bcts['T']), **{f'bcts_b_{k}': float(v) for k, v in enumerate(bcts['b'])},
            'bcts_converged': bool(bcts['converged']), 'bcts_nll': float(bcts['nll']),
            'oof_nll_temp': _nll(P_src, y), 'oof_nll_bcts': _nll(Pb, y),
            'oof_ece_temp': _ece(P_src, y), 'oof_ece_bcts': _ece(Pb, y),
            'oof_mean_prob_vs_shares_l1_bcts': float(np.abs(Pb.mean(0) - ls.class_shares(y, P_src.shape[1])).sum())}


# ---------------------------------------------------------------------------
# Loading (the suite's loaders)
# ---------------------------------------------------------------------------

def _heldout_sets(exp_dir, datasets=None):
    from src.evaluation.tables import _train_sources_of
    summ = pd.read_csv(os.path.join(exp_dir, 'summary.csv')).iloc[0].to_dict()
    src = _train_sources_of(summ, exp_dir)
    return [d for d in (datasets or DATASETS) if d not in src]


def load_tag(tag, notes, datasets=None):
    """{'exp_dir', 'src' (load_source dict), 'sites': {ds: (ids_dev, y_dev, P_dev)}} or None. TEST files are
    read for their probabilities only (temperature recovery as in the suite); their labels are discarded."""
    try:
        exp_dir = find_exp(tag)
    except FileNotFoundError as e:
        notes.add(tag, '-', '-', str(e), echo=True)
        return None
    sites, raw_pairs = {}, []
    for ds in _heldout_sets(exp_dir, datasets):
        pd_, pt_ = _pred_path(exp_dir, ds, 'dev'), _pred_path(exp_dir, ds, 'test')
        if pd_ is None or pt_ is None:
            notes.add(tag, ds, '-', 'no dev/test predictions: dataset skipped', echo=True)
            continue
        dev = _load_file(pd_)
        test = _load_file(pt_)
        raw_pairs += [(dev[3], dev[2]), (test[3], test[2])]
        sites[ds] = dev[:3]
        del test
    if not sites:
        notes.add(tag, '-', '-', 'no held-out site with predictions', echo=True)
        return None
    src = load_source(exp_dir, tag, raw_pairs, notes)
    if src is None:
        return None
    return {'exp_dir': exp_dir, 'src': src, 'sites': sites}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def analyse(tag, a, notes):
    D = load_tag(tag, notes, a.datasets)
    if D is None:
        return [], [], []
    src = D['src']
    bcts = ls.fit_bcts(src['P'], src['y'])
    if not bcts['converged']:
        notes.add(tag, 'aptos_oof', 'bcts', 'L-BFGS-B did not report convergence (parameters still used)')
    bd = bcts_diagnostics(src['P'], src['y'], bcts)
    P_src_b = ls.apply_bcts(src['P'], bcts)
    diag, starts, cc = [], [], []
    for ds, (ids, y, P) in D['sites'].items():
        dev_sh = ls.class_shares(y, K)
        groups, unit = _split_groups(ds, ids, 'dev', tag, notes, what='class_conditional_bootstrap')
        pi_bbse, info_b = ls.bbse(src['P'], src['y'], P, return_info=True)
        views = {'mlls_bcts': (ls.apply_bcts(P, bcts), P_src_b, 'bcts'), 'em_raw': (P, src['P'], 'temp')}
        ccs = {}
        for prob in ('bcts', 'temp'):
            Pd, Ps = (views['mlls_bcts'] if prob == 'bcts' else views['em_raw'])[:2]
            rng = np.random.default_rng([a.seed, sum(map(ord, ds)), 404 if prob == 'bcts' else 405])
            c = class_conditional_shift(Ps, src['y'], Pd, y, a.B, rng, groups)
            ccs[prob] = c
            for j in range(K):
                for k in range(K):
                    cc.append({'tag': tag, 'dataset': ds, 'prob': prob, 'true_grade': j, 'grade': k,
                               'n_oof': int(c['n_oof'][j]), 'n_dev': int(c['n_dev'][j]),
                               'p_oof': c['M_oof'][j, k], 'p_dev': c['M_dev'][j, k], 'diff': c['diff'][j, k],
                               'diff_lo': c['lo'][j, k], 'diff_hi': c['hi'][j, k], 'B': c['B'],
                               'bootstrap_unit': c['unit']})
        for est in ESTIMATORS:
            Pd, Ps, prob = views[est]
            rng = np.random.default_rng([a.seed, sum(map(ord, ds)), 303, ESTIMATORS.index(est)])
            r, rows = diagnose_prior(Pd, src['pi'], dev_sh, a.n_dirichlet, rng, a.max_iter, a.tol, a.same_tol,
                                     a.kkt_tol)
            c = ccs[prob]
            res = model_residual(Pd, c['M_oof'], dev_sh)
            out = {'tag': tag, 'dataset': ds, 'estimator': est, 'prob': prob, **r,
                   'p1_given0_oof': c['M_oof'][0, 1], 'p1_given0_dev': c['M_dev'][0, 1],
                   'p1_given0_diff': c['diff'][0, 1], 'p1_given0_lo': c['lo'][0, 1], 'p1_given0_hi': c['hi'][0, 1],
                   'p0_given0_oof': c['M_oof'][0, 0], 'p0_given0_dev': c['M_dev'][0, 0],
                   'max_abs_cc_diff': float(np.nanmax(np.abs(c['diff']))),
                   'n_cc_cells_excluding_0': int(np.sum((c['lo'] > 0) | (c['hi'] < 0))),
                   **{f'resid_at_dev_{k}': float(v) for k, v in enumerate(res)},
                   'resid_at_dev_l1': float(np.abs(res).sum()), 'cc_bootstrap_unit': c['unit'],
                   # EM prerequisite: the probabilities are calibrated to pi_src on the source (mean OOF
                   # probability = OOF grade shares); a large value makes EM misspecified even without shift
                   'src_mean_prob_vs_pi_src_l1': float(np.abs(Ps.mean(0) - src['pi']).sum()),
                   **bd, 'bbse_cond': info_b['cond'], 'bbse_degenerate': info_b['degenerate'],
                   **{f'bbse_pi_{k}': float(v) for k, v in enumerate(pi_bbse)}}
            diag.append(out)
            for x in rows:
                starts.append({'tag': tag, 'dataset': ds, 'estimator': est, **x})
            if r['n_starts_converged'] < r['n_starts']:
                notes.add(tag, ds, est, f'{r["n_starts"] - r["n_starts_converged"]} of {r["n_starts"]} EM starts '
                          f'stopped at max_iter={a.max_iter} before the step fell below tol={a.tol} (do not write '
                          f'"EM converged"; use starts_agree / mle_confirmed)')
            if not r['suite_call_converged']:
                notes.add(tag, ds, est, f'the suite call (1000 iterations) stopped before tol; its estimate differs '
                          f'from the {a.max_iter}-iteration EM by {r["suite_call_vs_pi_hat"]:.1e}')
    return diag, starts, cc


def prior_vectors(prev_csv, tags, notes):
    if not prev_csv or not os.path.isfile(prev_csv):
        notes.add(','.join(tags), '-', 'prior_vectors', f'{prev_csv} not found: prior_vectors.csv not written',
                  echo=True)
        return None
    d = pd.read_csv(prev_csv)
    d = d[d['tag'].isin(tags) & d['estimator'].isin(PRIOR_ESTIMATORS)]
    return d[[c for c in d.columns if not c.startswith(('test_share_', 'l1_vs_test', 'tv_vs_test'))]]


def _check_against_suite(diag, pv, notes, atol=2e-6):
    """pi_suite of this tool (the suite's own mlls_em call) vs the suite's rounded (6 dp) estimates."""
    if pv is None or not len(diag):
        return
    look = {(r['tag'], r['dataset'], r['estimator']): r for _, r in pv.iterrows()}
    for r in diag:
        s = look.get((r['tag'], r['dataset'], r['estimator']))
        if s is None or not all(f'pi_hat_{k}' in s for k in range(K)):
            r['suite_pi_max_abs_diff'] = np.nan
            continue
        d = max(abs(r[f'pi_suite_{k}'] - float(s[f'pi_hat_{k}'])) for k in range(K))
        r['suite_pi_max_abs_diff'] = d
        if d > atol:
            notes.add(r['tag'], r['dataset'], r['estimator'], f'pi_hat differs from prevalence_estimates.csv by '
                      f'{d:.2e} (different predictions / temperature than the suite run?)', echo=True)


def _fmt(v):
    return '[' + ' '.join(f'{x:.3f}' for x in v) + ']'


def verdict(r):
    """One accurate sentence on convergence / agreement / MLE confirmation for one (site, estimator)."""
    n, c = r['n_starts'], r['n_starts_converged']
    kind = 'boundary' if r['boundary_grades'] not in ('', None) else 'interior'
    s = (f"all {n} starts agree (max dev {r['max_dev_starts']:.1e})" if r['starts_agree']
         else f"starts DISAGREE (max dev {r['max_dev_starts']:.1e} >= {r['same_tol']:g})")
    s += (f"; all {n} met the EM tolerance within {r['em_max_iter']} iterations" if c == n
          else f"; only {c}/{n} met the EM tolerance within {r['em_max_iter']} iterations (EM not converged)")
    s += (f"; direct optimiser and KKT confirm the {kind} MLE" if r['mle_confirmed']
          else f"; MLE NOT confirmed (direct optimiser dev {r['max_dev_direct']:.1e}, KKT ok={r['kkt_ok']})")
    return s


def print_summary(diag):
    print('\nlabel_shift_diagnostics: summary (DEV split of each held-out site)')
    for r in diag:
        pi = [r[f'pi_hat_{k}'] for k in range(K)]
        dev = [r[f'dev_share_{k}'] for k in range(K)]
        print(f"  {r['tag']} {r['dataset']:9s} {r['estimator']:9s} pi_hat {_fmt(pi)}  DEV {_fmt(dev)}")
        print(f"      verdict: {verdict(r)}")
        print(f"      EM from pi_src: {r['em_iterations']} it, converged={r['em_converged']}, final step "
              f"{r['em_final_step']:.1e}; suite call (1000 it) converged={r['suite_call_converged']}, differs by "
              f"{r['suite_call_vs_pi_hat']:.1e}; direct optimiser max |diff| {r['max_dev_direct']:.1e}; "
              f"KKT violation {r['kkt_violation']:.1e}")
        bnd = r['boundary_grades']
        print(f"      LL(MLE) - LL(DEV prior) = {r['ll_mle_minus_dev']:.4f} per image (LR {r['lr_stat_vs_dev']:.1f},"
              f" p {r['lr_p_vs_dev']:.2g}); boundary grades: {bnd or 'none'}"
              + (f"; g_0 at the MLE = {r['kkt_g_0']:.3f} (<1: more grade-0 mass lowers the likelihood)"
                 if '0' in bnd.split(',') else ''))
        print(f"      P(grade 1 | true grade 0): OOF {r['p1_given0_oof']:.3f}, DEV {r['p1_given0_dev']:.3f}, diff "
              f"{r['p1_given0_diff']:+.3f} [{r['p1_given0_lo']:+.3f}, {r['p1_given0_hi']:+.3f}]; "
              f"{r['n_cc_cells_excluding_0']} of 25 class-conditional cells differ (interval excludes 0); "
              f"BBSE cond {r['bbse_cond']:.1f}")
    if diag:
        r = diag[0]
        print(f"  BCTS ({r['tag']}): T {r['bcts_T']:.3f}, converged {r['bcts_converged']}, OOF NLL "
              f"{r['oof_nll_temp']:.4f} -> {r['oof_nll_bcts']:.4f}, OOF ECE {r['oof_ece_temp']:.4f} -> "
              f"{r['oof_ece_bcts']:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', required=True, help='comma-separated run tags, e.g. p3b_joint')
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'ls_diag'))
    ap.add_argument('--datasets', default='',
                    help='comma-separated held-out datasets (default: messidor,ddr,deepdrid,idrid minus the run\'s '
                         'training sources); a new name is read from predictions_<ds>_{dev,test}.npz')
    ap.add_argument('--prev_csv', default=os.path.join('results', 'master', 'recal', 'prevalence_estimates.csv'),
                    help='prevalence_estimates.csv of the recalibration suite (optional)')
    ap.add_argument('--n_dirichlet', type=int, default=20, help='Dirichlet(1) EM starts per site and estimator')
    ap.add_argument('--same_tol', type=float, default=1e-4, help='max |pi_s - pi_ref| for "same solution"')
    ap.add_argument('--max_iter', type=int, default=DIAG_MAX_ITER,
                    help='EM iterations of the diagnostic runs (default 100000; the suite itself uses 1000, '
                         'reported separately as suite_call_*)')
    ap.add_argument('--kkt_tol', type=float, default=1e-4, help='tolerance of the KKT check (mle_confirmed)')
    ap.add_argument('--tol', type=float, default=1e-8, help='EM step tolerance (suite default 1e-8)')
    ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples of the class-conditional check')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    tags = [t.strip() for t in a.tags.split(',') if t.strip()]
    a.datasets = [d.strip() for d in a.datasets.split(',') if d.strip()] or None
    out = os.path.abspath(a.out_dir)
    if a.prev_csv and os.path.abspath(os.path.dirname(a.prev_csv)) == out:
        print(f'label_shift_diagnostics: --out_dir {a.out_dir} is the folder of --prev_csv; choose a new folder')
        sys.exit(2)
    notes = Notes()
    diag, starts, cc = [], [], []
    for tag in tags:
        d, s, c = analyse(tag, a, notes)
        diag += d
        starts += s
        cc += c
        print(f'label_shift_diagnostics: {tag}: {len({r["dataset"] for r in d})} held-out sites analysed', flush=True)
    if not diag:
        print('label_shift_diagnostics: nothing analysed (see messages above)')
        sys.exit(1)
    pv = prior_vectors(a.prev_csv, tags, notes)
    _check_against_suite(diag, pv, notes)
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(diag).to_csv(os.path.join(a.out_dir, 'ls_diagnostics.csv'), index=False, float_format='%.10g')
    pd.DataFrame(starts).to_csv(os.path.join(a.out_dir, 'em_starts.csv'), index=False, float_format='%.10g')
    pd.DataFrame(cc).to_csv(os.path.join(a.out_dir, 'class_conditional.csv'), index=False, float_format='%.10g')
    written = ['ls_diagnostics.csv', 'em_starts.csv', 'class_conditional.csv']
    if pv is not None:
        pv.to_csv(os.path.join(a.out_dir, 'prior_vectors.csv'), index=False)
        written.append('prior_vectors.csv')
    pd.DataFrame(notes.rows, columns=['tag', 'dataset', 'method', 'note']).to_csv(
        os.path.join(a.out_dir, 'ls_notes.csv'), index=False)
    written.append('ls_notes.csv')
    print_summary(diag)
    if notes.rows:
        print(f'\n{len(notes.rows)} notes -> {a.out_dir}/ls_notes.csv')
    print(f'written: {a.out_dir}/' + ', '.join(written))


if __name__ == '__main__':
    main()
