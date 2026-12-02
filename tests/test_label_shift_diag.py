"""Label-shift diagnostics (review item C7a): mlls_em(return_info=True) in src/evaluation/label_shift.py and
tools/label_shift_diagnostics.py (pure functions + end to end on a fabricated run). Synthetic data only."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation import label_shift as ls
from src.evaluation.metrics import apply_temperature
from tools import label_shift_diagnostics as lsd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, 'tools', 'label_shift_diagnostics.py')
SUITE = os.path.join(ROOT, 'tools', 'recalibration_suite.py')
K = 5
MU, SD = np.arange(K, dtype=float), 0.7
PI_SRC = np.array([0.50, 0.10, 0.20, 0.10, 0.10])
PI_TGT = np.array([0.40, 0.15, 0.25, 0.10, 0.10])
TRAIN_PRIOR = np.array([0.30, 0.20, 0.20, 0.15, 0.15])


def _simulate(pi, n, rng, shift0=0.0, T=1.5):
    """Scores N(k, SD) given grade k; grade-0 images shifted by `shift0` (conditional shift when > 0: no-DR
    images look like grade 1). Posterior of a classifier trained at TRAIN_PRIOR, temperature T."""
    y = rng.choice(K, size=n, p=pi)
    s = rng.normal(MU[y], SD)
    s[y == 0] += shift0
    z = (-(s[:, None] - MU[None]) ** 2 / (2 * SD * SD) + np.log(TRAIN_PRIOR)) / T
    z -= z.max(1, keepdims=True)
    P = np.exp(z)
    return y, P / P.sum(1, keepdims=True)


def _calibrated(rng, n_src=5000, n_tgt=5000, shift0=0.0):
    ys, Ps = _simulate(PI_SRC, n_src, rng)
    yt, Pt = _simulate(PI_TGT, n_tgt, rng, shift0=shift0)
    bcts = ls.fit_bcts(Ps, ys)
    return ys, ls.apply_bcts(Ps, bcts), yt, ls.apply_bcts(Pt, bcts), ls.class_shares(ys)


# ---------------------------------------------------------------------------
# mlls_em(return_info=True)
# ---------------------------------------------------------------------------

def test_mlls_em_return_info_leaves_default_output_unchanged():
    rng = np.random.default_rng(0)
    _, _, _, Pt, pi_s = _calibrated(rng, 2000, 1500)
    for kw in ({}, {'init': np.full(K, 0.2)}, {'max_iter': 3}, {'tol': 1e-3}):
        pi0, Q0 = ls.mlls_em(Pt, pi_s, **kw)
        pi1, Q1, info = ls.mlls_em(Pt, pi_s, return_info=True, **kw)
        assert np.array_equal(pi0, pi1) and np.array_equal(Q0, Q1)
        path = info['loglik_path']
        assert len(path) == info['iterations'] + 1
        assert np.all(np.diff(path) >= -1e-12)                          # EM ascent property
        assert abs(path[-1] - ls.mlls_loglik(Pt, pi_s, pi1)) < 1e-12
        assert info['converged'] == (info['final_step'] < kw.get('tol', 1e-8))
    assert ls.mlls_em(Pt, pi_s, max_iter=3, return_info=True)[2]['iterations'] == 3
    pi, _, info = ls.mlls_em(Pt, pi_s, max_iter=0, return_info=True)
    assert np.allclose(pi, pi_s) and info['iterations'] == 0 and not info['converged']
    assert np.isnan(info['final_step']) and len(info['loglik_path']) == 1


def test_mlls_loglik_concave_maximum_at_em_fixed_point():
    rng = np.random.default_rng(1)
    _, _, _, Pt, pi_s = _calibrated(rng, 2000, 1500)
    pi = ls.mlls_em(Pt, pi_s, tol=1e-12, max_iter=20000)[0]
    ll = ls.mlls_loglik(Pt, pi_s, pi)
    for _ in range(30):
        q = rng.dirichlet(np.ones(K))
        assert ls.mlls_loglik(Pt, pi_s, q) <= ll + 1e-10
        assert ls.mlls_loglik(Pt, pi_s, 0.5 * (q + pi)) >= 0.5 * (ls.mlls_loglik(Pt, pi_s, q) + ll) - 1e-12


# ---------------------------------------------------------------------------
# pure functions of the tool
# ---------------------------------------------------------------------------

def test_pure_label_shift_every_start_recovers_the_prior():
    rng = np.random.default_rng(2)
    ys, Ps, yt, Pt, pi_s = _calibrated(rng)
    dev = ls.class_shares(yt)
    r, rows = lsd.diagnose_prior(Pt, pi_s, dev, n_dirichlet=20, rng=np.random.default_rng(5))
    assert r['n_starts'] == 23 and len(rows) == 23
    assert [x['start'] for x in rows[:3]] == ['source_prior', 'uniform', 'dev_prior']
    assert r['n_starts_converged'] == 23 and r['em_converged'] and r['em_loglik_monotone']
    assert r['all_starts_same'] and r['starts_agree'] and r['max_dev_starts'] < 1e-4
    assert r['mle_confirmed'] and r['kkt_ok'] and r['em_max_iter'] == 100000
    assert r['suite_call_vs_pi_hat'] < 1e-5
    assert lsd.verdict(r).startswith('all 23 starts agree') and 'confirm the interior MLE' in lsd.verdict(r)
    assert all(x['monotone'] for x in rows)
    pi = np.array([r[f'pi_hat_{k}'] for k in range(K)])
    assert ls.tv_distance(pi, PI_TGT) < 0.05 and ls.tv_distance(pi, dev) < 0.05
    assert ls.tv_distance(pi_s, PI_TGT) > 0.08                         # the shift is real
    assert r['boundary_grades'] == '' and r['min_pi_hat'] > 0.05
    assert r['max_dev_direct'] < 1e-3 and r['kkt_violation'] < 1e-4    # independent optimiser + KKT
    assert 0 <= r['ll_mle_minus_dev'] < 0.005 and r['lr_p_vs_dev'] > 0.01
    assert r['ll_mle'] > r['ll_src']                                    # the shift is detected
    # the label-shift assumption holds: class-conditional posteriors are the same on source and target
    c = lsd.class_conditional_shift(Ps, ys, Pt, yt, 300, np.random.default_rng(3))
    assert np.nanmax(np.abs(c['diff'])) < 0.03
    assert c['lo'][0, 1] <= 0 <= c['hi'][0, 1]
    assert np.abs(lsd.model_residual(Pt, c["M_oof"], dev)).max() < 0.02


def test_conditional_shift_gives_a_boundary_mle_above_the_true_prior():
    rng = np.random.default_rng(4)
    ys, Ps, yt, Pt, pi_s = _calibrated(rng, shift0=1.2)            # no-DR target images look like grade 1
    dev = ls.class_shares(yt)
    assert dev[0] > 0.35                                             # many grade-0 images in truth
    r, rows = lsd.diagnose_prior(Pt, pi_s, dev, n_dirichlet=10, rng=np.random.default_rng(5))
    pi = np.array([r[f'pi_hat_{k}'] for k in range(K)])
    assert pi[0] < 1e-3 and '0' in r['boundary_grades'].split(',') and r['argmin_pi_hat'] == 0
    assert pi[1] > dev[1] + 0.25                                     # grade-0 mass moved to grade 1
    # the boundary is the genuine MLE, not an EM artefact
    assert r['starts_agree'] and r['n_starts_converged'] == r['n_starts'] and r['mle_confirmed']
    assert 'confirm the boundary MLE' in lsd.verdict(r) and 'EM not converged' not in lsd.verdict(r)
    assert r['max_dev_direct'] < 1e-3 and abs(r['ll_direct_minus_em']) < 1e-6
    assert r['kkt_g_0'] < 0.99 and r['kkt_violation'] < 1e-4         # moving mass back to grade 0 lowers LL
    assert r['ll_mle_minus_dev'] > 0.05 and r['lr_p_vs_dev'] < 1e-6  # LL(MLE) >> LL(true prior)
    assert r['kkt_g_at_dev_1'] > 1.05                                # at the true prior LL rises towards grade 1
    c = lsd.class_conditional_shift(Ps, ys, Pt, yt, 300, np.random.default_rng(3))
    assert c['diff'][0, 1] > 0.08 and c['lo'][0, 1] > 0              # key cell: P(1 | true 0) larger on target
    res = lsd.model_residual(Pt, c['M_oof'], dev)
    assert res[1] > 0.03 and res[0] < -0.03                         # model under-predicts grade 1 at the true prior


def test_class_conditional_counts_absent_grades_and_bootstrap_is_deterministic():
    rng = np.random.default_rng(6)
    P = rng.dirichlet(np.ones(K), size=40)
    y = rng.choice([0, 1, 2], size=40)
    M, n = lsd.class_conditional(P, y)
    assert n[3] == 0 and np.all(np.isnan(M[3])) and np.allclose(M[0], P[y == 0].mean(0))
    groups = np.array([f'g{i // 2}' for i in range(40)])
    a = lsd.class_conditional_shift(P, y, P, y, 50, np.random.default_rng(7), groups)
    b = lsd.class_conditional_shift(P, y, P, y, 50, np.random.default_rng(7), groups)
    assert a['unit'].startswith('cluster') and np.array_equal(a['lo'], b['lo'], equal_nan=True)
    assert np.allclose(a['diff'][:3], 0) and np.all(np.isnan(a['lo'][3]))


def test_kkt_gradient_identity_and_em_update():
    rng = np.random.default_rng(8)
    _, _, _, Pt, pi_s = _calibrated(rng, 1000, 800)
    pi = rng.dirichlet(np.ones(K))
    g = lsd.kkt_gradient(Pt, pi_s, pi)
    assert abs(float(pi @ g) - 1.0) < 1e-10
    one = ls.mlls_em(Pt, pi_s, init=pi, max_iter=1)[0]               # EM update = pi * g
    assert np.allclose(one, pi * g, atol=1e-10)
    assert lsd.kkt_violation(np.array([1.0, 1.0, 0.8, 1.0, 1.0]), np.array([0.3, 0.3, 0.0, 0.2, 0.2])) == 0.0
    assert lsd.kkt_violation(np.array([1.0, 1.0, 1.2, 1.0, 1.0]), np.array([0.3, 0.3, 0.0, 0.2, 0.2])) > 0.19


def test_kkt_ok_and_honest_verdict_when_em_stops_early():
    assert lsd.kkt_ok([1.0, 1.00005, 0.7, 0.99995, 1.0], [0.3, 0.3, 0.0, 0.2, 0.2])
    assert not lsd.kkt_ok([1.0, 1.0, 1.01, 1.0, 1.0], [0.3, 0.3, 0.0, 0.2, 0.2])     # zero mass, g > 1
    assert not lsd.kkt_ok([1.0, 1.0, 0.9, 1.0, 1.0], [0.3, 0.3, 0.1, 0.2, 0.1])      # positive mass, g != 1
    rng = np.random.default_rng(4)
    _, _, yt, Pt, pi_s = _calibrated(rng, 3000, 3000, shift0=1.2)
    r, rows = lsd.diagnose_prior(Pt, pi_s, ls.class_shares(yt), n_dirichlet=3, rng=np.random.default_rng(5),
                                 max_iter=5)
    assert r['n_starts_converged'] == 0 and not r['em_converged'] and r['em_max_iter'] == 5
    assert not r['mle_confirmed'] and not r['starts_agree']                # 5 iterations: far from the MLE
    v = lsd.verdict(r)
    assert 'only 0/6 met the EM tolerance' in v and 'EM not converged' in v and 'NOT confirmed' in v


def test_bcts_diagnostics_improve_a_miscalibrated_source():
    rng = np.random.default_rng(9)
    ys, Ps = _simulate(PI_SRC, 3000, rng, T=2.0)
    d = lsd.bcts_diagnostics(Ps, ys, ls.fit_bcts(Ps, ys))
    assert d['bcts_converged'] and d['bcts_T'] < 1.0
    assert d['oof_nll_bcts'] < d['oof_nll_temp'] and d['oof_ece_bcts'] < d['oof_ece_temp']
    assert d['oof_mean_prob_vs_shares_l1_bcts'] < 0.01


# ---------------------------------------------------------------------------
# end to end on a fabricated run
# ---------------------------------------------------------------------------

def _fabricate(rng, tag='lsd_run', T=1.3):
    """One run trained on APTOS: held-out messidor (pure label shift), deepdrid (grade-0 conditional shift,
    patient groups), idrid (pure label shift, no split file); ddr has no predictions (skipped)."""
    ed = os.path.join('results', 'phase3b_joint', tag)
    os.makedirs(ed, exist_ok=True)
    os.makedirs(os.path.join('splits', 'external'), exist_ok=True)
    pd.DataFrame([{'phase': 'phase3b_joint', 'experiment': tag, 'train_sources': 'aptos'}]).to_csv(
        os.path.join(ed, 'summary.csv'), index=False)
    y_oof, P_oof = _simulate(PI_SRC, 2000, rng)
    np.savez(os.path.join(ed, 'oof.npz'), ids=np.array([f'oof{i}' for i in range(2000)]), y_true=y_oof,
             y_prob=P_oof)
    sites = {'messidor': (PI_TGT, 0.0), 'deepdrid': (PI_TGT, 1.3), 'idrid': (np.array([0.3, 0.1, 0.3, 0.2, 0.1]),
                                                                              0.0)}
    for ds, (pi, sh) in sites.items():
        for split, n in (('dev', 600), ('test', 150)):
            y, P = _simulate(pi, n, rng, shift0=sh)
            ids = np.array([f'{ds}_{split}_{i:04d}' for i in range(n)])
            perm = rng.permutation(n)
            np.savez(os.path.join(ed, f'predictions_{ds}_{split}.npz'), ids=ids[perm], y_true=y[perm],
                     y_prob=apply_temperature(P, T)[perm], y_prob_raw=P[perm])
            if ds != 'idrid':
                grp = [f'{ds}_pt{i // 2}' for i in range(n)] if ds == 'deepdrid' else list(ids)
                pd.DataFrame({'id_code': ids, 'diagnosis': y, 'path': '', 'group': grp}).to_csv(
                    os.path.join('splits', 'external', f'{ds}_{split}.csv'), index=False)
    return tag


def _run(*args):
    r = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)
    return r


def _relabel_test_files():
    rng = np.random.default_rng(99)
    for root, _, files in os.walk('results'):
        for f in files:
            if f.startswith('predictions_') and f.endswith('_test.npz'):
                p = os.path.join(root, f)
                with np.load(p, allow_pickle=True) as z:
                    d = {k: z[k] for k in z.files}
                d['y_true'] = rng.permutation((d['y_true'] + 2) % K)
                np.savez(p, **d)


def test_tool_end_to_end_matches_suite_and_never_reads_test_labels():
    tag = _fabricate(np.random.default_rng(10))
    # the recalibration suite's prior estimates (prevalence_estimates.csv) for the cross-check
    rs = subprocess.run([sys.executable, SUITE, '--tags', tag, '--ns', '10', '--draws', '2', '--B', '20',
                         '--B_pi', '3', '--misspec_draws', '2', '--out_dir', 'results/master/recal',
                         '--fig_dir', 'results/figures_suite'], capture_output=True, text=True)
    assert rs.returncode == 0, rs.stdout + rs.stderr
    out = os.path.join('results', 'master', 'ls_diag')
    r = _run('--tags', tag, '--out_dir', out, '--B', '100', '--n_dirichlet', '5')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'all 8 starts agree' in r.stdout and 'P(grade 1 | true grade 0)' in r.stdout
    assert 'direct optimiser and KKT confirm the boundary MLE' in r.stdout
    for f in ('ls_diagnostics.csv', 'em_starts.csv', 'class_conditional.csv', 'prior_vectors.csv', 'ls_notes.csv'):
        assert os.path.isfile(os.path.join(out, f)), f
    d = pd.read_csv(os.path.join(out, 'ls_diagnostics.csv'))
    assert set(d['dataset']) == {'messidor', 'deepdrid', 'idrid'}          # ddr: no predictions
    assert set(d['estimator']) == {'mlls_bcts', 'em_raw'} and len(d) == 6
    assert (d['suite_pi_max_abs_diff'] < 2e-6).all()                      # same estimate as the suite
    assert d['starts_agree'].all() and d['mle_confirmed'].all() and (d['n_starts'] == 8).all()
    assert (d['n_starts_converged'] == 8).all() and (d['em_max_iter'] == 100000).all()
    dd = d.set_index(['dataset', 'estimator'])
    m = dd.loc[('deepdrid', 'mlls_bcts')]
    assert m['pi_hat_0'] < 1e-3 and m['boundary_grades'] in ('0', 0) and m['kkt_g_0'] < 1
    assert m['ll_mle_minus_dev'] > 0.05 and m['p1_given0_lo'] > 0
    assert m['cc_bootstrap_unit'].startswith('cluster')
    p = dd.loc[('messidor', 'mlls_bcts')]
    assert p['pi_hat_0'] > 0.25 and p['ll_mle_minus_dev'] < 0.01 and p['p1_given0_lo'] <= 0 <= p['p1_given0_hi']
    assert dd.loc[('idrid', 'mlls_bcts'), 'cc_bootstrap_unit'] == 'image'
    assert (d['bbse_cond'] > 1).all() and (d['bcts_T'] > 0).all()
    st = pd.read_csv(os.path.join(out, 'em_starts.csv'))
    assert len(st) == 6 * 8 and (st['dev_from_default'] < 1e-4).all()
    cc = pd.read_csv(os.path.join(out, 'class_conditional.csv'))
    assert len(cc) == 3 * 2 * K * K and set(cc['prob']) == {'bcts', 'temp'}
    pv = pd.read_csv(os.path.join(out, 'prior_vectors.csv'))
    assert {'mlls_bcts', 'em_raw', 'bbse', 'dev_labels_oracle'} <= set(pv['estimator'])
    assert not any(c.startswith('test_share') for c in pv.columns)
    assert 'pi_lo_0' in pv.columns
    snap = {f: open(os.path.join(out, f)).read() for f in ('ls_diagnostics.csv', 'em_starts.csv',
                                                            'class_conditional.csv')}
    # deterministic, and independent of every TEST label
    _relabel_test_files()
    r2 = _run('--tags', tag, '--out_dir', out, '--B', '100', '--n_dirichlet', '5')
    assert r2.returncode == 0, r2.stdout + r2.stderr
    for f, txt in snap.items():
        assert open(os.path.join(out, f)).read() == txt, f


def test_tool_skips_missing_prevalence_file_and_fails_without_any_run():
    tag = _fabricate(np.random.default_rng(11))
    out = os.path.join('results', 'master', 'ls_diag_b')
    r = _run('--tags', tag, '--out_dir', out, '--B', '0', '--n_dirichlet', '2', '--datasets', 'messidor,sustech',
             '--prev_csv', 'results/master/none/prevalence_estimates.csv')
    assert r.returncode == 0, r.stdout + r.stderr
    assert not os.path.isfile(os.path.join(out, 'prior_vectors.csv'))
    d = pd.read_csv(os.path.join(out, 'ls_diagnostics.csv'))
    assert set(d['dataset']) == {'messidor'}                             # sustech: no predictions, skipped
    notes = pd.read_csv(os.path.join(out, 'ls_notes.csv'))
    assert notes['note'].str.contains('not found').any() and (notes['dataset'] == 'sustech').any()
    cc = pd.read_csv(os.path.join(out, 'class_conditional.csv'))
    assert cc['diff_lo'].isna().all()                                    # B = 0: no interval
    r = _run('--tags', 'no_such_tag', '--out_dir', out)
    assert r.returncode == 1
    r = _run('--tags', tag, '--out_dir', 'results/master/recal')        # never into the suite's folder
    assert r.returncode == 2


@pytest.mark.parametrize('bad', ['--help'])
def test_help(bad):
    r = _run(bad)
    assert r.returncode == 0 and 'Usage' in r.stdout
