"""Review-1 extensions of src/evaluation/cutpoints.py (fit_cutpoints_constrained) and tools/recalibration_suite.py
(--per_grade, --head_preds, --extra_refs all_dev_*, --noninf_margin, --constrained, --ref_prevalences,
--extra_aggregate, --bn_prior, --datasets / --mean_sites), with a synthetic end-to-end run of
tools/fewshot_head.py followed by the suite with every new flag, and a second run with a fifth (unseen) site."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cutpoints import (DEFAULT_CUTS, apply_cutpoints, expected_grade, fit_cutpoints,
                                      fit_cutpoints_constrained, qwk_from_pred)
from tests.test_fewshot_head_r1 import SITES, fabricate_features

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.path.join(REPO, 'tools', 'recalibration_suite.py')
HEAD = os.path.join(REPO, 'tools', 'fewshot_head.py')
K = 5
ORIG = ['messidor', 'ddr', 'deepdrid', 'idrid']


# ---------------------------------------------------------------------------
# fit_cutpoints_constrained
# ---------------------------------------------------------------------------

def _scores(rng, n=400, shift=0.35):
    y = rng.choice(K, n, p=[0.45, 0.15, 0.2, 0.1, 0.1])
    return y, np.clip(y + rng.normal(0, 0.55, n) - shift, -0.5, 4.5)


def test_constrained_without_constraint_is_fit_cutpoints():
    y, E = _scores(np.random.default_rng(0))
    for kw in ({}, {'min_recall': None}, {'min_recall': {1: float('nan')}}, {'min_ref_sens': None}):
        c, ok = fit_cutpoints_constrained(E, y, **kw)
        assert ok and np.array_equal(c, fit_cutpoints(E, y))


def test_constraints_hold_on_the_fitting_data_and_cost_qwk():
    y, E = _scores(np.random.default_rng(1))
    free = fit_cutpoints(E, y)
    q_free = qwk_from_pred(y, apply_cutpoints(E, free))
    p_free = apply_cutpoints(E, free)
    r1_free = (p_free[y == 1] == 1).mean()
    sens_free = (p_free[y >= 2] >= 2).mean()
    # sensitivity demand above the free optimum
    c, ok = fit_cutpoints_constrained(E, y, min_ref_sens=min(0.99, sens_free + 0.05))
    p = apply_cutpoints(E, c)
    assert ok and (p[y >= 2] >= 2).mean() >= min(0.99, sens_free + 0.05) - 1e-12
    assert qwk_from_pred(y, p) <= q_free + 1e-12 and np.all(np.diff(c) > 0)
    # grade-1 and grade-4 recall demands
    want = {1: min(1.0, r1_free + 0.15), 4: 0.9}
    c, ok = fit_cutpoints_constrained(E, y, min_recall=want)
    p = apply_cutpoints(E, c)
    assert ok
    for g, m in want.items():
        assert (p[y == g] == g).mean() >= m - 1e-12
    # deterministic
    assert np.array_equal(c, fit_cutpoints_constrained(E, y, min_recall=want)[0])
    # a satisfied constraint changes nothing relative to the free fit when the free fit already meets it
    c0, ok0 = fit_cutpoints_constrained(E, y, min_ref_sens=0.0)
    assert ok0 and qwk_from_pred(y, apply_cutpoints(E, c0)) >= q_free - 1e-12


def test_infeasible_constraints_fall_back_to_default_cuts():
    # grades 1 and 2 share the same score: recall 1 for both is impossible
    y = np.array([0] * 20 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10)
    E = np.concatenate([np.full(20, 0.0), np.full(20, 1.5), np.full(10, 3.0), np.full(10, 4.0)])
    c, ok = fit_cutpoints_constrained(E, y, min_recall={1: 1.0, 2: 1.0})
    assert not ok and np.array_equal(c, DEFAULT_CUTS)
    # a grade absent from the fitting labels imposes nothing
    c, ok = fit_cutpoints_constrained(E[y != 1], y[y != 1], min_recall={1: 1.0})
    assert ok


def _hard_set(seed):
    """Small noisy set with argmax-recall (grades 1, 4) and sensitivity-0.80 constraints together."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 120))
    y = rng.choice(K, n, p=rng.dirichlet(np.ones(K) * 2))
    E = np.clip(y + rng.normal(0, rng.uniform(0.5, 1.2), n) - rng.uniform(-0.5, 0.8), -0.5, 4.5)
    pa = np.clip(np.round(E + rng.normal(0, 0.4, n)), 0, 4).astype(int)
    mr = {g: float((pa[y == g] == g).mean()) if (y == g).any() else float('nan') for g in (1, 4)}
    return E, y, {'min_recall': mr, 'min_ref_sens': 0.8}


def test_exhaustive_fallback_finds_what_the_coordinate_search_misses():
    import itertools
    from src.evaluation.cutpoints import _constraint_violation, _exhaustive_constrained
    for seed in (41, 140):
        E, y, kw = _hard_set(seed)
        c0, ok0 = fit_cutpoints_constrained(E, y, exhaustive_fallback=False, **kw)
        assert not ok0 and np.array_equal(c0, DEFAULT_CUTS)            # coordinate search alone is stuck
        c1, ok1 = fit_cutpoints_constrained(E, y, **kw)
        assert ok1 and _constraint_violation(y, apply_cutpoints(E, c1), kw['min_recall'], kw['min_ref_sens']) == 0
        start = _exhaustive_constrained(E, y, kw['min_recall'], kw['min_ref_sens'])
        assert qwk_from_pred(y, apply_cutpoints(E, c1)) >= qwk_from_pred(y, apply_cutpoints(E, start)) - 1e-12
    # the vectorised exhaustive search equals a slow brute force over the same coarse grid
    E, y, kw = _hard_set(3)
    g = np.unique(np.concatenate([np.quantile(E, np.linspace(0, 1, 30)), DEFAULT_CUTS, [E.min() - 1e-6, E.max() + 1e-6]]))
    best = None
    for t in itertools.combinations(g, 4):
        p = apply_cutpoints(E, t)
        if _constraint_violation(y, p, kw['min_recall'], kw['min_ref_sens']) <= 1e-12:
            q = qwk_from_pred(y, p)
            if best is None or q > best + 1e-12:
                best = q
    fast = _exhaustive_constrained(E, y, kw['min_recall'], kw['min_ref_sens'])
    assert best is not None and abs(qwk_from_pred(y, apply_cutpoints(E, fast)) - best) < 1e-9
    # a set that is infeasible on every grid still falls back to the default cut-points
    E, y, kw = _hard_set(69)
    assert _exhaustive_constrained(E, y, kw['min_recall'], kw['min_ref_sens'], n_coarse=len(E)) is None
    c, ok = fit_cutpoints_constrained(E, y, **kw)
    assert not ok and np.array_equal(c, DEFAULT_CUTS)


def test_joint_summary_interval_matches_the_compare_resamples():
    from tests.test_recalibration import _fake_tag
    from tools.recalibration_suite import summarise
    R, draws, y, W, am, preds = _fake_tag(np.random.default_rng(30))
    base = summarise(draws, [R], common=['a'])
    s = summarise(draws, [R], common=['a'], joint=True)
    assert 'qwk_lo_joint' not in base.columns                         # off by default
    jq = R.scorers['a'].boot_cycled([preds[d] for d in range(5)])['qwk']
    for ds in ('a', 'MEAN', 'MEAN_COMMON'):
        r = s[(s['method'] == 'fewshot_plain') & (s['dataset'] == ds)].iloc[0]
        assert np.isclose(r['qwk_lo_joint'], np.percentile(jq, 2.5)) and np.isclose(r['qwk_hi_joint'], np.percentile(jq, 97.5))
    assert s.loc[s['method'] == 'argmax', 'qwk_lo_joint'].isna().all()   # deterministic rows: qwk_lo / qwk_hi
    pd.testing.assert_frame_equal(base, s[base.columns])


def test_constraint_rules_use_fitting_labels_only():
    from tools.recalibration_suite import SENS80, constraint_rules
    y = np.array([0, 1, 1, 1, 2, 4, 4])
    pa = np.array([0, 1, 0, 0, 2, 4, 3])
    rules = dict(constraint_rules(y, pa, prefix='all_dev_cuts'))
    assert rules['all_dev_cuts_g14']['min_recall'] == {1: pytest.approx(1 / 3), 4: 0.5}
    assert rules['all_dev_cuts_sens80'] == {'min_ref_sens': SENS80}
    r = dict(constraint_rules(np.array([0, 2, 3]), np.array([0, 2, 3])))
    assert np.isnan(r['fewshot_g14']['min_recall'][1]) and np.isnan(r['fewshot_g14']['min_recall'][4])


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def test_noninferiority_margin_decides():
    from tools.recalibration_suite import SRC_DRAWS, SRC_JOINT, SRC_TEST, add_noninferiority
    cmp = pd.DataFrame({'metric': ['qwk', 'qwk', 'qwk', 'qwk', 'mild_recall', 'qwk'],
                        'diff_lo': [-0.019, -0.021, 0.01, -0.001, -0.5, np.nan],
                        'interval_source': [SRC_JOINT, SRC_JOINT, SRC_TEST, SRC_DRAWS + ' (no stored TEST predictions)',
                                            SRC_TEST, SRC_TEST]})
    out = add_noninferiority(cmp, 0.02)
    assert list(out['noninf_pass'][:3]) == [True, False, True]
    assert out['noninf_pass'][3] is None and out['noninf_pass'][4] is None and out['noninf_pass'][5] is None
    assert np.allclose(out['noninf_margin'][[0, 1, 2, 3, 5]], 0.02) and np.isnan(out['noninf_margin'][4])
    # the same lower bound passes with a wider margin and fails with a narrower one
    assert add_noninferiority(cmp, 0.03)['noninf_pass'][1] and not add_noninferiority(cmp, 0.01)['noninf_pass'][0]


def test_per_1000_arithmetic():
    from tools.recalibration_suite import per_1000_columns
    out = per_1000_columns(np.array([0.9, 0.5]), np.array([0.8, 1.0]), ['0.0617', '0.2227'])
    p = 0.0617
    assert np.allclose(out['referrals_per_1000_p0.0617'], [1000 * (0.9 * p + 0.2 * (1 - p)), 1000 * 0.5 * p])
    assert np.allclose(out['missed_per_1000_p0.0617'], [1000 * 0.1 * p, 1000 * 0.5 * p])
    assert set(out) == {'referrals_per_1000_p0.0617', 'missed_per_1000_p0.0617', 'referrals_per_1000_p0.2227',
                        'missed_per_1000_p0.2227'}


# ---------------------------------------------------------------------------
# synthetic end to end
# ---------------------------------------------------------------------------

def fabricate_r1(rng, tag='r_ce', phase='phase3b_joint'):
    """A run holding out all four sites (+ a fifth 'sustech' prediction set), with features, OOF, APTOS test,
    split files (DeepDRiD patient groups) and BN-adapted DEV/TEST predictions for every site."""
    from src.evaluation.metrics import apply_temperature
    T = 1.3
    lab = fabricate_features(rng, tag=tag, phase=phase, n_dev=90, n_test=110, T=T)
    ed = os.path.join('results', phase, tag)
    os.makedirs(os.path.join('splits', 'external'), exist_ok=True)
    for (ds, split), (ids, y) in lab.items():
        grp = [f'{ds}_pt{i // 4}' for i in range(len(ids))] if ds == 'deepdrid' else list(ids)
        pd.DataFrame({'id_code': ids, 'diagnosis': y, 'path': '', 'group': grp}).to_csv(
            os.path.join('splits', 'external', f'{ds}_{split}.csv'), index=False)
    with np.load(os.path.join(ed, 'features', 'head.npz')) as f:
        W, b = f['W'], f['b']

    def probs(y):
        s = y + rng.uniform(-0.45, 0.45, len(y)) + rng.normal(0, 0.3, len(y))
        Z = np.outer(s, W[0, :, 0]) + b[0]
        Z = Z - Z.max(1, keepdims=True)
        return np.exp(Z) / np.exp(Z).sum(1, keepdims=True)

    y_oof = rng.choice(K, 400, p=[0.49, 0.1, 0.27, 0.05, 0.09])
    np.savez(os.path.join(ed, 'oof.npz'), ids=np.array([f'oof{i}' for i in range(400)]), y_true=y_oof,
             y_prob=probs(y_oof))
    y_at = rng.choice(K, 120, p=[0.49, 0.1, 0.27, 0.05, 0.09])
    P_at = probs(y_at)
    np.savez(os.path.join(ed, 'predictions_aptos_test.npz'), ids=np.array([f'at{i:03d}' for i in range(120)]),
             y_true=y_at, y_prob=apply_temperature(P_at, T), y_prob_raw=P_at)
    bn = os.path.join(ed, 'target_adapt', 'bn')
    os.makedirs(bn, exist_ok=True)
    for ds in SITES:
        for split in ('dev', 'test'):
            with np.load(os.path.join(ed, f'predictions_{ds}_{split}.npz')) as f:
                d = {k: f[k] for k in f.files}
            P = 0.75 * d['y_prob'] + 0.25 * np.roll(d['y_prob'], 1, axis=1)      # BN shifts mass up one grade
            np.savez(os.path.join(bn, f'predictions_{ds}_{split}.npz'), ids=d['ids'], y_true=d['y_true'],
                     y_prob=P / P.sum(1, keepdims=True))
    return lab


def _run(tool, args):
    r = subprocess.run([sys.executable, tool] + args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


SUITE_SMALL = ['--ns', '10,25', '--draws', '3', '--B', '40', '--misspec_draws', '2', '--B_pi', '20']
R1_FLAGS = ['--extra_refs', 'oracle_bayes,all_dev_cuts,all_dev_head_ft', '--noninf_margin', '0.02',
            '--ref_prevalences', '0.0617,0.2227', '--extra_aggregate', 'MEAN_NO_IDRID=messidor,ddr,deepdrid',
            '--constrained', '--bn_prior', '--per_grade', '--joint_summary']


def _r1_pipeline(out, datasets=None):
    ds_arg = ['--datasets', datasets] if datasets else []
    _run(HEAD, ['--tags', 'r_ce', '--ns', '10,25', '--draws', '3', '--all_dev', '--per_grade',
                '--save_preds', os.path.join(out, 'head_preds'), '--out', os.path.join(out, 'fewshot_head_draws.csv')]
         + ds_arg)
    return _run(SUITE, ['--tags', 'r_ce'] + SUITE_SMALL + R1_FLAGS + ['--out_dir', out, '--fig_dir',
                                                                      os.path.join(out, 'figures')] + ds_arg)


def test_r1_end_to_end_all_flags_and_unseen_site():
    from tools.recalibration_suite import DRAW_COLS, PER_GRADE_COLS, SENS80, SRC_JOINT, SRC_TEST
    fabricate_r1(np.random.default_rng(7))
    out = os.path.join('results', 'master', 'recal_r1')
    stdout = _r1_pipeline(out)
    assert 'MEAN_NO_IDRID external QWK' in stdout and 'attached stored head predictions for 12' in stdout
    draws = pd.read_csv(os.path.join(out, 'recal_draws.csv'))
    assert list(draws.columns[:len(DRAW_COLS) + len(PER_GRADE_COLS)]) == DRAW_COLS + PER_GRADE_COLS
    summ = pd.read_csv(os.path.join(out, 'recal_summary.csv'))
    cmp = pd.read_csv(os.path.join(out, 'recal_compare.csv'))
    fit = pd.read_csv(os.path.join(out, 'recal_fitted.csv'))
    methods = set(summ['method'])
    for m in ('all_dev_cuts_g14', 'all_dev_cuts_sens80', 'fewshot_g14', 'fewshot_sens80', 'bn_mlls_bcts_quantile',
              'bn_mlls_bcts_bayes', 'bn_bbse_quantile', 'all_dev_head_ft', 'fewshot_head_ft'):
        assert m in methods, m
    assert set(summ.loc[~summ['dataset'].isin(['MEAN', 'MEAN_COMMON', 'MEAN_NO_IDRID']), 'dataset']) == set(ORIG)

    # C4b: the sens80 constraint holds on the DEV labels it was fitted on
    from tools.adaptation_curve import _load
    from src.utils.config import find_exp
    for ds in ORIG:
        _, y_dev, P_dev = _load(find_exp('r_ce'), ds, 'dev')
        f = fit[(fit['dataset'] == ds) & (fit['method'] == 'all_dev_cuts_sens80')].set_index('param')['value']
        if f['feasible'] == 1:
            p = apply_cutpoints(expected_grade(P_dev), [f[f'c{j}'] for j in range(1, 5)])
            assert (p[y_dev >= 2] >= 2).mean() >= SENS80 - 1e-12
        g = fit[(fit['dataset'] == ds) & (fit['method'] == 'all_dev_cuts_g14')].set_index('param')['value']
        if g['feasible'] == 1:
            p = apply_cutpoints(expected_grade(P_dev), [g[f'c{j}'] for j in range(1, 5)])
            for k in (1, 4):
                if (y_dev == k).any():
                    assert (p[y_dev == k] == k).mean() >= g[f'min_recall_{k}'] - 1e-9

    # C4a: per-grade columns; summary = mean over draws
    fp = draws[(draws['method'] == 'fewshot_plain') & (draws['dataset'] == 'idrid') & (draws['n'] == 25)]
    srow = summ[(summ['method'] == 'fewshot_plain') & (summ['dataset'] == 'idrid') & (summ['n'] == 25)].iloc[0]
    assert abs(srow['recall_1'] - fp['recall_1'].mean()) < 1e-5 and abs(srow['cm_2_2'] - fp['cm_2_2'].mean()) < 1e-5
    hrow = summ[(summ['method'] == 'fewshot_head_ft') & (summ['dataset'] == 'idrid') & (summ['n'] == 25)].iloc[0]
    assert np.isfinite(hrow['recall_4'])
    am = summ[(summ['method'] == 'argmax') & (summ['dataset'] == 'messidor')].iloc[0]
    assert abs(am['recall_1'] - am['mild_recall_mean']) < 1e-6

    # C6a: extra aggregate = mean of its sites, like MEAN
    for method, n in (('argmax', 0), ('fewshot_head_ft', 25), ('all_dev_head_ft', -1)):
        s = summ[(summ['method'] == method) & (summ['n'] == n)].set_index('dataset')
        assert abs(s.loc['MEAN_NO_IDRID', 'qwk_mean'] - s.loc[['messidor', 'ddr', 'deepdrid'], 'qwk_mean'].mean()) < 1e-5
        assert s.loc['MEAN_NO_IDRID', 'sites'] == 'messidor,ddr,deepdrid'
        assert abs(s.loc['MEAN', 'qwk_mean'] - s.loc[ORIG, 'qwk_mean'].mean()) < 1e-5
    assert 'MEAN_NO_IDRID' in set(cmp['dataset'])

    # C5a: referrals / missed per 1,000 from that row's Se / Sp; aggregates = mean of per-site values
    p = 0.0617
    per = summ[~summ['dataset'].str.startswith('MEAN')]
    assert np.allclose(per['missed_per_1000_p0.0617'], 1000 * (1 - per['bin_sens_mean']) * p, atol=1e-4, equal_nan=True)
    assert np.allclose(per['referrals_per_1000_p0.2227'], 1000 * (per['bin_sens_mean'] * 0.2227 +
                       (1 - per['bin_spec_mean']) * (1 - 0.2227)), atol=1e-4, equal_nan=True)
    s = summ[(summ['method'] == 'fewshot_head_ft') & (summ['n'] == 25)].set_index('dataset')
    assert abs(s.loc['MEAN', 'referrals_per_1000_p0.0617'] - s.loc[ORIG, 'referrals_per_1000_p0.0617'].mean()) < 1e-4

    # C3a: head rows get joint intervals; all-DEV references (n = -1); non-inferiority columns
    q = cmp[cmp['metric'] == 'qwk']
    h = q[(q['method'] == 'fewshot_head_ft') & (q['reference'] == 'argmax')]
    assert len(h) and (h['interval_source'] == SRC_JOINT).all() and (h['n_resamples'] == 40).all()
    hr = q[(q['method'] == 'fewshot_head_ft') & (q['reference'] == 'all_dev_head_ft')]
    assert {'messidor', 'ddr', 'deepdrid', 'idrid', 'MEAN', 'MEAN_NO_IDRID'} <= set(hr['dataset'])
    assert (hr['interval_source'] == SRC_JOINT).all()
    assert (hr['noninf_pass'].astype(str) == (hr['diff_lo'] > -0.02).astype(str)).all()
    assert np.allclose(hr['noninf_margin'], 0.02)
    ac = q[(q['method'] == 'fewshot_plain') & (q['reference'] == 'all_dev_cuts')]
    assert len(ac) and (ac['interval_source'] == SRC_JOINT).all()
    dh = q[(q['method'] == 'all_dev_cuts') & (q['reference'] == 'all_dev_head_ft')]
    assert len(dh) and (dh['interval_source'] == SRC_TEST).all() and dh['noninf_pass'].notna().all()
    assert cmp.loc[cmp['metric'] != 'qwk', 'noninf_pass'].isna().all()
    # the all-DEV head row is a deterministic method: TEST-bootstrap interval and full metrics
    hs = summ[(summ['method'] == 'all_dev_head_ft') & (summ['dataset'] == 'ddr')].iloc[0]
    assert np.isfinite(hs['qwk_lo']) and hs['interval'].startswith('bootstrap') and hs['cm_0_0'] >= 0

    # feasible_share of the constrained rules (mean of the per-fit flags in recal_fitted.csv)
    for m, n in (('all_dev_cuts_g14', -1), ('fewshot_sens80', 25)):
        for ds in ORIG:
            fl = fit[(fit['dataset'] == ds) & (fit['method'] == m) & (fit['n'] == n) & (fit['param'] == 'feasible')]
            r = summ[(summ['dataset'] == ds) & (summ['method'] == m) & (summ['n'] == n)].iloc[0]
            assert len(fl) == (1 if n == -1 else 3) and abs(r['feasible_share'] - fl['value'].mean()) < 1e-6
        r = summ[(summ['dataset'] == 'MEAN') & (summ['method'] == m) & (summ['n'] == n)].iloc[0]
        assert 0 <= r['feasible_share'] <= 1
    assert summ.loc[~summ['method'].str.endswith(('_g14', '_sens80')), 'feasible_share'].isna().all()
    # --joint_summary: joint intervals for draw-based rows (incl. head fine-tuning) and their aggregates
    for ds in ORIG + ['MEAN', 'MEAN_COMMON', 'MEAN_NO_IDRID']:
        for m in ('fewshot_head_ft', 'fewshot_plain', 'fewshot_g14'):
            r = summ[(summ['dataset'] == ds) & (summ['method'] == m) & (summ['n'] == 25)].iloc[0]
            assert r['qwk_lo_joint'] <= r['qwk_hi_joint'] and r['qwk_hi_joint'] - r['qwk_lo_joint'] > 0, (ds, m)
    assert summ.loc[summ['method'].isin(['argmax', 'all_dev_head_ft']), 'qwk_lo_joint'].isna().all()

    # C7b: BN priors in prevalence_estimates
    prev = pd.read_csv(os.path.join(out, 'prevalence_estimates.csv'))
    assert {'bn_mlls_bcts', 'bn_bbse'} <= set(prev['estimator'])

    # ---- unseen site: same pipeline with a fifth site ------------------------------------------------------
    out2 = os.path.join('results', 'master', 'recal_unseen')
    _r1_pipeline(out2, datasets='messidor,ddr,deepdrid,idrid,sustech')
    s1, s2 = summ, pd.read_csv(os.path.join(out2, 'recal_summary.csv'))
    assert 'sustech' in set(s2['dataset'])
    assert set(s2.loc[s2['dataset'].str.startswith('MEAN'), 'sites']) == {'messidor,ddr,deepdrid,idrid',
                                                                           'messidor,ddr,deepdrid'}
    key = ['tag', 'dataset', 'method', 'info', 'n']
    a = s1.set_index(key).sort_index()
    b = s2[s2['dataset'] != 'sustech'].set_index(key).sort_index()
    assert a.index.equals(b.index)                     # every original-site and MEAN row, nothing else
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
    pd.testing.assert_frame_equal(a[num], b[num])      # identical numbers with the new site present
    c2 = pd.read_csv(os.path.join(out2, 'recal_compare.csv'))
    assert len(c2[c2['dataset'] == 'sustech'])
    assert not c2.loc[c2['dataset'] != 'sustech', 'sites'].str.contains('sustech').any()
    f2 = pd.read_csv(os.path.join(out2, 'recal_fitted.csv'))
    got = f2[(f2['dataset'] == 'sustech') & (f2['method'] == 'other_sites')].sort_values('param')['value'].values
    sh = [np.bincount(pd.read_csv(os.path.join('splits', 'external', f'{d}_dev.csv'))['diagnosis'], minlength=K) / 90.0
          for d in ORIG]
    assert np.allclose(got, np.mean(sh, 0), atol=1e-9)
    sus = s2[(s2['dataset'] == 'sustech')]
    assert {'all_dev_head_ft', 'bn_mlls_bcts_quantile', 'fewshot_head_ft', 'all_dev_cuts_g14'} <= set(sus['method'])
    ind = pd.read_csv(os.path.join(out2, 'indist_control.csv'))
    assert set(ind['external_sites']) == {'messidor,ddr,deepdrid,idrid'}


def test_bn_prior_and_head_refs_skip_with_a_note_when_inputs_are_absent():
    fabricate_r1(np.random.default_rng(8))
    import shutil
    shutil.rmtree(os.path.join('results', 'phase3b_joint', 'r_ce', 'target_adapt'))
    out = os.path.join('results', 'master', 'recal_absent')
    r = subprocess.run([sys.executable, SUITE, '--tags', 'r_ce'] + SUITE_SMALL +
                       ['--bn_prior', '--extra_refs', 'all_dev_head_ft', '--out_dir', out,
                        '--fig_dir', os.path.join(out, 'figures')], capture_output=True, text=True)
    assert r.returncode == 2 and 'all_dev_head_ft' in r.stdout          # no stored head predictions: rejected
    _run(SUITE, ['--tags', 'r_ce'] + SUITE_SMALL + ['--bn_prior', '--out_dir', out, '--fig_dir',
                                                     os.path.join(out, 'figures')])
    summ = pd.read_csv(os.path.join(out, 'recal_summary.csv'))
    assert not summ['method'].str.startswith('bn_').any()
    notes = pd.read_csv(os.path.join(out, 'recal_notes.csv'))
    assert notes['method'].eq('bn_mlls_bcts_quantile').any()
