"""tools/gap_decomposition.py (review-1 C2a): weighted / standardised QWK, TEST-oracle cut-points and a synthetic
end-to-end run on a fabricated results tree."""
import os

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cutpoints import DEFAULT_CUTS, apply_cutpoints, expected_grade, fit_cutpoints, qwk_from_pred
from tools import gap_decomposition as gd

K = 5
SITES = {'messidor': (0.25, [0.55, 0.20, 0.17, 0.05, 0.03]), 'ddr': (0.35, [0.45, 0.05, 0.35, 0.05, 0.10]),
         'deepdrid': (0.15, [0.40, 0.15, 0.25, 0.15, 0.05]), 'idrid': (0.40, [0.30, 0.05, 0.35, 0.18, 0.12])}
PI_APTOS = [0.49, 0.10, 0.27, 0.05, 0.09]


def _probs(s, temp=0.35):
    cum = 1.0 / (1.0 + np.exp(-(s[:, None] - DEFAULT_CUTS[None, :]) / temp))
    P = np.concatenate([1 - cum[:, :1], cum[:, :-1] - cum[:, 1:], cum[:, -1:]], axis=1)
    P = np.clip(P, 1e-6, None)
    return P / P.sum(1, keepdims=True)


def _fabricate(rng, tag='t_main', phase='phase3b_joint', n_dev=150, n_test=200):
    """One run trained on APTOS only; four external sites that under-grade by `shift`."""
    os.makedirs(os.path.join('splits', 'external'), exist_ok=True)
    ed = os.path.join('results', phase, tag)
    os.makedirs(ed, exist_ok=True)
    os.makedirs(os.path.join('results', 'master'), exist_ok=True)
    pd.DataFrame([{'phase': phase, 'experiment': tag, 'train_sources': 'aptos'}]).to_csv(
        os.path.join(ed, 'summary.csv'), index=False)
    data = {}
    for ds, (shift, pi) in SITES.items():
        for split, n in (('dev', n_dev), ('test', n_test)):
            y = rng.choice(K, size=n, p=pi)
            ids = np.array([f'{ds}_{split}_{i:04d}' for i in range(n)])
            grp = [f'{ds}_pt{i // 4}' for i in range(n)] if ds == 'deepdrid' else list(ids)
            pd.DataFrame({'id_code': ids, 'diagnosis': y, 'path': '', 'group': grp}).to_csv(
                os.path.join('splits', 'external', f'{ds}_{split}.csv'), index=False)
            P = _probs(y + rng.uniform(-0.45, 0.45, n) - shift + rng.normal(0, 0.3, n))
            perm = rng.permutation(n)
            np.savez(os.path.join(ed, f'predictions_{ds}_{split}.npz'), ids=ids[perm], y_true=y[perm],
                     y_prob=P[perm])
            data[(ds, split)] = (ids, y, P)
    y_at = rng.choice(K, size=300, p=PI_APTOS)
    P_at = _probs(y_at + rng.normal(0, 0.35, 300))
    np.savez(os.path.join(ed, 'predictions_aptos_test.npz'), ids=np.array([f'at{i:03d}' for i in range(300)]),
             y_true=y_at, y_prob=P_at)
    return ed, data


# ---------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------

def test_weighted_qwk_unit_weights_equal_qwk_from_pred():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(5, 300))
        y, p = rng.integers(0, K, n), rng.integers(0, K, n)
        assert abs(gd.weighted_qwk(y, p, np.ones(n)) - qwk_from_pred(y, p)) < 1e-12
    y = np.array([0, 0, 0])                                         # degenerate: den == 0
    assert gd.weighted_qwk(y, y, np.ones(3)) == qwk_from_pred(y, y) == 1.0


def test_weighted_qwk_integer_weights_equal_repetition_and_scale_invariance():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, K, 80), rng.integers(0, K, 80)
    w = rng.integers(0, 4, 80)
    rep = np.repeat(np.arange(80), w)
    assert abs(gd.weighted_qwk(y, p, w) - qwk_from_pred(y[rep], p[rep])) < 1e-12
    assert abs(gd.weighted_qwk(y, p, 3.7 * w) - gd.weighted_qwk(y, p, w)) < 1e-12
    with pytest.raises(ValueError):
        gd.weighted_qwk(y, p, np.ones(K))                             # per-image weights required


def test_standardised_qwk_properties():
    rng = np.random.default_rng(2)
    y = rng.choice(K, 400, p=PI_APTOS)
    p = np.clip(y + rng.integers(-1, 2, 400), 0, K - 1)
    own = np.bincount(y, minlength=K) / len(y)
    assert abs(gd.standardised_qwk(y, p, own) - qwk_from_pred(y, p)) < 1e-12
    target = np.array([0.3, 0.3, 0.2, 0.1, 0.1])
    w = gd.standardisation_weights(y, target)
    wsh = np.bincount(y, weights=w, minlength=K) / w.sum()          # weighted grade shares = target
    assert np.allclose(wsh, target)
    q = gd.standardised_qwk(y, p, target)
    W = np.ones((1, len(y)))
    assert abs(gd.batch_standardised_qwk(y, p, W, target)[0] - q) < 1e-12
    # a resample: batch value = standardised QWK of the repeated images (weights recomputed in the resample)
    m = rng.integers(0, 3, len(y))
    rep = np.repeat(np.arange(len(y)), m)
    assert abs(gd.batch_standardised_qwk(y, p, m[None], target)[0] - gd.standardised_qwk(y[rep], p[rep], target)) \
        < 1e-12
    with pytest.raises(ValueError):
        gd.standardisation_weights(np.zeros(10, int), target)          # target mass on absent grades


def test_test_oracle_cutpoints_at_least_dev_cutpoints():
    for seed in range(6):
        r = np.random.default_rng(seed)
        y_dev, y_t = r.integers(0, K, 120), r.integers(0, K, 150)
        E_dev = np.clip(y_dev + r.normal(-0.3, 0.6, 120), 0, 4)
        E_t = np.clip(y_t + r.normal(-0.5, 0.7, 150), 0, 4)
        c_dev = fit_cutpoints(E_dev, y_dev)
        c_or = gd.oracle_cutpoints(E_t, y_t, start_cuts=c_dev)
        q_dev = qwk_from_pred(y_t, apply_cutpoints(E_t, c_dev))
        q_or = qwk_from_pred(y_t, apply_cutpoints(E_t, c_or))
        assert q_or >= q_dev - 1e-12
        assert q_or >= qwk_from_pred(y_t, apply_cutpoints(E_t, fit_cutpoints(E_t, y_t))) - 1e-12
        assert np.all(np.diff(c_or) > 0)


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------

def _run(*extra, out='results/master/gap_decomposition.csv', B=60):
    gd.main(['--tags', 't_main', '--B', str(B), '--out', out] + list(extra))
    return pd.read_csv(out)


def test_end_to_end_values_mean_and_guard(capsys):
    rng = np.random.default_rng(10)
    ed, data = _fabricate(rng)
    df = _run('--draws_out', 'results/master/gap_draws.csv')
    out = capsys.readouterr().out
    assert 0 <= out.index('HEADLINE (MEAN') < out.index('Per site')       # console leads with the MEAN share
    assert list(df['dataset']) == ['messidor', 'ddr', 'deepdrid', 'idrid', 'MEAN']
    assert not any(c.startswith('q_head') for c in df.columns)        # no recal_summary -> skipped
    y_at = np.load(os.path.join(ed, 'predictions_aptos_test.npz'))['y_true']
    P_at = np.load(os.path.join(ed, 'predictions_aptos_test.npz'))['y_prob']
    for ds in SITES:
        r = df[df['dataset'] == ds].iloc[0]
        ids, y_dev, P_dev = data[(ds, 'dev')]
        _, y_t, P_t = data[(ds, 'test')]
        pi = np.bincount(y_dev, minlength=K) / len(y_dev)
        assert abs(r['q_internal_std'] - gd.standardised_qwk(y_at, P_at.argmax(1), pi)) < 1e-6
        assert abs(r['q_internal'] - qwk_from_pred(y_at, P_at.argmax(1))) < 1e-6
        assert abs(r['q_argmax'] - qwk_from_pred(y_t, P_t.argmax(1))) < 1e-6
        c = fit_cutpoints(expected_grade(P_dev), y_dev)
        assert abs(r['q_all_dev_cuts'] - qwk_from_pred(y_t, apply_cutpoints(expected_grade(P_t), c))) < 1e-6
        assert r['q_test_oracle_cuts'] >= r['q_all_dev_cuts'] - 1e-9
        assert abs(r['gap_std'] - (r['q_internal_std'] - r['q_argmax'])) < 1e-5
        assert abs(r['gap_raw'] - (r['prevalence_effect'] + r['gap_std'])) < 1e-5
        share = (r['q_all_dev_cuts'] - r['q_argmax']) / r['gap_std']
        assert abs(r['share_all_dev_cuts'] - share) < 1e-3          # CSV rounded to 6 decimals
        for m in ('internal_std', 'argmax', 'all_dev_cuts'):
            assert r[f'q_{m}_lo'] <= r[f'q_{m}'] + 0.05 and r[f'q_{m}_hi'] >= r[f'q_{m}'] - 0.05
        assert r['share_all_dev_cuts_lo'] < r['share_all_dev_cuts_hi']
        assert np.isclose(sum(r[f'dev_share_{k}'] for k in range(K)), 1.0)
    assert df.loc[df['dataset'] == 'deepdrid', 'bootstrap_unit'].iloc[0].startswith('cluster')
    # share_defined = lower bound of the gap interval > 0 (per row and, identically, per rule)
    for _, r in df.iterrows():
        assert bool(r['share_defined']) == bool(r['gap_std_lo'] > 0)
        for m in ('all_dev_cuts', 'test_oracle_cuts'):
            assert bool(r[f'share_{m}_defined']) == bool(r['share_defined'])
    m = df[df['dataset'] == 'MEAN'].iloc[0]
    sites = df[df['dataset'] != 'MEAN']
    for c in ('q_internal_std', 'q_argmax', 'q_all_dev_cuts', 'q_test_oracle_cuts'):
        assert abs(m[c] - sites[c].mean()) < 1e-5
    assert abs(m['share_all_dev_cuts'] - (m['q_all_dev_cuts'] - m['q_argmax']) / m['gap_std']) < 1e-3
    assert abs(m['share_all_dev_cuts_site_mean'] - sites['share_all_dev_cuts'].mean()) < 1e-5
    long = pd.read_csv('results/master/gap_draws.csv')
    assert len(long) == 4 * 60 and set(long['dataset']) == set(SITES)
    # determinism + guard: same inputs -> same outputs; an existing output is never overwritten silently
    with pytest.raises(SystemExit):
        _run()
    df2 = _run('--overwrite')
    pd.testing.assert_frame_equal(df, df2)


def test_dev_cutpoints_and_standardisation_ignore_test_labels():
    rng = np.random.default_rng(11)
    ed, _ = _fabricate(rng)
    df1 = _run(out='results/master/a.csv', B=20)
    for ds in SITES:                                                    # change every external TEST label
        p = os.path.join(ed, f'predictions_{ds}_test.npz')
        with np.load(p, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        d['y_true'] = rng.permutation((d['y_true'] + 2) % K)
        np.savez(p, **d)
    df2 = _run(out='results/master/b.csv', B=20)
    cols = [c for c in df1.columns if c.startswith(('cut_all_dev', 'dev_share', 'q_internal'))]
    pd.testing.assert_frame_equal(df1[cols], df2[cols])
    assert not np.allclose(df1['q_argmax'], df2['q_argmax'])


def test_intervals_match_recalibration_suite_resamples():
    """q_argmax / q_all_dev_cuts intervals equal recal_summary's bootstrap intervals (same TEST resamples)."""
    import sys
    import subprocess
    rng = np.random.default_rng(12)
    _fabricate(rng, n_dev=110, n_test=120)
    tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools',
                        'recalibration_suite.py')
    out = os.path.join('results', 'master', 'recal_tmp')
    r = subprocess.run([sys.executable, tool, '--tags', 't_main', '--ns', '10', '--draws', '2', '--B', '50',
                        '--B_pi', '2', '--misspec_draws', '1', '--out_dir', out, '--fig_dir', out + '/fig'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    summ = pd.read_csv(os.path.join(out, 'recal_summary.csv'))
    df = _run('--recal_summary', os.path.join(out, 'recal_summary.csv'), B=50)
    assert 'differs from recal_summary' not in ' '.join(df['note'].fillna(''))
    for ds in SITES:
        r_ = df[df['dataset'] == ds].iloc[0]
        for m in ('argmax', 'all_dev_cuts'):
            s = summ[(summ['dataset'] == ds) & (summ['method'] == m)].iloc[0]
            assert abs(s['qwk_mean'] - r_[f'q_{m}']) < 1e-5
            assert abs(s['qwk_lo'] - r_[f'q_{m}_lo']) < 1e-5 and abs(s['qwk_hi'] - r_[f'q_{m}_hi']) < 1e-5


def test_head_rows_from_summary_and_from_stored_predictions():
    rng = np.random.default_rng(13)
    ed, data = _fabricate(rng)
    rows = []
    for ds in SITES:
        rows.append({'tag': 't_main', 'dataset': ds, 'method': 'fewshot_head_ft', 'info': 'n_labels', 'n': 100,
                     'qwk_mean': 0.80})
    pd.DataFrame(rows).to_csv('results/master/rs.csv', index=False)
    hd = os.path.join('results', 'master', 'head_preds')
    # 1) summary only: point from qwk_mean, interval NaN
    df = _run('--recal_summary', 'results/master/rs.csv', '--head_preds_dir', hd, out='results/master/h1.csv',
              B=30)
    r = df[df['dataset'] == 'ddr'].iloc[0]
    assert r['q_head_ft_n100'] == 0.80 and np.isnan(r['share_head_ft_n100_lo'])
    assert 'point only' in r['src_head_ft_n100']
    assert abs(r['share_head_ft_n100'] - (0.80 - r['q_argmax']) / r['gap_std']) < 1e-3
    assert 'q_all_dev_head_ft' not in df.columns
    m = df[df['dataset'] == 'MEAN'].iloc[0]
    assert abs(m['q_head_ft_n100'] - 0.80) < 1e-9
    # 2) stored predictions for every site: joint interval, point = mean over draws
    os.makedirs(hd)
    for ds in SITES:
        ids, y_t, P_t = data[(ds, 'test')]
        D = 3
        preds = np.stack([np.clip(P_t.argmax(1) + (rng.random(len(y_t)) < 0.2), 0, K - 1) for _ in range(D)])
        perm = rng.permutation(len(ids))                                # stored in another order
        np.savez(os.path.join(hd, f'head_preds_t_main_{ds}_n100.npz'), draw=np.arange(D), ids=ids[perm],
                 pred=preds[:, perm])
        if ds == 'ddr':
            want = np.mean([qwk_from_pred(y_t, p) for p in preds])
    df = _run('--recal_summary', 'results/master/rs.csv', '--head_preds_dir', hd, out='results/master/h2.csv',
              B=30)
    r = df[df['dataset'] == 'ddr'].iloc[0]
    assert abs(r['q_head_ft_n100'] - want) < 1e-6
    assert np.isfinite(r['q_head_ft_n100_lo']) and np.isfinite(r['share_head_ft_n100_lo'])
    assert 'joint' in r['src_head_ft_n100']
    assert 'recal_summary qwk_mean' in r['note']                        # stored mean != the fake 0.80


def test_missing_required_input_fails_loudly():
    rng = np.random.default_rng(14)
    ed, _ = _fabricate(rng)
    os.remove(os.path.join(ed, 'predictions_aptos_test.npz'))
    with pytest.raises(SystemExit, match='APTOS test predictions missing'):
        _run()
    with pytest.raises(SystemExit):
        gd.main(['--tags', 'no_such_tag', '--out', 'results/master/x.csv'])
