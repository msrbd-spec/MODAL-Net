"""Review-1 options of tools/fewshot_head.py (--all_dev, --save_preds, --per_grade, --datasets / --pool_sites) on
fabricated feature files (no network, no GPU)."""
import copy
import os
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, 'tools', 'fewshot_head.py')
K = 5
SITES = {'messidor': (0.4, [0.55, 0.15, 0.18, 0.07, 0.05]), 'ddr': (0.0, [0.5, 0.1, 0.3, 0.04, 0.06]),
         'deepdrid': (-0.3, [0.45, 0.15, 0.2, 0.12, 0.08]), 'idrid': (0.3, [0.35, 0.08, 0.32, 0.15, 0.10]),
         'sustech': (0.5, [0.4, 0.1, 0.3, 0.1, 0.1])}


def fabricate_features(rng, tag='r_ce', phase='phase3b_joint', sites=SITES, n_dev=80, n_test=100, D=6, folds=2,
                       train_sources='aptos,eyepacs', T=1.3, write_predictions=True):
    """A run folder with features/head.npz, features/<ds>_{dev,test}.npz and the matching prediction files
    (same ids / labels; probabilities = the original head, temperature-scaled). Returns {(ds, split): (ids, y)}."""
    from src.evaluation.metrics import apply_temperature
    ed = os.path.join('results', phase, tag)
    os.makedirs(os.path.join(ed, 'features'), exist_ok=True)
    pd.DataFrame([{'phase': phase, 'experiment': tag, 'train_sources': train_sources}]).to_csv(
        os.path.join(ed, 'summary.csv'), index=False)
    W = np.zeros((folds, K, D))
    W[:, :, 0] = np.arange(K) * 2.0                           # logit_k = 2 k s - k^2 (ordinal in feature 0)
    W[:, :, 1:] = rng.normal(0, 0.05, (folds, K, D - 1))
    b = np.tile(-(np.arange(K) ** 2.0), (folds, 1))
    heldout = [d for d in sites if d not in train_sources.split(',') and d != 'sustech']
    np.savez(os.path.join(ed, 'features', 'head.npz'), W=W, b=b, T=T, use_T=True, heldout=np.array(heldout))
    out = {}
    for ds, (shift, pi) in sites.items():
        for split, n in (('dev', n_dev), ('test', n_test)):
            y = rng.choice(K, size=n, p=pi)
            lat = y + rng.uniform(-0.45, 0.45, n) - shift
            ids = np.array([f'{ds}_{split}_{i:04d}' for i in range(n)])
            F = np.stack([np.stack([lat + rng.normal(0, 0.3, n)] + [rng.normal(0, 1, n) for _ in range(D - 1)], 1)
                          for _ in range(folds)])
            perm = rng.permutation(n)
            np.savez(os.path.join(ed, 'features', f'{ds}_{split}.npz'), ids=ids[perm], y_true=y[perm],
                     feats=F[:, perm].astype(np.float32))
            if write_predictions:
                P = []
                for k in range(folds):
                    Z = F[k] @ W[k].T + b[k]
                    Z = Z - Z.max(1, keepdims=True)
                    P.append(np.exp(Z) / np.exp(Z).sum(1, keepdims=True))
                P = np.mean(P, 0)
                np.savez(os.path.join(ed, f'predictions_{ds}_{split}.npz'), ids=ids[perm], y_true=y[perm],
                         y_prob=apply_temperature(P, T)[perm], y_prob_raw=P[perm])
            out[(ds, split)] = (ids, y)
    return out


def _run(args):
    r = subprocess.run([sys.executable, TOOL] + args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_defaults_unchanged_and_all_dev_rows_preds_and_per_grade():
    from tools.fewshot_head import COLUMNS, PER_GRADE_COLS
    fabricate_features(np.random.default_rng(0))
    base = ['--tags', 'r_ce', '--ns', '10,25', '--draws', '3']
    out_a = os.path.join('results', 'master', 'fh_a', 'fewshot_head_draws.csv')
    out_b = os.path.join('results', 'master', 'fh_b', 'fewshot_head_draws.csv')
    pdir = os.path.join('results', 'master', 'fh_b', 'head_preds')
    _run(base + ['--out', out_a])
    _run(base + ['--out', out_b, '--all_dev', '--per_grade', '--save_preds', pdir])
    a, b = pd.read_csv(out_a), pd.read_csv(out_b)
    assert list(a.columns) == COLUMNS                                   # default: the 14 columns only
    assert list(b.columns) == COLUMNS + PER_GRADE_COLS                  # extra columns AFTER the 14
    # the few-label rows are unchanged by the new options
    bf = b[b['method'] == 'fewshot_head_ft'].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, bf[COLUMNS])
    la = pd.read_csv(os.path.join(os.path.dirname(out_a), 'fewshot_head_lambda.csv'))
    lb = pd.read_csv(os.path.join(os.path.dirname(out_b), 'fewshot_head_lambda.csv'))
    pd.testing.assert_frame_equal(la, lb[lb['n'] != -1].reset_index(drop=True))
    # one all-DEV row per held-out site
    ad = b[b['method'] == 'all_dev_head_ft']
    assert len(ad) == 4 and set(ad['info']) == {'all_dev_labels'} and set(ad['n']) == {-1} and set(ad['draw']) == {0}
    assert set(ad['dataset']) == {'messidor', 'ddr', 'deepdrid', 'idrid'}               # sustech not requested
    l1 = lb[lb['n'] == -1]
    assert len(l1) == 4 and all(r['dataset'] not in str(r['chosen_from']).split(',') and
                                len(str(r['chosen_from']).split(',')) == 3 for _, r in l1.iterrows())
    # per-grade columns consistent with the confusion counts
    for _, r in b.iterrows():
        cm = np.array([[r[f'cm_{i}_{j}'] for j in range(K)] for i in range(K)], float)
        assert cm.sum() == r['n_test']
        for c in range(K):
            if cm[c].sum():
                assert abs(r[f'recall_{c}'] - cm[c, c] / cm[c].sum()) < 1e-9
        assert abs(r['mild_recall'] - r['recall_1']) < 1e-12
    # stored predictions: one file per (dataset, n), consistent with the rows
    from src.evaluation.cutpoints import grade_metrics
    from tools.adaptation_curve import _load
    from src.utils.config import find_exp
    files = sorted(os.listdir(pdir))
    assert len(files) == 4 * 3 and 'head_preds_r_ce_idrid_n-1.npz' in files
    for ds in ('messidor', 'idrid'):
        ids, y, _ = _load(find_exp('r_ce'), ds, 'test')
        for n in (10, -1):
            with np.load(os.path.join(pdir, f'head_preds_r_ce_{ds}_n{n}.npz')) as f:
                assert np.array_equal(f['ids'].astype(str), ids)
                pred, draw, cm = f['pred'], f['draw'], f['cm']
            rows = b[(b['dataset'] == ds) & (b['n'] == n)].set_index('draw')
            assert list(draw) == list(rows.index) and pred.dtype == np.int8
            for i, d in enumerate(draw):
                assert abs(grade_metrics(y, pred[i])['qwk'] - rows.loc[d, 'qwk']) < 1e-9
                assert cm[i].sum() == len(y) and cm[i][1, 1] == rows.loc[d, 'cm_1_1']


def test_all_dev_lambda_ignores_the_target_and_cv_folds_are_stratified():
    from tools.fewshot_head import CV_FOLDS, analyse_tag, cv_folds, load_tag
    fabricate_features(np.random.default_rng(1), sites={k: SITES[k] for k in ('messidor', 'ddr', 'idrid')})
    loaded = load_tag('r_ce')
    _, lam_rows, fits = analyse_tag('r_ce', [10], 2, 0, loaded=loaded, all_dev=True, keep_fits=True)
    assert ('idrid', -1, 0) in fits
    for target in ('ddr', 'idrid'):
        alt = copy.deepcopy(loaded)
        ids, y, F = alt['data'][target]['dev']
        rng = np.random.default_rng(2)
        alt['data'][target]['dev'] = (ids, rng.integers(0, K, len(y)), rng.normal(size=F.shape))
        _, lam_alt, _ = analyse_tag('r_ce', [10], 2, 0, loaded=alt, all_dev=True)
        a = [r for r in lam_rows if r['dataset'] == target and r['n'] == -1]
        b = [r for r in lam_alt if r['dataset'] == target and r['n'] == -1]
        assert len(a) == 1 and pd.DataFrame(a).equals(pd.DataFrame(b)), target
    # ties -> larger lambda
    from tools.fewshot_head import LAMBDAS, pick_lambda
    Q = {(o, -1, lam): 0.5 for o in ('a', 'b') for lam in LAMBDAS}
    assert pick_lambda(Q, ['a', 'b'], -1)[0] == max(LAMBDAS)
    # folds: deterministic, every grade spread over the folds
    y = np.random.default_rng(3).choice(K, 200, p=[0.5, 0.1, 0.2, 0.1, 0.1])
    f1, f2 = cv_folds(y, CV_FOLDS, 'ddr', 0), cv_folds(y, CV_FOLDS, 'ddr', 0)
    assert np.array_equal(f1, f2) and set(f1) == set(range(CV_FOLDS))
    for c in range(K):
        cnt = np.bincount(f1[y == c], minlength=CV_FOLDS)
        assert cnt.max() - cnt.min() <= 1
    assert not np.array_equal(f1, cv_folds(y, CV_FOLDS, 'idrid', 0))


def test_new_site_is_scored_but_never_changes_the_original_sites():
    fabricate_features(np.random.default_rng(4))
    base = ['--tags', 'r_ce', '--ns', '10', '--draws', '2', '--all_dev', '--per_grade']
    out_a = os.path.join('results', 'master', 'u_a', 'fewshot_head_draws.csv')
    out_b = os.path.join('results', 'master', 'u_b', 'fewshot_head_draws.csv')
    _run(base + ['--out', out_a])
    _run(base + ['--out', out_b, '--datasets', 'messidor,ddr,deepdrid,idrid,sustech'])
    a, b = pd.read_csv(out_a), pd.read_csv(out_b)
    assert 'sustech' not in set(a['dataset']) and 'sustech' in set(b['dataset'])
    pd.testing.assert_frame_equal(a, b[b['dataset'] != 'sustech'].reset_index(drop=True))
    lb = pd.read_csv(os.path.join(os.path.dirname(out_b), 'fewshot_head_lambda.csv'))
    s = lb[lb['dataset'] == 'sustech']
    assert len(s) == 2 and set(s['chosen_from']) == {'messidor,ddr,deepdrid,idrid'}
    assert not lb.loc[lb['dataset'] != 'sustech', 'chosen_from'].str.contains('sustech').any()
