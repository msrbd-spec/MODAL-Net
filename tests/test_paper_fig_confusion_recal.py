"""tools/paper_fig_confusion_recal.py (review-1 C4c): confusion columns, row normalisation, head fallbacks, files."""
import os

import numpy as np
import pandas as pd
import pytest

from tools import paper_fig_confusion_recal as pf

K = 5
SITES = ('messidor', 'ddr', 'deepdrid', 'idrid')


def _cm(rng, n=200):
    y = rng.integers(0, K, n)
    p = np.clip(y - rng.integers(0, 2, n), 0, K - 1)
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K), y, p


def _summary(rng, head=None, sites=SITES):
    """recal_summary-like rows: argmax / all_dev_cuts with cm_i_j; head rows with `head` columns
    ('cm' -> cm_i_j, 'mean' -> cm_i_j_mean, None -> no confusion columns)."""
    rows = []
    for ds in sites:
        for m, n in (('argmax', 0), ('all_dev_cuts', -1), ('fewshot_head_ft', 100)):
            r = {'tag': 'p3b_joint', 'dataset': ds, 'method': m, 'n': n, 'qwk_mean': 0.8}
            cm = _cm(rng)[0]
            if m != 'fewshot_head_ft':
                r.update({f'cm_{i}_{j}': cm[i, j] for i in range(K) for j in range(K)})
            elif head == 'cm':
                r.update({f'cm_{i}_{j}': cm[i, j] for i in range(K) for j in range(K)})
            elif head == 'mean':
                r.update({f'cm_{i}_{j}_mean': cm[i, j] / 20.0 for i in range(K) for j in range(K)})
            rows.append(r)
    rows.append({'tag': 'p3b_joint', 'dataset': 'MEAN', 'method': 'argmax', 'n': 0, 'qwk_mean': 0.8})
    df = pd.DataFrame(rows)
    df.to_csv('summ.csv', index=False)
    return df


def test_row_normalise_and_confusion_from_row():
    cm = np.array([[3, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 2, 2, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 5]])
    R = pf.row_normalise(cm)
    assert np.allclose(R[0], [0.75, 0.25, 0, 0, 0]) and np.all(np.isnan(R[1]))
    assert np.allclose(np.nansum(R, 1)[[0, 2, 3, 4]], 1.0)
    s = pd.Series({f'cm_{i}_{j}': cm[i, j] for i in range(K) for j in range(K)})
    assert np.array_equal(pf.confusion_from_row(s), cm)
    s2 = pd.Series({**{f'cm_{i}_{j}': np.nan for i in range(K) for j in range(K)},
                    **{f'cm_{i}_{j}_mean': cm[i, j] / 4 for i in range(K) for j in range(K)}})
    assert np.allclose(pf.row_normalise(pf.confusion_from_row(s2)), R, equal_nan=True)   # mean == sum, normalised
    assert pf.confusion_from_row(pd.Series({'qwk_mean': 0.8})) is None


@pytest.mark.parametrize('head', ['cm', 'mean'])
def test_three_rules_drawn_when_head_confusion_present(head, capsys):
    _summary(np.random.default_rng(0), head=head)
    pf.main(['--summary', 'summ.csv', '--out', 'figs/f', '--head_preds_dir', ''])
    assert os.path.isfile('figs/f.png') and os.path.isfile('figs/f.pdf')
    out = capsys.readouterr().out
    assert 'argmax, all_dev_cuts, head' in out and 'note' not in out
    from PIL import Image
    w, h = Image.open('figs/f.png').size
    assert w > 2000 and h > 1500                                       # 300 dpi, 3 x 4 panels
    with pytest.raises(SystemExit):                                    # never overwrites silently
        pf.main(['--summary', 'summ.csv', '--out', 'figs/f'])
    pf.main(['--summary', 'summ.csv', '--out', 'figs/f', '--overwrite', '--head_preds_dir', ''])


def test_two_rules_with_note_when_head_confusion_absent(capsys):
    _summary(np.random.default_rng(1), head=None)
    pf.main(['--summary', 'summ.csv', '--out', 'figs/g', '--head_preds_dir', ''])
    out = capsys.readouterr().out
    assert 'note: no head fine-tuning' in out and 'rules drawn: argmax, all_dev_cuts;' in out
    assert os.path.isfile('figs/g.png') and os.path.isfile('figs/g.pdf')


def test_head_fallback_from_stored_predictions():
    rng = np.random.default_rng(2)
    _summary(rng, head=None)
    exp = os.path.join('results', 'phase3b_joint', 'p3b_joint')
    hd = os.path.join('results', 'master', 'recal_r1', 'head_preds')
    os.makedirs(exp)
    os.makedirs(hd)
    want = {}
    for k, ds in enumerate(SITES):
        n = 60
        ids = np.array([f'{ds}_{i:03d}' for i in range(n)])
        y = rng.integers(0, K, n)
        np.savez(os.path.join(exp, f'predictions_{ds}_test.npz'), ids=ids, y_true=y,
                 y_prob=rng.dirichlet(np.ones(K), n))
        pred = np.stack([np.clip(y - rng.integers(0, 2, n), 0, K - 1) for _ in range(3)])
        perm = rng.permutation(n)
        if k == 0:                                                     # stored counts take precedence
            cm = np.stack([np.bincount(y * K + p, minlength=K * K).reshape(K, K) for p in pred])
            np.savez(os.path.join(hd, f'head_preds_p3b_joint_{ds}_n100.npz'), draw=np.arange(3), ids=ids[perm],
                     pred=pred[:, perm], cm=cm)
        else:
            np.savez(os.path.join(hd, f'head_preds_p3b_joint_{ds}_n100.npz'), draw=np.arange(3), ids=ids[perm],
                     pred=pred[:, perm])
        want[ds] = sum(np.bincount(y * K + p, minlength=K * K).reshape(K, K) for p in pred)
    summ = pd.read_csv('summ.csv')
    data, notes = pf.collect(summ, 'p3b_joint', list(SITES), 100, hd, exp)
    assert not notes and 'head' in data
    for ds in SITES:
        assert np.array_equal(data['head'][ds][0], want[ds])
    pf.main(['--summary', 'summ.csv', '--out', 'figs/h'])              # default paths find the files
    assert os.path.isfile('figs/h.png')


def test_missing_inputs_fail_loudly():
    with pytest.raises(SystemExit, match='not found'):
        pf.main(['--summary', 'nope.csv', '--out', 'figs/x'])
    df = _summary(np.random.default_rng(3), head=None)
    df = df[~((df['dataset'] == 'ddr') & (df['method'] == 'all_dev_cuts'))]
    df.to_csv('summ.csv', index=False)
    with pytest.raises(SystemExit, match='all_dev_cuts'):
        pf.main(['--summary', 'summ.csv', '--out', 'figs/x', '--head_preds_dir', ''])
