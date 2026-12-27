"""Review-3 code (2026-12-24):
  tools/review3_messidor_clean_test.py   Messidor-2 TEST images whose fellow eye is not in DEV
  tools/recalibration_suite.py           --test_subset (score one dataset on a listed subset of its TEST images)
"""
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from tests.test_recal_r1 import HEAD, R1_FLAGS, SUITE, SUITE_SMALL, _run, fabricate_r1

K = 5


# ---------------------------------------------------------------------------
# review3_messidor_clean_test
# ---------------------------------------------------------------------------

def _groups():
    # e1: both eyes TEST (clean); e2: DEV + TEST (fellow); e3: both DEV; e4: single TEST image (clean);
    # e5: DEV + TEST (fellow)
    rows = [('a1', 'test', 'e1'), ('a2', 'test', 'e1'), ('b1', 'dev', 'e2'), ('b2', 'test', 'e2'),
            ('c1', 'dev', 'e3'), ('c2', 'dev', 'e3'), ('d1', 'test', 'e4'), ('f1', 'test', 'e5'), ('f2', 'dev', 'e5')]
    return pd.DataFrame(rows, columns=['id_code', 'split', 'group']).assign(source='exam_file')


def test_clean_test_lists_test_images_without_a_dev_fellow():
    from tools.review3_messidor_clean_test import clean_test
    clean, r = clean_test(_groups())
    assert list(clean['id_code']) == ['a1', 'a2', 'd1']
    assert r['n_test'] == 5 and r['n_dev'] == 4 and r['n_exams'] == 5 and r['n_exams_test'] == 4
    assert r['n_exams_both_splits'] == 2 and r['n_dev_images_fellow_in_test'] == 2
    assert r['n_test_images_fellow_in_dev'] == 2 and r['n_exams_one_test_image'] == 3
    assert r['n_test_clean_images'] == 3 and r['n_test_clean_exams'] == 2
    # clean + fellow-eye TEST images = all TEST images
    assert r['n_test_clean_images'] + r['n_test_images_fellow_in_dev'] == r['n_test']


def test_clean_test_run_writes_files_and_refuses_heuristic_groups():
    from tools.review3_messidor_clean_test import run
    _groups().to_csv('g.csv', index=False)
    r = run('g.csv', 'out')
    assert pd.read_csv(os.path.join('out', 'messidor_test_clean.csv'))['id_code'].tolist() == ['a1', 'a2', 'd1']
    assert r['exam_file_share'] == 1.0 and os.path.isfile(os.path.join('out', 'messidor_clean_report.json'))
    _groups().assign(source='heuristic').to_csv('h.csv', index=False)
    with pytest.raises(ValueError, match='official examination file'):
        run('h.csv', 'out2')
    with pytest.raises(FileNotFoundError):
        run('nope.csv', 'out3')
    _groups().assign(split='train').to_csv('s.csv', index=False)
    with pytest.raises(ValueError, match='unexpected split'):
        run('s.csv', 'out4')


# ---------------------------------------------------------------------------
# recalibration_suite --test_subset
# ---------------------------------------------------------------------------

def test_set_test_subset_parsing_and_mask():
    from tools import recalibration_suite as rs
    assert rs.set_test_subset([]) == {} and rs._subset_mask('messidor', ['a', 'b']) is None
    pd.DataFrame({'id_code': ['b.png', 'c']}).to_csv('keep.csv', index=False)
    try:
        rs.set_test_subset(['messidor=keep.csv'])
        m = rs._subset_mask('messidor', np.array(['a', 'b', 'c']))          # 'b.png' matches 'b' by stem
        assert m.tolist() == [False, True, True]
        assert rs._subset_mask('ddr', ['a']) is None
        with pytest.raises(ValueError, match='not TEST ids'):
            rs._subset_mask('messidor', np.array(['a', 'b']))               # 'c' is not a TEST id
    finally:
        rs.set_test_subset([])
    with pytest.raises(FileNotFoundError):
        rs.set_test_subset(['messidor=nope.csv'])
    with pytest.raises(ValueError, match='expected dataset=path'):
        rs.set_test_subset(['messidor'])
    pd.DataFrame({'x': ['a']}).to_csv('bad.csv', index=False)
    with pytest.raises(ValueError, match='id_code'):
        rs.set_test_subset(['messidor=bad.csv'])
    rs.set_test_subset([])


def test_blank_unsubset_head_rows():
    from tools import recalibration_suite as rs
    d = pd.DataFrame({'tag': 't', 'dataset': ['messidor', 'messidor', 'ddr', 'messidor'],
                      'method': ['fewshot_head_ft', 'fewshot_head_ft', 'fewshot_head_ft', 'argmax'],
                      'qwk': [0.5, 0.6, 0.7, 0.8]})
    for m in rs.DRAW_METRICS:
        if m not in d:
            d[m] = 0.1
    pd.DataFrame({'id_code': ['x']}).to_csv('keep.csv', index=False)
    try:
        assert rs.blank_unsubset_head_rows(d.copy(), set(), rs.Notes()) == 0      # no subset: nothing changes
        rs.set_test_subset(['messidor=keep.csv'])
        n = rs.blank_unsubset_head_rows(d, {0}, rs.Notes())
    finally:
        rs.set_test_subset([])
    assert n == 1 and d.loc[0, 'qwk'] == 0.5 and np.isnan(d.loc[1, 'qwk'])
    assert d.loc[2, 'qwk'] == 0.7 and d.loc[3, 'qwk'] == 0.8


def _numeric_equal(a, b, cols):
    for c in cols:
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        assert np.allclose(x, y, atol=1e-9, equal_nan=True), c


def test_suite_test_subset_end_to_end():
    from src.evaluation.cutpoints import grade_metrics
    from src.utils.config import find_exp
    from tools.adaptation_curve import _load
    lab = fabricate_r1(np.random.default_rng(11))
    full_out, sub_out = os.path.join('results', 'master', 'full'), os.path.join('results', 'master', 'sub')
    head_dir = os.path.join(full_out, 'head_preds')
    _run(HEAD, ['--tags', 'r_ce', '--ns', '10,25', '--draws', '3', '--all_dev', '--per_grade',
                '--save_preds', head_dir, '--out', os.path.join(full_out, 'fewshot_head_draws.csv')])
    os.makedirs(sub_out, exist_ok=True)
    shutil.copy(os.path.join(full_out, 'fewshot_head_draws.csv'), sub_out)
    common = ['--tags', 'r_ce'] + SUITE_SMALL + R1_FLAGS + ['--head_preds', head_dir]
    _run(SUITE, common + ['--out_dir', full_out, '--fig_dir', os.path.join(full_out, 'figures')])

    ids_test = sorted(lab[('messidor', 'test')][0])
    keep = ids_test[::2]
    pd.DataFrame({'id_code': [f'{i}.png' for i in keep]}).to_csv('keep.csv', index=False)   # stems must match
    out = _run(SUITE, common + ['--out_dir', sub_out, '--fig_dir', os.path.join(sub_out, 'figures'),
                                '--test_subset', 'messidor=keep.csv'])
    assert 'TEST restricted for messidor' in out and f'TEST restricted to {len(keep)} of {len(ids_test)}' in out
    assert 'attached stored head predictions for 12' in out

    sf, ss = (pd.read_csv(os.path.join(o, 'recal_summary.csv')) for o in (full_out, sub_out))
    cf, cs = (pd.read_csv(os.path.join(o, 'recal_compare.csv')) for o in (full_out, sub_out))
    key = ['tag', 'dataset', 'method', 'n']
    # every other site: identical summary and comparison rows (DEV, fits and their TEST resamples unchanged)
    for f, s, k in ((sf, ss, key), (cf, cs, ['reference', 'tag', 'dataset', 'method', 'n', 'metric'])):
        other = ~f['dataset'].isin(['messidor']) & ~f['dataset'].str.startswith('MEAN')
        a = f[other].sort_values(k).reset_index(drop=True)
        b = s[~s['dataset'].isin(['messidor']) & ~s['dataset'].str.startswith('MEAN')].sort_values(k).reset_index(drop=True)
        assert len(a) == len(b) and len(a) > 0
        num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
        _numeric_equal(a, b, num)
    # Messidor-2: scored on the kept images only
    m = ss[ss['dataset'] == 'messidor']
    assert (m['n_test'] == len(keep)).all()
    ids, y, P = _load(find_exp('r_ce'), 'messidor', 'test')
    sel = np.isin(ids, keep)
    q = grade_metrics(y[sel], P[sel].argmax(1), K)['qwk']
    assert abs(m[m['method'] == 'argmax']['qwk_mean'].iloc[0] - q) < 1e-5
    assert (cs.loc[cs['dataset'] == 'messidor', 'bootstrap_unit'].astype(str).str.contains('TEST subset')).all()
    # head rows recomputed from the stored predictions on the kept images
    with np.load(os.path.join(head_dir, 'head_preds_r_ce_messidor_n25.npz')) as f:
        hp_ids, hp_draw, hp_pred = f['ids'].astype(str), f['draw'], f['pred']
    assert np.array_equal(hp_ids, ids)
    want = np.mean([grade_metrics(y[sel], hp_pred[i][sel], K)['qwk'] for i in range(len(hp_draw))])
    h = m[(m['method'] == 'fewshot_head_ft') & (m['n'] == 25)].iloc[0]
    assert abs(h['qwk_mean'] - want) < 1e-5 and np.isfinite(m[m['method'] == 'all_dev_head_ft']['qwk_mean']).all()
    assert abs(h['qwk_mean'] - sf[(sf['dataset'] == 'messidor') & (sf['method'] == 'fewshot_head_ft')
                                  & (sf['n'] == 25)]['qwk_mean'].iloc[0]) > 0 or len(keep) == len(ids_test)
    # MEAN = mean of the per-site values, with Messidor-2 on its subset
    s = ss[(ss['method'] == 'argmax') & (ss['n'] == 0)].set_index('dataset')
    assert abs(s.loc['MEAN', 'qwk_mean'] - s.loc[['messidor', 'ddr', 'deepdrid', 'idrid'], 'qwk_mean'].mean()) < 1e-5
    notes = pd.read_csv(os.path.join(sub_out, 'recal_notes.csv'))
    assert notes.astype(str).apply(lambda r: r.str.contains('TEST restricted').any(), axis=1).any()


def test_suite_test_subset_rejects_ids_outside_test():
    import subprocess
    import sys
    fabricate_r1(np.random.default_rng(12))
    pd.DataFrame({'id_code': ['not_a_test_image']}).to_csv('keep.csv', index=False)
    r = subprocess.run([sys.executable, SUITE, '--tags', 'r_ce'] + SUITE_SMALL +
                       ['--out_dir', 'o', '--fig_dir', 'o/f', '--test_subset', 'messidor=keep.csv'],
                       capture_output=True, text=True)
    assert r.returncode != 0 and 'not TEST ids' in (r.stdout + r.stderr)
