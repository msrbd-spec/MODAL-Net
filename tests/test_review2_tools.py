"""Review-2 server tools on fabricated data (no network, no GPU; cwd = a temporary project, see conftest.py).

  tools/loso_selection.py          stages 6 and 10 (reference training sources dropped from the selection sites)
  tools/recalibration_suite.py     --group_override (bootstrap clusters from a file)
  tools/review2_head_ranking.py    C-index / referable AUROC after head fine-tuning, same fits as fewshot_head
  tools/review2_audit_counts.py    grade counts of the exact few-label draws
  tools/review2_grade1_nodr.py     P(grade 1 | no DR) by prediction type
  tools/shift_decomposition.py     --target_pred single_fold
  tools/review2_messidor_exams.py  examination groups (exam file / heuristic)
  tools/review2_eyepacs_subset.py  the EyePACS subset of a joint run
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml

K = 5


# ---------------------------------------------------------------------------
# loso_selection: stages 6 and 10
# ---------------------------------------------------------------------------

def _loso_make(phase, tag, train_sources, y_oof, oof_err, y_dev, dev_err, sites):
    from tests.test_loso_selection import _probs
    ed = os.path.join('results', phase, tag)
    os.makedirs(ed, exist_ok=True)
    np.savez(os.path.join(ed, 'oof.npz'), ids=np.arange(len(y_oof)), y=y_oof, P=_probs(y_oof, oof_err))
    for s in sites:
        name = 'predictions_external_dev.npz' if s == 'messidor' else f'predictions_{s}_dev.npz'
        np.savez(os.path.join(ed, name), ids=np.array([f'{s}_{i}' for i in range(len(y_dev[s]))]), y=y_dev[s],
                 P=_probs(y_dev[s], dev_err[s]))
    pd.DataFrame([{'phase': phase, 'experiment': tag, 'winner_eligible': 'true', 'train_sources': train_sources,
                   'decision': '', 'is_winner': ''}]).to_csv(os.path.join(ed, 'summary.csv'), index=False)


@pytest.fixture
def fast_loso(monkeypatch):
    import src.evaluation.tables as tables
    import tools.loso_selection as loso
    real_p, real_m = tables._paired, tables._paired_multi
    monkeypatch.setattr(tables, '_paired', lambda y, a, b, fn, B, seed=0, alpha=0.05: real_p(y, a, b, fn, min(B, 60), seed, alpha))
    monkeypatch.setattr(tables, '_paired_multi', lambda per, fn, B, seed=0: real_m(per, fn, min(B, 60), seed))
    monkeypatch.setattr(loso, '_paired', tables._paired)
    monkeypatch.setattr(loso, '_paired_multi', tables._paired_multi)
    return loso


def test_loso_stage6_and_stage10_drop_reference_training_sites(fast_loso):
    loso = fast_loso
    assert loso.PHASES['phase4j_label_loss'] == ('6', 'p3b_joint')
    assert loso.PHASES['phase10_ms_ddr'] == ('10', 'p10d_ce')
    assert loso.PHASES['phase10_ms_deepdrid'] == ('10', 'p10q_ce')
    sites = ('messidor', 'ddr', 'deepdrid', 'idrid')
    rng = np.random.default_rng(3)
    y_oof = rng.integers(0, 5, 300)
    y_dev = {s: rng.integers(0, 5, 150) for s in sites}
    allv = lambda v: {s: v for s in sites}  # noqa: E731
    _loso_make('phase3b_joint', 'p3b_joint', 'aptos,eyepacs', y_oof, 30, y_dev, allv(60), sites)
    _loso_make('phase4j_label_loss', 'p4j_a', 'aptos,eyepacs', y_oof, 30, y_dev, allv(30), sites)
    _loso_make('phase4j_label_loss', 'p4j_b', 'aptos,eyepacs', y_oof, 31, y_dev, allv(50), sites)
    _loso_make('phase10_ms_ddr', 'p10d_ce', 'aptos,eyepacs,ddr', y_oof, 30, y_dev, allv(60), sites)
    _loso_make('phase10_ms_ddr', 'p10d_x', 'aptos,eyepacs,ddr', y_oof, 30, y_dev, allv(30), sites)
    out = os.path.join('results', 'master', 'review2', 'loso')
    loso.main(['--phases', 'phase4j_label_loss,phase10_ms_ddr', '--out_dir', out])
    w = pd.read_csv(os.path.join(out, 'loso_winners.csv'))
    s6 = w[w['phase'] == 'phase4j_label_loss']
    s10 = w[w['phase'] == 'phase10_ms_ddr']
    assert set(s6['left_out']) == set(sites) and set(s6['stage'].astype(str)) == {'6'}
    assert set(s10['left_out']) == {'messidor', 'deepdrid', 'idrid'}          # DDR = training source: never a site
    assert not any('ddr' in str(d).split(',') for d in s10['dev_sets'])
    assert set(s6['winner_full']) == {'p4j_a'}
    # the recorded phase folders are untouched apart from the suffixed report-only tables
    assert not os.path.exists(os.path.join('results', 'phase4j_label_loss', 'WINNER.txt'))


# ---------------------------------------------------------------------------
# recalibration_suite --group_override
# ---------------------------------------------------------------------------

def test_group_override_reads_file_and_default_unchanged():
    from tools import recalibration_suite as rs
    os.makedirs(os.path.join('splits', 'external'), exist_ok=True)
    ids = np.array([f'img{i}' for i in range(6)])
    pd.DataFrame({'id_code': [f'{i}.png' for i in ids], 'group': [f'g{i}' for i in range(6)]}).to_csv(
        os.path.join('splits', 'external', 'messidor_test.csv'), index=False)
    notes = rs.Notes()
    rs.set_group_override([])
    g, unit = rs._split_groups('messidor', ids, 'test', 't', notes)
    assert unit == 'image' and list(g) == [f'g{i}' for i in range(6)]
    pd.DataFrame({'id_code': ids, 'group': ['e0', 'e0', 'e1', 'e1', 'e2', 'e3']}).to_csv('ex.csv', index=False)
    rs.set_group_override(['messidor=ex.csv'])
    try:
        g, unit = rs._split_groups('messidor', ids, 'test', 't', notes)
        assert unit.startswith('override cluster (4 groups / 6 images)') and list(g[:2]) == ['e0', 'e0']
        g2, unit2 = rs._split_groups('ddr', ids, 'test', 't', notes)          # other datasets untouched
        assert unit2.startswith('image')
        with pytest.raises(ValueError, match='missing'):
            rs._split_groups('messidor', np.array(['img0', 'zzz']), 'test', 't', notes)
    finally:
        rs.set_group_override([])
    with pytest.raises(FileNotFoundError):
        rs.set_group_override(['messidor=nope.csv'])
    with pytest.raises(SystemExit):
        rs.main(['--tags', 'x', '--group_override', 'messidor'])


# ---------------------------------------------------------------------------
# head ranking (same fits as fewshot_head) and audit counts (same draws)
# ---------------------------------------------------------------------------

def test_matched_grades_counts_and_order():
    from tools.review2_head_ranking import matched_grades
    rng = np.random.default_rng(1)
    E = rng.normal(size=200)
    pred = rng.integers(0, 5, 200)
    m = matched_grades(E, pred)
    assert np.array_equal(np.bincount(m, minlength=5), np.bincount(pred, minlength=5))
    o = np.argsort(E, kind='stable')
    assert np.all(np.diff(m[o]) >= 0)                               # monotone in E


def test_head_ranking_reproduces_fewshot_head_and_scores():
    from tests.test_fewshot_head_r1 import fabricate_features
    from tools import fewshot_head, review2_head_ranking as hr
    fabricate_features(np.random.default_rng(0))
    pdir = os.path.join('results', 'master', 'r1', 'head_preds')
    out1 = os.path.join('results', 'master', 'r1', 'fewshot_head_draws.csv')
    fewshot_head.main(['--tags', 'r_ce', '--ns', '10,25', '--draws', '3', '--all_dev', '--save_preds', pdir,
                       '--out', out1])
    out = os.path.join('results', 'master', 'review2', 'head_ranking')
    hr.main(['--tags', 'r_ce', '--ns', '10,25', '--draws', '3', '--all_dev', '--B', '40', '--check_preds', pdir,
             '--out_dir', out])
    d = pd.read_csv(os.path.join(out, 'head_ranking_draws.csv'))
    s = pd.read_csv(os.path.join(out, 'head_ranking_summary.csv'))
    fh_rows = pd.read_csv(out1)
    assert len(d[d['method'] != 'original_head']) == len(fh_rows)
    ft = d[d['method'] != 'original_head']
    assert (ft['preds_mismatch'] == 0).all()                         # identical grades to the Review-1 files
    assert np.allclose(ft['qwk'], ft['qwk_fewshot_head'], atol=2e-6)
    assert (d.loc[d['method'] == 'original_head', 'orig_vs_predfile_maxabs'] < 1e-6).all()
    assert set(s['dataset']) == {'messidor', 'ddr', 'deepdrid', 'idrid', 'MEAN'}
    assert set(s['n']) == {10, 25, -1}
    for c in ('d_c_index', 'd_c_index_lo', 'd_c_index_hi', 'qwk_ranking_part_lo', 'd_auroc_referable_hi'):
        assert s[c].notna().all()
    assert (s['d_c_index_lo'] <= s['d_c_index_hi']).all()
    assert ((ft['c_index'] > 0.5) & (ft['c_index'] <= 1)).all()
    np.testing.assert_allclose(ft['qwk'] - ft['qwk_matched_original'], ft['qwk_ranking_part'], atol=2e-6)


def test_audit_counts_match_the_draws():
    from tests.test_fewshot_head_r1 import fabricate_features
    from tools import review2_audit_counts as ac
    from tools.adaptation_curve import _draw_indices, _load
    fabricate_features(np.random.default_rng(2))
    rows = [{'tag': 'r_ce', 'dataset': 'ddr', 'method': 'argmax', 'info': 'none', 'n': 0, 'draw': 0, 'qwk': 0.5,
             'mild_recall': 0.2}]
    for j in range(4):
        rows.append({'tag': 'r_ce', 'dataset': 'ddr', 'method': 'fewshot_plain', 'info': 'n_labels', 'n': 25,
                     'draw': j, 'qwk': 0.4 + 0.05 * j, 'mild_recall': 0.1})
    pd.DataFrame(rows).to_csv('recal_draws.csv', index=False)
    out = os.path.join('results', 'master', 'review2', 'audit')
    ac.main(['--tags', 'r_ce', '--ns', '10,25', '--draws', '4', '--recal_draws', 'recal_draws.csv', '--out_dir', out])
    t = pd.read_csv(os.path.join(out, 'audit_draw_counts.csv'))
    s = pd.read_csv(os.path.join(out, 'audit_count_summary.csv'))
    y = _load(os.path.join('results', 'phase3b_joint', 'r_ce'), 'ddr', 'dev')[1]
    idx = _draw_indices(len(y), 25, 4, 'ddr', 0)
    r = t[(t['dataset'] == 'ddr') & (t['n'] == 25)].sort_values('draw')
    assert np.array_equal(r[[f'g{k}' for k in range(K)]].to_numpy(), np.stack([np.bincount(y[i], minlength=K) for i in idx]))
    assert (t[[f'g{k}' for k in range(K)]].sum(1) == t['n']).all()
    assert np.allclose(r['qwk_fewshot_plain'], [0.4, 0.45, 0.5, 0.55])
    row = s[(s['dataset'] == 'ddr') & (s['n'] == 25)].iloc[0]
    assert row['below_argmax_fewshot_plain'] == 2 and row['qwk_min_fewshot_plain'] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# grade-1 probability of no-DR images
# ---------------------------------------------------------------------------

def test_grade1_nodr_by_prediction_type():
    from src.evaluation.metrics import apply_temperature
    from tools import review2_grade1_nodr as g1
    rng = np.random.default_rng(5)
    ed = os.path.join('results', 'phase3b_joint', 'r_x')
    os.makedirs(ed)
    pd.DataFrame([{'phase': 'phase3b_joint', 'experiment': 'r_x', 'train_sources': 'aptos'}]).to_csv(
        os.path.join(ed, 'summary.csv'), index=False)
    T = 1.4

    def folds(n):
        F = rng.dirichlet(np.ones(K), size=(3, n))
        return F

    y_o = rng.integers(0, K, 300)
    np.savez(os.path.join(ed, 'oof.npz'), ids=np.arange(300), y_true=y_o, y_prob=rng.dirichlet(np.ones(K), 300))
    for name, n in (('aptos_test', 120), ('ddr_dev', 80), ('ddr_test', 90)):
        F = folds(n)
        raw = F.mean(0)
        np.savez(os.path.join(ed, f'predictions_{name}.npz'), ids=np.arange(n), y_true=rng.integers(0, K, n),
                 y_prob=apply_temperature(raw, T), y_prob_raw=raw, y_prob_folds=F)
    out = os.path.join('results', 'master', 'review2', 'g1', 'grade1_nodr.csv')
    g1.main(['--tags', 'r_x', '--out', out])
    d = pd.read_csv(out)
    assert np.allclose(d['T'].dropna(), T, atol=1e-6)
    with np.load(os.path.join(ed, 'predictions_aptos_test.npz')) as f:
        y, F = f['y_true'], f['y_prob_folds']
    m = y == 0
    exp_single = np.mean([F[k][m, 1].mean() for k in range(3)])
    r = d[(d['set'] == 'aptos_test') & (d['pred_type'] == 'single_fold') & (d['scale'] == 'raw')]
    assert r['mean_p1_nodr'].iloc[0] == pytest.approx(exp_single, abs=2e-6)
    r = d[(d['set'] == 'aptos_test') & (d['pred_type'] == 'ensemble') & (d['scale'] == 'raw')]
    assert r['mean_p1_nodr'].iloc[0] == pytest.approx(F.mean(0)[m, 1].mean(), abs=2e-6)
    assert set(d['set']) == {'aptos_oof', 'aptos_test', 'ddr_dev', 'ddr_test'}


# ---------------------------------------------------------------------------
# shift decomposition with single-fold site predictions
# ---------------------------------------------------------------------------

def _add_folds(identical, rng):
    for root, _, files in os.walk('results'):
        for f in files:
            if f.startswith('predictions_') and f.endswith('.npz'):
                p = os.path.join(root, f)
                with np.load(p) as z:
                    d = dict(z)
                P = d['y_prob_raw']
                if identical:
                    F = np.stack([P, P, P])
                else:
                    noise = rng.dirichlet(np.ones(K) * 20, size=(3, len(P)))
                    F = 0.7 * P[None] + 0.3 * noise
                d['y_prob_folds'] = F
                np.savez(p, **d)


def test_shift_decomposition_single_fold_option():
    from tests.test_shift_decomposition import _fabricate
    from tools import shift_decomposition as sd
    _fabricate()
    _add_folds(True, None)
    a, b = os.path.join('results', 'master', 'sd_a'), os.path.join('results', 'master', 'sd_b')
    for out, extra in ((a, []), (b, ['--target_pred', 'single_fold'])):
        sd.main(['--tags', 'r_prior', '--R', '4', '--out_dir', out, '--fig_stem', os.path.join(out, 'fig')] + extra)
    ca = pd.read_csv(os.path.join(a, 'shift_decomposition_contrasts.csv'))
    cb = pd.read_csv(os.path.join(b, 'shift_decomposition_contrasts.csv'))
    pd.testing.assert_frame_equal(ca, cb)                         # identical folds -> identical results
    nb = pd.read_csv(os.path.join(b, 'shift_decomposition_notes.csv'))
    assert nb['method'].eq('target_pred').any()
    _add_folds(False, np.random.default_rng(9))
    c = os.path.join('results', 'master', 'sd_c')
    sd.main(['--tags', 'r_prior', '--R', '4', '--out_dir', c, '--fig_stem', os.path.join(c, 'fig'),
             '--target_pred', 'single_fold'])
    cc = pd.read_csv(os.path.join(c, 'shift_decomposition_contrasts.csv'))
    assert not np.allclose(cc['mean'].fillna(0), ca['mean'].fillna(0))
    assert list(cc.columns) == list(ca.columns) and len(cc) == len(ca)


# ---------------------------------------------------------------------------
# Messidor-2 examination groups
# ---------------------------------------------------------------------------

def _messidor_world(with_exam_file):
    ids_orig = ['20051020_43808_0100_PP.png', '20051020_43832_0100_PP.png', '20051020_44001_0100_PP.png',
                '20051020_44010_0100_PP.png', '20060101_100_0100_PP.png']
    ids_ext = ['IM000001.JPG', 'IM000002.JPG', 'IM000004.JPG', 'IM000005.JPG', 'IM000009.JPG']
    ids = ids_orig + ids_ext
    os.makedirs(os.path.join('splits', 'external'), exist_ok=True)
    dev = ids[:4] + ids[5:7]
    test = [i for i in ids if i not in dev]
    for split, s in (('dev', dev), ('test', test)):
        pd.DataFrame({'id_code': s, 'diagnosis': 0, 'path': '',
                      'group': [i.split('_')[0] + '_' + i.split('_')[1] if '_' in i else i for i in s]}).to_csv(
            os.path.join('splits', 'external', f'messidor_{split}.csv'), index=False)
    os.makedirs(os.path.join('datasets', 'Messidor_2'), exist_ok=True)
    pd.DataFrame({'id_code': ids}).to_csv(os.path.join('datasets', 'Messidor_2', 'messidor_data.csv'), index=False)
    with open(os.path.join('configs', 'config.yaml')) as fh:
        c = yaml.safe_load(fh)
    c['paths']['messidor']['csv'] = 'datasets/Messidor_2/messidor_data.csv'
    with open('cfg_test.yaml', 'w') as fh:
        yaml.safe_dump(c, fh)
    if with_exam_file:
        with open(os.path.join('datasets', 'Messidor_2', 'messidor-2.csv'), 'w') as fh:
            fh.write('Exam;Left;Right\n')
            fh.write('ex1;20051020_43808_0100_PP.png;20051020_44001_0100_PP.png\n')
            fh.write('ex2;20051020_43832_0100_PP.png;20051020_44010_0100_PP.png\n')
            fh.write('ex3;20060101_100_0100_PP.png;IM000001.JPG\n')
            fh.write('ex4;IM000002.JPG;IM000004.JPG\n')
            fh.write('ex5;IM000005.JPG;IM000009.JPG\n')
    return ids


def test_messidor_exams_from_file():
    from tools import review2_messidor_exams as me
    _messidor_world(True)
    out = os.path.join('results', 'master', 'review2', 'messidor_exams')
    me.main(['--config', 'cfg_test.yaml', '--out_dir', out])
    r = json.load(open(os.path.join(out, 'messidor_exam_report.json')))
    assert r['mode'] == 'exam_file' and r['n_groups'] == 5 and r['group_sizes'] == {'2': 5}
    assert r['split_file_groups_all_singletons'] is True
    g = pd.read_csv(os.path.join(out, 'messidor_exam_groups.csv'))
    gg = dict(zip(g['id_code'], g['group']))
    assert gg['20051020_43808_0100_PP.png'] == gg['20051020_44001_0100_PP.png']
    assert r['n_exams_split_across_dev_test'] >= 1
    f = pd.read_csv(os.path.join(out, 'messidor_files_found.csv'))
    assert f['file'].str.endswith('messidor-2.csv').any()


def test_messidor_exams_heuristic_and_override_file_works():
    from tools import recalibration_suite as rs
    from tools import review2_messidor_exams as me
    ids = _messidor_world(False)
    out = os.path.join('results', 'master', 'review2', 'messidor_exams')
    me.main(['--config', 'cfg_test.yaml', '--out_dir', out])
    r = json.load(open(os.path.join(out, 'messidor_exam_report.json')))
    assert r['mode'] == 'heuristic'
    g = pd.read_csv(os.path.join(out, 'messidor_exam_groups.csv'))
    gg = dict(zip(g['id_code'], g['group']))
    assert gg['20051020_43808_0100_PP.png'] == gg['20051020_43832_0100_PP.png']      # same date, consecutive
    assert gg['20051020_44001_0100_PP.png'] == gg['20051020_44010_0100_PP.png']
    assert gg['IM000001.JPG'] == gg['IM000002.JPG'] and gg['IM000004.JPG'] == gg['IM000005.JPG']
    assert gg['IM000009.JPG'] != gg['IM000005.JPG']
    rs.set_group_override([f'messidor={os.path.join(out, "messidor_exam_groups.csv")}'])
    try:
        test_ids = pd.read_csv(os.path.join('splits', 'external', 'messidor_test.csv'))['id_code'].tolist()
        grp, unit = rs._split_groups('messidor', np.array([os.path.splitext(i)[0] for i in test_ids]), 'test', 't',
                                     rs.Notes())
        assert unit.startswith('override')
    finally:
        rs.set_group_override([])


# ---------------------------------------------------------------------------
# EyePACS subset
# ---------------------------------------------------------------------------

def test_eyepacs_subset_is_the_trainer_sample():
    from tools import review2_eyepacs_subset as ey
    rng = np.random.default_rng(4)
    os.makedirs(os.path.join('datasets', 'EyePACS'), exist_ok=True)
    lab = pd.DataFrame({'image': [f'{i}_left' for i in range(500)], 'level': rng.integers(0, 5, 500)})
    lab.to_csv(os.path.join('datasets', 'EyePACS', 'trainLabels.csv'), index=False)
    ed = os.path.join('results', 'phase3b_joint', 'p_joint')
    os.makedirs(ed)
    with open(os.path.join('configs', 'config.yaml')) as fh:
        c = yaml.safe_load(fh)
    c['paths']['eyepacs']['labels_csv'] = os.path.join('datasets', 'EyePACS', 'trainLabels.csv')
    c.update({'joint_eyepacs': True, 'eyepacs_max': 120, 'seed': 7})
    with open(os.path.join(ed, 'config.yaml'), 'w') as fh:
        yaml.safe_dump(c, fh)
    out = os.path.join('results', 'master', 'review2', 'eyepacs')
    ey.main(['--tags', 'p_joint', '--out_dir', out])
    sub = pd.read_csv(os.path.join(out, 'eyepacs_subset_p_joint.csv'))
    exp = lab.rename(columns={'image': 'id_code', 'level': 'diagnosis'}).sample(n=120, random_state=7)
    assert sub['id_code'].tolist() == exp['id_code'].tolist()
    cnt = pd.read_csv(os.path.join(out, 'eyepacs_subset_counts_p_joint.csv'))
    assert cnt['n_subset'].sum() == 120 and cnt['n_label_file'].sum() == 500
    info = json.load(open(os.path.join(out, 'eyepacs_subset_p_joint.json')))
    assert info['seed'] == 7 and info['rows_subset'] == 120 and info['joint_eyepacs'] is True
