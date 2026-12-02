"""tools/loso_selection.py (Review 1, C1a) and the select_out_suffix key of phase_select.

Synthetic phase folders in the temporary project of conftest.py (cwd = tmp folder). The bootstrap size of
phase_select and of the tool is capped at 100 draws here (same cap for both, so the numbers stay
consistent) to keep the test fast; the selection logic itself is unchanged.
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd
import pytest

import src.evaluation.tables as tables
import tools.loso_selection as loso
from src.evaluation.tables import phase_select

N_OOF, N_DEV = 300, 200
SITES = ('messidor', 'ddr', 'deepdrid', 'idrid')


@pytest.fixture
def fast(monkeypatch):
    real_p, real_m = tables._paired, tables._paired_multi

    def p(y, Pa, Pb, fn, B, seed=0, alpha=0.05):
        return real_p(y, Pa, Pb, fn, min(B, 100), seed, alpha)

    def m(per_ds, fn, B, seed=0):
        return real_m(per_ds, fn, min(B, 100), seed)

    for mod in (tables, loso):
        monkeypatch.setattr(mod, '_paired', p)
        monkeypatch.setattr(mod, '_paired_multi', m)


def _probs(y, n_err):
    """One-hot-like probabilities; the first n_err images are graded one step off (4 -> 3)."""
    pred = np.asarray(y).copy()
    e = pred[:n_err]
    pred[:n_err] = np.where(e < 4, e + 1, 3)
    P = np.eye(5)[pred] * 0.9 + 0.02
    return P / P.sum(axis=1, keepdims=True)


def _make(phase, tag, y_oof, oof_err, y_dev, dev_err):
    ed = os.path.join('results', phase, tag)
    os.makedirs(ed, exist_ok=True)
    np.savez(os.path.join(ed, 'oof.npz'), ids=np.arange(N_OOF), y=y_oof, P=_probs(y_oof, oof_err))
    for s in SITES:
        name = 'predictions_external_dev.npz' if s == 'messidor' else f'predictions_{s}_dev.npz'
        np.savez(os.path.join(ed, name), ids=np.array([f'{s}_{i}' for i in range(N_DEV)]), y=y_dev[s],
                 P=_probs(y_dev[s], dev_err[s]))
    pd.DataFrame([{'phase': phase, 'experiment': tag, 'winner_eligible': 'true', 'train_sources': 'aptos',
                   'decision': '', 'is_winner': ''}]).to_csv(os.path.join(ed, 'summary.csv'), index=False)


def _build():
    """Stage 3: p2b_none gains on Messidor DEV only (best OOF QWK), p2b_scaled gains everywhere.
    Stage 5: p3b_joint gains most on Messidor DEV, p3b_joint_w25 gains uniformly."""
    rng = np.random.default_rng(7)
    y_oof = rng.integers(0, 5, size=N_OOF)
    y_dev = {s: rng.integers(0, 5, size=N_DEV) for s in SITES}
    allv = lambda v: {s: v for s in SITES}
    _make('phase2a_recipe', 'p2a_reg', y_oof, 40, y_dev, allv(80))
    _make('phase2b_preprocess', 'p2b_none', y_oof, 38, y_dev, {'messidor': 0, 'ddr': 80, 'deepdrid': 80, 'idrid': 80})
    _make('phase2b_preprocess', 'p2b_scaled', y_oof, 39, y_dev, allv(40))
    _make('phase2b_preprocess', 'p2b_clahe_only', y_oof, 40, y_dev, allv(50))
    _make('phase3b_joint', 'p3b_joint', y_oof, 38, y_dev, {'messidor': 0, 'ddr': 40, 'deepdrid': 40, 'idrid': 40})
    _make('phase3b_joint', 'p3b_joint_w25', y_oof, 38, y_dev, allv(32))


def _hashes():
    out = {}
    for p in glob.glob(os.path.join('results', '**', '*'), recursive=True):
        if os.path.isfile(p) and '_loso_' not in os.path.basename(p):
            with open(p, 'rb') as fh:
                out[p] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _recorded_selection():
    """The recorded selections: stage 5 a full amended run (WINNER.txt, phase_table.csv, summaries),
    stage 3 an amended report-only table plus a WINNER.txt written earlier."""
    phase_select('phase3b_joint', 'p2b_none', cfg={'select_endpoint': 'amended'})
    phase_select('phase2b_preprocess', 'p2a_reg', cfg={'select_endpoint': 'amended', 'select_report_only': True})
    with open(os.path.join('results', 'phase2b_preprocess', 'WINNER.txt'), 'w') as fh:
        fh.write('p2b_none\nselected earlier\n')


def test_suffix_default_unchanged_and_guarded(fast):
    _build()
    phase, tp = 'phase2b_preprocess', os.path.join('results', 'phase2b_preprocess', 'phase_table_amended.csv')
    phase_select(phase, 'p2a_reg', cfg={'select_report_only': True})
    first = open(tp, 'rb').read()
    phase_select(phase, 'p2a_reg', cfg={'select_report_only': True, 'select_out_suffix': ''})
    assert open(tp, 'rb').read() == first                       # default '' = unchanged output
    w = phase_select(phase, 'p2a_reg', cfg={'select_report_only': True, 'select_dev_sets': ['ddr', 'idrid'],
                                            'select_out_suffix': '_loso_x'})
    assert open(tp, 'rb').read() == first                       # suffixed run never touches the original
    t = pd.read_csv(os.path.join('results', phase, 'phase_table_amended_loso_x.csv'))
    assert set(t['dev_sets_used']) == {'ddr,idrid'}
    assert w in set(t['experiment'])
    assert not os.path.exists(os.path.join('results', phase, 'WINNER.txt'))
    assert not os.path.exists(os.path.join('results', phase, 'phase_table.csv'))
    with pytest.raises(ValueError, match='select_report_only'):
        phase_select(phase, 'p2a_reg', cfg={'select_out_suffix': '_loso_x'})
    with pytest.raises(ValueError, match='plain file-name suffix'):
        phase_select(phase, 'p2a_reg', cfg={'select_report_only': True, 'select_out_suffix': '_a/b'})
    assert not os.path.exists(os.path.join('results', phase, 'WINNER.txt'))


def test_loso_end_to_end(fast, capsys):
    _build()
    _recorded_selection()
    before = _hashes()
    out = os.path.join('results', 'master', 'loso_selection')
    loso.main(['--phases', 'phase2b_preprocess,phase3b_joint', '--out_dir', out])
    printed = capsys.readouterr().out

    # the recorded tables, WINNER.txt and summaries are untouched; nothing else was created outside _loso_ files
    after = _hashes()
    new = {p for p in after if p not in before and not p.startswith(out)}
    assert {p: after[p] for p in before} == before and not new

    win = pd.read_csv(os.path.join(out, 'loso_winners.csv'))
    assert len(win) == 9
    am = win[win['rule'] == 'amended']
    assert set(am['left_out']) == set(SITES)
    s3 = am[am['phase'] == 'phase2b_preprocess']
    assert (s3['winner_full'] == s3['winner_recorded']).all() and s3['same'].all()
    s5 = am[am['phase'] == 'phase3b_joint'].set_index('left_out')
    assert (s5['winner_full'] == 'p3b_joint').all() and (s5['winner_recorded'] == 'p3b_joint').all()
    assert s5.loc['messidor', 'winner_loso'] == 'p3b_joint_w25' and not s5.loc['messidor', 'same']
    assert s5.drop('messidor')['same'].all()
    for c in ('p3b_joint_d_dev_mean_qwk', 'p3b_joint_ci_lo', 'p3b_joint_ci_hi', 'p3b_joint_decision'):
        assert c in win.columns
    r = s5.loc['ddr']
    assert r['p3b_joint_ci_lo'] < r['p3b_joint_d_dev_mean_qwk'] < r['p3b_joint_ci_hi']
    assert r['runner_up_loso'] == 'p3b_joint_w25' and r['margin_loso'] > 0
    # margin vs the best other arm (any decision) with a paired interval on the same DEV sets
    assert r['runner_up_any'] == 'p3b_joint_w25'
    assert abs(r['margin_any'] - r['margin_loso']) <= 1e-3
    assert r['margin_any_ci_lo'] < r['margin_any'] < r['margin_any_ci_hi']
    assert s5.loc['messidor', 'runner_up_any'] == 'p3b_joint' and s5.loc['messidor', 'margin_any'] > 0

    # lineage: WINNER.txt (stage 3: p2b_none, chosen earlier; stage 5: p3b_joint)
    assert (s3['winner_txt'] == 'p2b_none').all() and not s3['same_as_lineage'].astype(bool).any()
    assert (s5['winner_txt'] == 'p3b_joint').all()
    assert not s5.loc['messidor', 'same_as_lineage'] and s5.drop('messidor')['same_as_lineage'].astype(bool).all()
    assert 'RESULT: the winner differs from WINNER.txt' in printed
    assert 'main model unchanged' not in printed

    orig = win[win['rule'] == 'original_stage3'].iloc[0]
    assert orig['left_out'] == 'messidor' and orig['dev_sets'] == 'ddr,deepdrid,idrid'
    assert orig['winner_full'] == 'p2b_none' and orig['winner_loso'] == 'p2b_scaled' and not orig['same']
    assert orig['crosscheck'] == 'ok'
    assert orig['winner_txt'] == 'p2b_none' and orig['winner_recorded'] == s3['winner_recorded'].iloc[0]
    assert not orig['same_as_lineage']

    # the left-out site never enters the selection
    for phase in ('phase2b_preprocess', 'phase3b_joint'):
        for s in SITES:
            t = pd.read_csv(os.path.join('results', phase, f'phase_table_amended_loso_{s}.csv'))
            used = t['dev_sets_used'].fillna('').astype(str)
            assert all(s not in u.split(',') for u in used)
            assert all(set(u.split(',')) == set(SITES) - {s} for u in used if u)
            assert os.path.isfile(os.path.join(out, 'phase_tables', f'{phase}_phase_table_amended_loso_{s}.csv'))
    arms = pd.read_csv(os.path.join(out, 'loso_arms.csv'))
    for _, a in arms[arms['left_out'] != 'none'].iterrows():
        assert a['left_out'] not in str(a['dev_sets_used']).split(',')

    # dev_p_holm in loso_arms is unrounded and agrees with the 2-decimal table value
    a5 = arms[(arms['phase'] == 'phase3b_joint') & (arms['left_out'] == 'ddr')].set_index('experiment')
    t5 = pd.read_csv(os.path.join('results', 'phase3b_joint', 'phase_table_amended_loso_ddr.csv')).set_index('experiment')
    for arm in ('p3b_joint', 'p3b_joint_w25'):
        assert abs(a5.loc[arm, 'dev_p_holm'] - t5.loc[arm, 'dev_p_holm']) <= 0.0051

    # unrounded per-arm deltas agree with the (2-decimal) phase_select tables
    t = pd.read_csv(os.path.join('results', 'phase3b_joint', 'phase_table_amended_loso_ddr.csv')).set_index('experiment')
    for arm in ('p3b_joint', 'p3b_joint_w25'):
        assert abs(t.loc[arm, 'd_dev_mean_qwk'] - s5.loc['ddr', f'{arm}_d_dev_mean_qwk']) <= 0.0051

    # deterministic: a second run (stage 5 only, to stay fast) gives the same rows
    loso.run(['phase3b_joint'], SITES, out + '_again')
    again = pd.read_csv(os.path.join(out + '_again', 'loso_winners.csv'))
    first = win[win['phase'] == 'phase3b_joint'].dropna(axis=1, how='all').reset_index(drop=True)
    pd.testing.assert_frame_equal(first, again[first.columns])


def test_original_rule_reimplementation_matches_phase_select(fast):
    _build()
    phase = 'phase2b_preprocess'
    w = phase_select(phase, 'p2a_reg', cfg={'select_endpoint': 'original', 'select_report_only': True,
                                            'select_out_suffix': '_loso_chk'})
    t = pd.read_csv(os.path.join('results', phase, 'phase_table_original_loso_chk.csv')).set_index('experiment')
    arms, w_mine = loso.original_stage3(phase, 'p2a_reg', ['messidor'])
    assert w_mine == w
    for a in arms:
        assert t.loc[a['experiment'], 'decision_original'] == a['decision']
        assert abs(t.loc[a['experiment'], 'd_extdev_qwk'] - a['d_dev_mean_qwk']) <= 0.0051


def test_check_untouched_detects_change(fast):
    _build()
    _recorded_selection()
    before = loso.snapshot('phase3b_joint', 'p2b_none')
    assert os.path.join('results', 'phase3b_joint', 'WINNER.txt') in before
    with open(os.path.join('results', 'phase3b_joint', 'WINNER.txt'), 'a') as fh:
        fh.write('x\n')
    with pytest.raises(RuntimeError, match='untouched'):
        loso.check_untouched(before, loso.snapshot('phase3b_joint', 'p2b_none'))


def test_missing_dev_predictions_fail_loudly(fast):
    _build()
    os.remove(os.path.join('results', 'phase3b_joint', 'p3b_joint_w25', 'predictions_ddr_dev.npz'))
    with pytest.raises(FileNotFoundError, match='DEV predictions missing'):
        loso.run(['phase3b_joint'], SITES, os.path.join('results', 'master', 'loso_selection'))


def test_help_and_unknown_reference():
    with pytest.raises(SystemExit) as e:
        loso.main(['--help'])
    assert e.value.code == 0
    os.makedirs(os.path.join('results', 'phase_x'), exist_ok=True)
    with pytest.raises(ValueError, match='no reference known'):
        loso.run(['phase_x'], SITES, 'out')


def test_summary_unchanged_message(capsys):
    win = pd.DataFrame([{'stage': '5', 'phase': 'phase3b_joint', 'rule': 'amended', 'left_out': s,
                         'winner_full': 'p3b_joint', 'winner_loso': 'p3b_joint', 'same': True,
                         'winner_txt': 'p3b_joint', 'same_as_lineage': True, 'runner_up_any': 'p3b_joint_w25',
                         'margin_any': 0.01, 'margin_any_ci_lo': 0.0, 'margin_any_ci_hi': 0.02} for s in SITES])
    loso.print_summary(win)
    assert 'RESULT: main model unchanged for every left-out site.' in capsys.readouterr().out
    # re-run winner equal but WINNER.txt different -> not "unchanged"
    win['same_as_lineage'] = [True, False, True, True]
    loso.print_summary(win)
    out = capsys.readouterr().out
    assert 'main model unchanged' not in out and 'differs from WINNER.txt' in out
