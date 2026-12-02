"""SUSTech-SYSU as an unseen site (review 1, C1c): loader, grade-5 exclusion, split determinism, additive
dedup / split freezing, and evaluate / target_adapt / extract_features with --set only_sets=[sustech] that
ADD files only (every pre-existing file of splits/, results/ and checkpoints/ stays byte-identical)."""

import argparse
import hashlib
import json
import os
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tests import synth

PHASE = 'phase3b_joint'
TAG = 'p_fab'
HEADER = ['Fundus_images', 'left_eye_0_right_eye_1', 'International_DR_classes', 'AAO_DR_grades',
          'Scottish_DR_grades']
NPZ_KEYS = {'ids', 'y_true', 'y_pred', 'y_prob', 'y_prob_raw', 'y_prob_folds', 'y', 'P', 'P_per_model'}


def _cfg(mode, tag=None, sets=()):
    from src.utils.config import build_cfg
    return build_cfg(argparse.Namespace(mode=mode, tag=tag, phase=None, inherit=None, base=None, members=None,
                                        kind=None, method=None, set=list(sets)))


def _noise_fundus(path, grade, seed, size=64):
    """Distinct synthetic fundus (random texture inside a disc) so pHashes do not collide by accident."""
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 255, (8, 9, 3)).astype(np.uint8)
    im = cv2.resize(low, (size + 8, size), interpolation=cv2.INTER_CUBIC)
    mask = np.zeros((size, size + 8), np.uint8)
    cv2.circle(mask, (size // 2 + 4, size // 2), size // 2 - 3, 255, -1)
    im[mask == 0] = 0
    for _ in range(grade * 2):
        x, y = rng.integers(16, size - 16, 2)
        cv2.circle(im, (int(x) + 4, int(y)), 2, (20, 20, 220), -1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, im)


def build_sustech(root, n=60, header=True, names='jpg', copy_from=None):
    """Fake SUSTech_SYSU/originalImages: n images 0001.jpg.., grades cycle 0..5 (grade 5 = laser/scar).
    copy_from: {image index (1-based): source image path} files copied byte-for-byte (planted duplicates)."""
    S = os.path.join(root, 'datasets', 'SUSTech_SYSU', 'originalImages')
    rows = []
    for i in range(1, n + 1):
        g = (i - 1) % 6
        p = os.path.join(S, f'{i:04d}.jpg')
        if copy_from and i in copy_from:
            os.makedirs(S, exist_ok=True)
            shutil.copyfile(copy_from[i], p)
        else:
            _noise_fundus(p, min(g, 4), 7000 + i)
        fname = {'jpg': f'{i:04d}.jpg', 'stem': f'{i:04d}', 'int': str(i)}[names]
        rows.append([fname, i % 2, g, min(g, 4), min(g, 3)])
    lab = os.path.join(S, 'drLabels.csv')
    pd.DataFrame(rows, columns=HEADER).to_csv(lab, index=False, header=header)
    return {'root': os.path.join(root, 'datasets', 'SUSTech_SYSU'), 'images': S, 'labels_csv': lab,
            'grade_column': 2, 'exclude_grades': [5]}


def _hashes(roots):
    out = {}
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                p = os.path.join(dp, fn)
                out[p] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    return out


# ---------------------------------------------------------------------------
# Loader, exclusion of grade 5, split rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('header,names', [(True, 'jpg'), (False, 'stem'), (True, 'int')])
def test_loader_excludes_grade5_and_resolves_images(tmp_path, header, names, capsys):
    from src.data.external import raw_frame, sustech_all, read_sustech_labels
    import src.data.external as E
    cfg = yaml.safe_load(open('configs/config.yaml'))
    cfg['paths']['sustech'] = build_sustech(str(tmp_path), header=header, names=names)
    lab = read_sustech_labels(cfg)
    out = capsys.readouterr().out
    assert ('header found' in out) == header and 'using column 2' in out
    assert len(lab) == 60 and lab['grade'].max() == 5
    fr, info = sustech_all(cfg)
    assert len(fr) == 50 and fr['diagnosis'].between(0, 4).all() and info['n_excluded_by_grade'] == 10
    assert fr['id_code'].str.match(r'^sustech_\d{4}$').all() and fr['path'].map(os.path.isfile).all()
    assert (fr['group'] == fr['id_code']).all(), 'no patient ids: one group per image'
    assert list(fr['id_code']) == sorted(fr['id_code'])
    assert 'sustech_0006' not in set(fr['id_code']), 'image 6 has ICDR grade 5 (laser spots / scars)'
    dev, test = raw_frame(cfg, 'sustech', 'dev'), raw_frame(cfg, 'sustech', 'test')
    assert set(dev['id_code']).isdisjoint(test['id_code']) and len(dev) + len(test) == 50
    assert len(dev) == 10, 'DEV = one fold of 5 = 20 %'
    assert sorted(dev['diagnosis'].value_counts().tolist()) == [2, 2, 2, 2, 2], 'stratified by grade'
    # deterministic: same inputs -> same split, also the fixed Messidor-2 rule (seed 42, 5 folds)
    assert raw_frame(cfg, 'sustech', 'dev').equals(dev)
    assert (E.UNSEEN_SPLIT_FOLDS, E.UNSEEN_SPLIT_SEED) == (5, 42)
    with pytest.raises(ValueError):
        raw_frame(cfg, 'sustech', 'train')


def test_split_independent_of_label_file_row_order(tmp_path):
    from src.data.external import raw_frame
    cfg = yaml.safe_load(open('configs/config.yaml'))
    cfg['paths']['sustech'] = build_sustech(str(tmp_path))
    dev = raw_frame(cfg, 'sustech', 'dev')
    lab = cfg['paths']['sustech']['labels_csv']
    d = pd.read_csv(lab)
    d.iloc[::-1].to_csv(lab, index=False)
    assert raw_frame(cfg, 'sustech', 'dev').equals(dev)


def test_bad_label_file_fails_loudly(tmp_path):
    from src.data.external import read_sustech_labels
    cfg = yaml.safe_load(open('configs/config.yaml'))
    cfg['paths']['sustech'] = {'root': str(tmp_path / 'empty'), 'images': str(tmp_path),
                               'labels_csv': str(tmp_path / 'none.csv')}
    with pytest.raises(ValueError, match='labels_csv'):
        read_sustech_labels(cfg)
    p = tmp_path / 'bad.csv'
    p.write_text('a,b,c,d,e\n0001.jpg,0,x,0,0\n')
    cfg['paths']['sustech'] = {'images': str(tmp_path), 'labels_csv': str(p), 'grade_column': 2}
    with pytest.raises(ValueError, match='non-integer'):
        read_sustech_labels(cfg)


def _labels(tmp_path, rows, name='drLabels.csv', **kw):
    p = tmp_path / name
    pd.DataFrame(rows, columns=HEADER).to_csv(p, index=False, **kw)
    return {'images': str(tmp_path), 'labels_csv': str(p), 'grade_column': 2, 'exclude_grades': [5]}


def test_label_file_found_recursively_under_extra_zip_folder(tmp_path, capsys):
    """(1) zip unpacked with an extra top-level folder: the only drLabels.csv under root is used."""
    from src.data.external import sustech_all, sustech_paths
    cfg = yaml.safe_load(open('configs/config.yaml'))
    real = build_sustech(str(tmp_path / 'x'))
    root = tmp_path / 'datasets' / 'SUSTech_SYSU'
    shutil.copytree(real['images'], root / 'The-SUSTech-SYSU-dataset' / 'originalImages')
    cfg['paths']['sustech'] = {**real, 'root': str(root), 'images': str(root / 'originalImages'),
                               'labels_csv': str(root / 'originalImages' / 'drLabels.csv')}
    csv, img = sustech_paths(cfg)
    assert csv == str(root / 'The-SUSTech-SYSU-dataset' / 'originalImages' / 'drLabels.csv')
    assert img == os.path.dirname(csv) and 'NOTE' in capsys.readouterr().out
    fr, _ = sustech_all(cfg)
    assert len(fr) == 50 and fr['path'].map(os.path.isfile).all() and fr['path'].str.startswith(img).all()
    shutil.copytree(root / 'The-SUSTech-SYSU-dataset', root / 'copy2')
    with pytest.raises(ValueError, match='several') as e:
        sustech_paths(cfg)
    assert 'labels_csv:' in str(e.value) and 'copy2' in str(e.value)


@pytest.mark.parametrize('enc,sep', [('gbk', ';'), ('utf-8-sig', '\t'), ('latin-1', ',')])
def test_encodings_and_separators(tmp_path, enc, sep):
    """(2) utf-8-sig / gbk / latin-1 and , ; tab are recognised."""
    from src.data.external import read_sustech_labels
    rows = [[f'{i:04d}.jpg', i % 2, (i - 1) % 6, 0, 0] for i in range(1, 13)]
    hdr = list(HEADER)
    hdr[0] = '眼底图像' if enc == 'gbk' else ('Fundus_imagé' if enc == 'latin-1' else HEADER[0])
    p = tmp_path / 'drLabels.csv'
    pd.DataFrame(rows, columns=hdr).to_csv(p, index=False, sep=sep, encoding=enc)
    cfg = yaml.safe_load(open('configs/config.yaml'))
    cfg['paths']['sustech'] = {'images': str(tmp_path), 'labels_csv': str(p), 'grade_column': 2}
    d = read_sustech_labels(cfg)
    assert len(d) == 12 and d['grade'].tolist() == [(i - 1) % 6 for i in range(1, 13)]
    p.write_text('a|b|c|d|e\n1|0|2|0|0\n')
    with pytest.raises(ValueError, match='tried') as e:
        read_sustech_labels(cfg)
    assert all(f"{a}/{b!r}" in str(e.value) for a in ('utf-8-sig', 'gbk', 'latin-1') for b in (',', ';', '\t'))


def test_sanity_checks_on_eye_and_grade_columns(tmp_path, capsys):
    """(3) eye only 0/1, grade only 0-5 with >= 4 distinct values; WARNING when counts differ from published."""
    from src.data.external import read_sustech_labels
    cfg = yaml.safe_load(open('configs/config.yaml'))
    good = [[f'{i:04d}.jpg', i % 2, (i - 1) % 6, 0, 0] for i in range(1, 13)]
    cfg['paths']['sustech'] = _labels(tmp_path, good)
    read_sustech_labels(cfg)
    assert 'WARNING' in capsys.readouterr().out, '12 rows differ from the published 1,219'
    for bad, msg in (([[r[0], 2, *r[2:]] for r in good], 'eye column'),
                     ([[*r[:2], 7, *r[3:]] for r in good], 'only 0-5'),
                     ([[*r[:2], r[2] % 3, *r[3:]] for r in good], 'distinct')):
        cfg['paths']['sustech'] = _labels(tmp_path, bad)
        with pytest.raises(ValueError, match=msg) as e:
            read_sustech_labels(cfg)
        assert 'Header' in str(e.value) and 'first rows' in str(e.value)
    # the published layout gives no warning
    pub = {0: 631, 1: 24, 2: 365, 3: 73, 4: 58, 5: 68}
    rows, i = [], 0
    for g, n in pub.items():
        for _ in range(n):
            i += 1
            rows.append([f'{i:04d}.jpg', i % 2, g, 0, 0])
    cfg['paths']['sustech'] = _labels(tmp_path, rows)
    capsys.readouterr()
    read_sustech_labels(cfg)
    assert 'WARNING' not in capsys.readouterr().out


def test_duplicated_file_names_fail(tmp_path):
    """(4) the same image listed twice (or as '1' and '0001.jpg') stops the loader."""
    from src.data.external import sustech_all
    cfg = yaml.safe_load(open('configs/config.yaml'))
    base = build_sustech(str(tmp_path), n=12)
    d = pd.read_csv(base['labels_csv'])
    pd.concat([d, d.iloc[[2]]]).to_csv(base['labels_csv'], index=False)
    cfg['paths']['sustech'] = base
    with pytest.raises(ValueError, match='0003.jpg'):
        sustech_all(cfg)
    d.loc[len(d)] = ['5', 1, 4, 4, 3]
    d.to_csv(base['labels_csv'], index=False)
    with pytest.raises(ValueError, match='same image file'):
        sustech_all(cfg)


def test_missing_unseen_split_names_the_only_sets_steps():
    """(5)"""
    from src.data.external import external_frame
    cfg = yaml.safe_load(open('configs/config.yaml'))
    with pytest.raises(FileNotFoundError) as e:
        external_frame(cfg, 'sustech', 'test')
    m = str(e.value)
    assert "--mode dedup_external --set 'only_sets=[sustech]'" in m
    assert "--mode make_external_splits --set 'only_sets=[sustech]'" in m
    assert m.index('dedup_external') < m.index('make_external_splits')


def test_config_keeps_sustech_out_of_every_default_list():
    from src.utils.config import (EXTERNAL_DATASETS, UNSEEN_DATASETS, only_sets, parse_set, validate_cfg)
    from src.data.external import eval_set_names
    from src.evaluation.evaluate import heldout_datasets
    base = yaml.safe_load(open('configs/config.yaml'))
    assert 'sustech' in UNSEEN_DATASETS and 'sustech' not in EXTERNAL_DATASETS
    assert base['external_sets'] == ['messidor', 'ddr', 'deepdrid', 'idrid']
    assert base['select_dev_sets'] == ['messidor', 'ddr', 'deepdrid', 'idrid'] and base['only_sets'] == []
    assert not any('sustech' in n for n in eval_set_names(base)) and 'sustech' not in heldout_datasets(base)
    for bad in ({'external_sets': ['messidor', 'sustech']}, {'select_dev_sets': ['sustech']},
                {'only_sets': ['ddr']}, {'only_sets': ['sustech', 'sustech']}):
        with pytest.raises(AssertionError):
            validate_cfg({**base, **bad})
    validate_cfg({**base, 'only_sets': ['sustech']})
    assert only_sets(parse_set(['only_sets=sustech'])) == ['sustech']
    assert only_sets(parse_set(['only_sets=[sustech]'])) == ['sustech'] and only_sets(base) == []


def test_main_rejects_only_sets_with_other_modes(monkeypatch):
    import sys
    import main
    monkeypatch.setattr(sys, 'argv', ['main.py', '--mode', 'master_table', '--set', 'only_sets=[sustech]'])
    with pytest.raises(ValueError, match='only_sets'):
        main.main()
    from src.evaluation.evaluate import run_evaluate_all
    with pytest.raises(ValueError, match='only_sets'):
        run_evaluate_all({**yaml.safe_load(open('configs/config.yaml')), 'only_sets': ['sustech']})


def test_figures_ignore_unseen_prediction_files(tmp_path):
    from src.evaluation.figures import _test_sets
    for n in ('aptos_test', 'ddr_test', 'sustech_test', 'external_test'):
        np.savez(tmp_path / f'predictions_{n}.npz', a=1)
    assert _test_sets(str(tmp_path)) == ['aptos_test', 'ddr_test']


# ---------------------------------------------------------------------------
# End to end on a synthetic project: additive dedup, splits, evaluate, target_adapt, extract_features
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp('sustech_proj')
    cwd = os.getcwd()
    os.chdir(root)
    try:
        shutil.copytree(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs'),
                        'configs')
        for d in ('results', 'checkpoints', 'logs', 'splits'):
            os.makedirs(d, exist_ok=True)
        cfg = synth.build(str(root))
        eyepacs0 = os.path.join(cfg['paths']['eyepacs']['images'], '0_left.jpeg')     # training pool
        cfg['paths']['sustech'] = build_sustech(str(root), copy_from={3: eyepacs0})
        # within-site duplicate (0008 = copy of 0002): reported, not excluded (no training image involved)
        S = cfg['paths']['sustech']['images']
        shutil.copyfile(os.path.join(S, '0002.jpg'), os.path.join(S, '0008.jpg'))
        cfg['dedup_exclude_max'] = 2
        synth.install_config(cfg)
        from src.data.splits import make_splits
        from src.data.external import make_external_splits
        from tools.dedup_audit import run_dedup_audit, run_dedup_external
        make_splits(cfg)
        run_dedup_audit(cfg)
        run_dedup_external(_cfg('dedup_external'))
        make_external_splits(_cfg('make_external_splits'))

        # a finished CE run (random-init resnet18 fold models) with existing result files of every kind
        from src.models.gradenet import GradeNet
        snap = dict(_cfg('experiment', TAG))
        snap.update({'tag': TAG, 'phase': PHASE, 'tta': 'none'})
        os.makedirs(os.path.join('checkpoints', TAG))
        exp = os.path.join('results', PHASE, TAG)
        os.makedirs(os.path.join(exp, 'target_adapt', 'bn'))
        os.makedirs(os.path.join(exp, 'features'))
        yaml.safe_dump(snap, open(os.path.join('checkpoints', TAG, 'config_snapshot.yaml'), 'w'))
        json.dump({'temperature': 1.7, 'thr_spec90': 0.5, 'thr_spec95': 0.6},
                  open(os.path.join('checkpoints', TAG, 'thresholds.json'), 'w'))
        for k in range(2):
            torch.manual_seed(k)
            torch.save(GradeNet(dict(snap, pretrained=False)).state_dict(),
                       os.path.join('checkpoints', TAG, f'fold{k}.pth'))
        for f in ('summary.csv', 'metrics_long.csv', 'config.yaml', 'cutpoints.csv',
                  'target_adapt/bn/summary.csv', 'target_adapt/bn/adapt_log.csv', 'target_adapt/bn/config.yaml',
                  'target_adapt/bn/predictions_ddr_dev.npz', 'features/reproduction_check.csv',
                  'features/ddr_dev.npz'):
            open(os.path.join(exp, f), 'w').write(f'existing {f}\n')
        for n in ('aptos_test', 'messidor_dev', 'ddr_dev', 'ddr_test', 'idrid_test'):
            np.savez(os.path.join(exp, f'predictions_{n}.npz'), ids=np.array(['x']), y_true=np.array([0]))
        pd.DataFrame([{'experiment': TAG, 'heldout_sets': 'messidor,ddr,deepdrid,idrid'}]).to_csv(
            os.path.join(exp, 'summary.csv'), index=False)
        before = _hashes(['splits', 'results', 'checkpoints'])
        man_before = open(os.path.join('splits', 'external', 'manifest.json')).read()
        yield {'root': root, 'cfg': cfg, 'exp': exp, 'before': before, 'man_before': man_before}
    finally:
        os.chdir(cwd)


@pytest.fixture
def at_project(project, monkeypatch):
    monkeypatch.chdir(project['root'])
    return project


def _changed(before, after):
    return sorted(p for p in before if after.get(p) != before[p]), sorted(set(after) - set(before))


def test_unseen_splits_need_their_audit(at_project):
    from src.data.external import make_external_splits
    if os.path.isfile('results/phase0_protocol/audit/duplicates_external_sustech.csv'):
        pytest.skip('audit already written by the end-to-end test of this module')
    with pytest.raises(FileNotFoundError, match='only_sets'):
        make_external_splits(_cfg('make_external_splits', sets=['only_sets=[sustech]']))
    assert _changed(at_project['before'], _hashes(['splits', 'results', 'checkpoints']))[0] == []


def test_end_to_end_only_sets_adds_files_only(at_project):
    from src.data.external import make_external_splits, external_frame
    from src.evaluation.evaluate import run_evaluate
    from src.evaluation.target_adapt import run_extract_features, run_target_adapt
    from tools.dedup_audit import run_dedup_external
    before, exp = at_project['before'], at_project['exp']
    only = ['only_sets=[sustech]']

    # (1) duplicate audit of SUSTech: one new CSV (+ its hash cache); earlier audits untouched
    run_dedup_external(_cfg('dedup_external', sets=only))
    audit = 'results/phase0_protocol/audit'
    pairs = pd.read_csv(os.path.join(audit, 'duplicates_external_sustech.csv'), dtype=str)
    assert (pairs['dataset_a'] == 'SUSTech').all()
    hit = pairs[pd.to_numeric(pairs['hamming_distance']) == 0]
    assert {('sustech_0003', 'EyePACS', '0_left'), ('sustech_0002', 'SUSTech', 'sustech_0008')} <= \
        set(zip(hit['id_a'], hit['dataset_b'], hit['id_b']))

    # (2) frozen splits: planted EyePACS (training) duplicate removed, within-site duplicate kept
    res = make_external_splits(_cfg('make_external_splits', sets=only))
    dev, test = external_frame(at_project['cfg'], 'sustech', 'dev'), external_frame(at_project['cfg'], 'sustech', 'test')
    ids = set(dev['id_code']) | set(test['id_code'])
    assert 'sustech_0003' not in ids and {'sustech_0002', 'sustech_0008'} <= ids and len(ids) == 49
    assert not any(i.endswith(('0006', '0012', '0060')) for i in ids), 'grade-5 images are excluded'
    ex = pd.read_csv('splits/external/exclusions_sustech.csv', dtype=str)
    assert set(ex['id_code']) == {'sustech_0003'} and 'EyePACS' in set(ex['matched_dataset'])
    man = json.load(open('splits/external/manifest.json'))
    old = json.loads(at_project['man_before'])
    assert {k: v for k, v in man['splits'].items() if k in old['splits']} == old['splits']
    assert {k: v for k, v in man.items() if k not in ('splits', 'added_sets')} == \
        {k: v for k, v in old.items() if k != 'splits'}
    stripped = dict(man)
    stripped.pop('added_sets')
    stripped['splits'] = {k: v for k, v in man['splits'].items() if not k.startswith('sustech_')}
    assert json.dumps(stripped, indent=2) == at_project['man_before'], 'existing manifest text byte-identical'
    assert man['splits']['sustech_dev']['n'] + man['splits']['sustech_test']['n'] == 49
    assert man['added_sets']['sustech']['n_excluded_by_grade'] == 10
    assert man['added_sets']['sustech']['within_site_pairs_le_max'] >= 1
    cross = int(('sustech_0002' in set(dev['id_code'])) != ('sustech_0008' in set(dev['id_code'])))
    assert man['added_sets']['sustech']['within_site_pairs_le_max_crossing_dev_test'] == cross
    summ = pd.read_csv('splits/external/summary_sustech.csv')
    assert set(summ['split']) == {'sustech_dev', 'sustech_test'} and summ['count'].sum() == 49
    # idempotent; a changed frozen file stops without writing anything
    assert make_external_splits(_cfg('make_external_splits', sets=only))['written'] == []
    snap = _hashes(['splits'])
    lab = at_project['cfg']['paths']['sustech']['labels_csv']
    lab_text = open(lab).read()
    d = pd.read_csv(lab)
    d.loc[0, HEADER[2]] = 4
    d.to_csv(lab, index=False)
    try:
        with pytest.raises(RuntimeError, match='frozen'):
            make_external_splits(_cfg('make_external_splits', sets=only))
    finally:
        open(lab, 'w').write(lab_text)
    assert _hashes(['splits']) == snap

    # (3) evaluate: only predictions_sustech_{dev,test}.npz are written
    out = run_evaluate(_cfg('evaluate', TAG, sets=only))
    assert sorted(os.path.basename(p) for p in out['written']) == ['predictions_sustech_dev.npz',
                                                                   'predictions_sustech_test.npz']
    with np.load(os.path.join(exp, 'predictions_sustech_test.npz'), allow_pickle=True) as f:
        assert NPZ_KEYS <= set(f.files)
        assert [str(i) for i in f['ids']] == list(test['id_code'])
        assert np.array_equal(f['y_true'], test['diagnosis'].to_numpy())
        from src.evaluation.metrics import apply_temperature
        assert np.allclose(f['y_prob'], apply_temperature(f['y_prob_raw'], 1.7))
        assert np.allclose(f['y_prob_raw'], f['y_prob_folds'].mean(0)) and f['y_prob_folds'].shape[0] == 2
    h1 = _hashes([exp])
    assert run_evaluate(_cfg('evaluate', TAG, sets=only))['written'] == [], 'covering files are reused'
    assert _hashes([exp]) == h1

    # (4) BN adaptation and (5) features on SUSTech only
    run_target_adapt(_cfg('target_adapt', TAG, sets=only + ['target_adapt_method=bn']))
    fdir = run_extract_features(_cfg('extract_features', TAG, sets=only))
    chk = pd.read_csv(os.path.join(fdir, 'reproduction_check_sustech.csv'))
    assert chk['checked_vs_saved'].all() and (chk['max_abs_diff_saved_y_prob'] < 1e-3).all(), \
        'features reproduce the only_sets predictions: identical pipeline'
    sa = pd.read_csv(os.path.join(exp, 'target_adapt', 'bn', 'summary_sustech.csv'))
    assert set(sa['set']) == {'sustech_dev', 'sustech_test'} and 'orig_qwk' in sa.columns

    # nothing that existed before changed; exactly the expected new files appeared
    changed, new = _changed(before, _hashes(['splits', 'results', 'checkpoints']))
    assert changed == [os.path.join('splits', 'external', 'manifest.json')]
    rel = sorted(os.path.relpath(p) for p in new)
    expected = sorted([
        'results/phase0_protocol/audit/duplicates_external_sustech.csv',
        'results/phase0_protocol/audit/phash_SUSTech.npz',
        'splits/external/sustech_dev.csv', 'splits/external/sustech_test.csv',
        'splits/external/exclusions_sustech.csv', 'splits/external/summary_sustech.csv',
        f'{exp}/predictions_sustech_dev.npz', f'{exp}/predictions_sustech_test.npz',
        f'{exp}/target_adapt/bn/predictions_sustech_dev.npz', f'{exp}/target_adapt/bn/predictions_sustech_test.npz',
        f'{exp}/target_adapt/bn/summary_sustech.csv', f'{exp}/target_adapt/bn/adapt_log_sustech.csv',
        f'{exp}/target_adapt/bn/config_sustech.yaml',
        f'{exp}/features/sustech_dev.npz', f'{exp}/features/sustech_test.npz',
        f'{exp}/features/reproduction_check_sustech.csv', f'{exp}/features/head.npz',
    ])
    assert rel == expected
    with np.load(os.path.join(exp, 'features', 'head.npz')) as f:
        assert [str(x) for x in f['heldout']] == ['messidor', 'ddr', 'deepdrid', 'idrid'], \
            'head.npz has the content of the default mode (sustech is not added to the held-out list)'
    # a second extract_features call keeps the existing head.npz untouched
    h = _hashes([os.path.join(exp, 'features')])
    run_extract_features(_cfg('extract_features', TAG, sets=only))
    assert _hashes([os.path.join(exp, 'features')])[os.path.join(exp, 'features', 'head.npz')] == \
        h[os.path.join(exp, 'features', 'head.npz')]


def test_default_refreeze_keeps_unseen_manifest_entries(at_project):
    """(6) a later default make_external_splits keeps added_sets and the sustech_* entries of manifest.json
    (and, with unchanged inputs, rewrites the four sites' files with identical content)."""
    from src.data.external import make_external_splits
    man_path = os.path.join('splits', 'external', 'manifest.json')
    if 'added_sets' not in json.load(open(man_path)):
        pytest.skip('needs the end-to-end test of this module')
    before_man = json.load(open(man_path))
    h = _hashes(['splits'])
    make_external_splits(_cfg('make_external_splits'))
    after = json.load(open(man_path))
    assert after == before_man, 'unseen entries carried forward, the four sites unchanged'
    assert list(after['splits'])[-2:] == ['sustech_dev', 'sustech_test']
    assert _hashes(['splits']) == h
    summ = pd.read_csv(os.path.join('results', 'phase0_protocol', 'splits_summary.csv'))
    assert not summ['split'].str.startswith('sustech').any()
