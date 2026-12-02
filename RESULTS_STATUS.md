S7 test run on server: after fixing read-only file modes (WinSCP had made configs/config.yaml etc. 444), full suite = __3 failed, 229 passed__ (was 3 failed, 199 passed, 31 errors). The only failures are `tests/test_external_sustech.py::test_loader_excludes_grade5_and_resolves_images[jpg/stem/int]` — DEV stratified counts come out `[1,2,3,4]` instead of `[2,2,2,2,2]`. Server env: Python 3.9.16, scikit-learn 1.6.1, numpy 2.0.2, pandas 2.3.3. Plus paste this block:

        assert list(fr['id_code']) == sorted(fr['id_code'])
        assert 'sustech_0006' not in set(fr['id_code']), 'image 6 has ICDR grade 5 (laser spots / scars)'
        dev, test = raw_frame(cfg, 'sustech', 'dev'), raw_frame(cfg, 'sustech', 'test')
        assert set(dev['id_code']).isdisjoint(test['id_code']) and len(dev) + len(test) == 50
        assert len(dev) == 10, 'DEV = one fold of 5 = 20 %'
>       assert sorted(dev['diagnosis'].value_counts().tolist()) == [2, 2, 2, 2, 2], 'stratified by grade'
E       AssertionError: stratified by grade
E       assert [1, 2, 3, 4] == [2, 2, 2, 2, 2]
E         
E         At index 0 diff: 1 != 2
E         Right contains one more item: 2
E         Use -v to get more diff

/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR/tests/test_external_sustech.py:102: AssertionError
_________ test_loader_excludes_grade5_and_resolves_images[False-stem] __________

tmp_path = PosixPath('/tmp/pytest-of-imam.bokhary/pytest-1/test_loader_excludes_grade5_an1')
header = False, names = 'stem'
capsys = <_pytest.capture.CaptureFixture object at 0x152e6088d250>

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

__________ test_loader_excludes_grade5_and_resolves_images[True-int] ___________

tmp_path = PosixPath('/tmp/pytest-of-imam.bokhary/pytest-1/test_loader_excludes_grade5_an2')
header = True, names = 'int'
capsys = <_pytest.capture.CaptureFixture object at 0x152e5c3766d0>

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
>       assert sorted(dev['diagnosis'].value_counts().tolist()) == [2, 2, 2, 2, 2], 'stratified by grade'
E       AssertionError: stratified by grade
E       assert [1, 2, 3, 4] == [2, 2, 2, 2, 2]
E         
E         At index 0 diff: 1 != 2
E         Right contains one more item: 2
E         Use -v to get more diff

/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR/tests/test_external_sustech.py:102: AssertionError
=========================== short test summary info ============================
FAILED tests/test_external_sustech.py::test_loader_excludes_grade5_and_resolves_images[True-jpg]
FAILED tests/test_external_sustech.py::test_loader_excludes_grade5_and_resolves_images[False-stem]
FAILED tests/test_external_sustech.py::test_loader_excludes_grade5_and_resolves_images[True-int]
3 failed, 230 passed in 742.77s (0:12:22)
