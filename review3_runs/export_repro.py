"""Review 3: reproducibility files for the public repository (run on the SERVER from the repo root; seconds).

    env/bin/python review3_runs/export_repro.py

Reads the real split files that exist only on the server and writes the files the public repository still
lacks into ONE folder, so they can be copied by hand:

    results/master/review3/reproducibility/
        splits/aptos_folds.json          real APTOS cross-validation folds (ids only)
        splits/messidor_dev_ids.json     real Messidor-2 DEV ids
        splits/messidor_test_ids.json    real Messidor-2 TEST ids
        splits/aptos_test_ids.csv        ids of the APTOS test set (id column of datasets/APTOS_19/test.csv)
        splits_external/<ds>_<split>.csv frozen external split lists, columns id_code and group ONLY
                                         (the server files also hold image paths and grades; never published)
        splits_external/exclusions*.csv, manifest*.json   only if they differ from the copies already on GitHub
        configs/p3b_joint_on_<arm>.yaml  configs of the leave-one-site-out models (Review 1)

Nothing else is changed. Every file is checked for server paths ('/home/'); a file that has one is NOT written
and a WARNING is printed.
"""
import glob
import hashlib
import json
import os
import shutil

import pandas as pd

OUT = os.path.join('results', 'master', 'review3', 'reproducibility')
# md5 of the files already in git (commit c5025a4); identical server files are not exported again
IN_GIT = {'exclusions.csv': '5bc5a80f5f40036e101bda1217f1e2cb', 'manifest.json': '5d56431959342f99352128d2582949d9'}
DATASETS = ('messidor', 'ddr', 'deepdrid', 'idrid', 'sustech')
SPLITS = ('train', 'dev', 'test')
written, warnings, skipped = [], [], []


def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def has_server_path(path):
    with open(path, 'r', errors='ignore') as f:
        return '/home/' in f.read()


def keep(dst, note):
    if has_server_path(dst):
        os.remove(dst)
        warnings.append(f'{dst}: contains a server path (/home/...): NOT written ({note})')
    else:
        written.append(f'{dst}  ({note})')


def main():
    if not os.path.isfile('main.py') or not os.path.isdir('splits'):
        raise SystemExit('run this from the repo root: cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR')
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    sp, ex, cf = (os.path.join(OUT, d) for d in ('splits', 'splits_external', 'configs'))
    for d in (sp, ex, cf):
        os.makedirs(d)

    for name in ('aptos_folds.json', 'messidor_dev_ids.json', 'messidor_test_ids.json'):
        src = os.path.join('splits', name)
        if not os.path.isfile(src):
            warnings.append(f'{src}: MISSING')
            continue
        d = json.load(open(src))
        n = {k: len(v) for k, v in d.items()} if isinstance(d, dict) else len(d)
        dst = os.path.join(sp, name)
        shutil.copy2(src, dst)
        keep(dst, f'ids: {n}')

    t = os.path.join('datasets', 'APTOS_19', 'test.csv')
    if os.path.isfile(t):
        d = pd.read_csv(t, dtype=str, keep_default_na=False)
        col = 'id_code' if 'id_code' in d.columns else d.columns[0]
        dst = os.path.join(sp, 'aptos_test_ids.csv')
        d[[col]].rename(columns={col: 'id_code'}).to_csv(dst, index=False)
        keep(dst, f'{len(d)} ids from {t}')
    else:
        warnings.append(f'{t}: MISSING')

    for ds in DATASETS:
        for s in SPLITS:
            src = os.path.join('splits', 'external', f'{ds}_{s}.csv')
            if not os.path.isfile(src):
                continue
            d = pd.read_csv(src, dtype=str, keep_default_na=False)
            cols = [c for c in ('id_code', 'group') if c in d.columns]
            dst = os.path.join(ex, f'{ds}_{s}.csv')
            d[cols].to_csv(dst, index=False)
            keep(dst, f'{len(d)} rows, columns {cols}')
    for src in sorted(glob.glob(os.path.join('splits', 'external', 'exclusions*.csv')) +
                      glob.glob(os.path.join('splits', 'external', 'manifest*.json'))):
        b = os.path.basename(src)
        if IN_GIT.get(b) == md5(src):
            skipped.append(f'{src}: identical to the copy already on GitHub, not exported')
            continue
        dst = os.path.join(ex, b)
        shutil.copy2(src, dst)
        keep(dst, 'differs from GitHub or not on GitHub')

    cfgs = sorted(glob.glob(os.path.join('checkpoints', 'p3b_joint_on_*', 'config_snapshot.yaml')))
    if not cfgs:
        warnings.append('checkpoints/p3b_joint_on_*/config_snapshot.yaml: MISSING')
    for src in cfgs:
        dst = os.path.join(cf, os.path.basename(os.path.dirname(src)) + '.yaml')
        shutil.copy2(src, dst)
        keep(dst, 'leave-one-site-out model config')

    for d in (sp, ex, cf):           # no empty folder to upload
        if not os.listdir(d):
            os.rmdir(d)
    print('written:')
    for w in written:
        print('  ' + w)
    for s in skipped:
        print('skipped: ' + s)
    for w in warnings:
        print('WARNING: ' + w)
    n = sum(len(f) for _, _, f in os.walk(OUT))
    print(f'{n} files in {OUT}/  ->  ' + ('OK' if not warnings else 'SOME WARNINGS (tell Claude)'))


if __name__ == '__main__':
    main()
