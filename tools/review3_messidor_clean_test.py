"""Messidor-2 TEST images whose fellow eye is not in DEV (Review 3, item 2.1). CPU, seconds, reads no prediction.

Why
  The Messidor-2 DEV/TEST split was made by image. With the official examination pairing (Review 2,
  tools/review2_messidor_exams.py) many examinations have one eye in DEV and the other in TEST, so DEV-fitted
  rules were fitted partly on the fellow eyes of TEST images. This tool lists the TEST images of examinations
  that have NO image in DEV ("clean" TEST). tools/recalibration_suite.py --test_subset messidor=<file> then
  scores Messidor-2 on these images only (a sensitivity analysis); DEV and every fit stay unchanged.

Input
  --groups   messidor_exam_groups.csv of tools/review2_messidor_exams.py (columns id_code, split, group, source)
             default results/master/review2/messidor_exams/messidor_exam_groups.csv
  --min_exam_file_share  minimum share of images grouped from the official examination file (source ==
             'exam_file'); default 0.99. Below it the grouping is heuristic and the tool stops.

Outputs (--out_dir, default results/master/review3/messidor_clean)
  messidor_test_clean.csv     id_code, group  (TEST images of examinations without a DEV image)
  messidor_clean_report.json  counts: images and examinations per split, examinations with images in both
                              splits, DEV images whose fellow eye is in TEST, clean TEST images / examinations

Usage (server, repo root)
  env/bin/python tools/review3_messidor_clean_test.py
"""

import argparse
import json
import os

import pandas as pd


def clean_test(groups):
    """(clean TEST frame [id_code, group], report dict) from a frame with columns id_code, split, group."""
    g = groups.copy()
    g['split'] = g['split'].astype(str).str.lower()
    bad = sorted(set(g['split']) - {'dev', 'test'})
    if bad:
        raise ValueError(f'unexpected split values {bad} (expected dev / test)')
    if g['id_code'].duplicated().any():
        raise ValueError('duplicate id_code in the group file')
    splits = g.groupby('group')['split'].agg(lambda s: frozenset(s))
    both = {k for k, v in splits.items() if v == frozenset({'dev', 'test'})}
    dev_groups = {k for k, v in splits.items() if 'dev' in v}
    test = g[g['split'] == 'test']
    dev = g[g['split'] == 'dev']
    clean = test[~test['group'].isin(dev_groups)][['id_code', 'group']].sort_values('id_code').reset_index(drop=True)
    sizes = g.groupby('group').size()
    rep = {
        'n_images': int(len(g)), 'n_dev': int(len(dev)), 'n_test': int(len(test)),
        'n_exams': int(g['group'].nunique()), 'n_exams_dev': int(dev['group'].nunique()),
        'n_exams_test': int(test['group'].nunique()),
        'exam_sizes': {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        'n_exams_both_splits': int(len(both)),
        'n_dev_images_fellow_in_test': int(dev['group'].isin(both).sum()),
        'n_test_images_fellow_in_dev': int(test['group'].isin(both).sum()),
        'n_exams_one_test_image': int((test.groupby('group').size() == 1).sum()),
        'n_test_clean_images': int(len(clean)), 'n_test_clean_exams': int(clean['group'].nunique()),
    }
    return clean, rep


def run(groups_path, out_dir, min_exam_file_share=0.99):
    if not os.path.isfile(groups_path):
        raise FileNotFoundError(f'{groups_path} not found (run tools/review2_messidor_exams.py first)')
    g = pd.read_csv(groups_path, dtype={'id_code': str, 'group': str, 'split': str}, keep_default_na=False)
    for c in ('id_code', 'split', 'group'):
        if c not in g.columns:
            raise ValueError(f'{groups_path} needs column {c}')
    share = float((g['source'] == 'exam_file').mean()) if 'source' in g.columns else float('nan')
    if not share >= min_exam_file_share:
        raise ValueError(f'only {share:.3f} of the images are grouped from the official examination file '
                         f'(source == exam_file); need >= {min_exam_file_share}')
    clean, rep = clean_test(g)
    rep.update({'groups_file': groups_path, 'exam_file_share': share})
    os.makedirs(out_dir, exist_ok=True)
    clean.to_csv(os.path.join(out_dir, 'messidor_test_clean.csv'), index=False)
    with open(os.path.join(out_dir, 'messidor_clean_report.json'), 'w') as f:
        json.dump(rep, f, indent=2)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--groups', default=os.path.join('results', 'master', 'review2', 'messidor_exams',
                                                     'messidor_exam_groups.csv'))
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'review3', 'messidor_clean'))
    ap.add_argument('--min_exam_file_share', type=float, default=0.99)
    a = ap.parse_args(argv)
    r = run(a.groups, a.out_dir, a.min_exam_file_share)
    print(f"images {r['n_images']} (DEV {r['n_dev']}, TEST {r['n_test']}); examinations {r['n_exams']} "
          f"(sizes {r['exam_sizes']}); grouped from the exam file: {r['exam_file_share']:.3f}")
    print(f"examinations with images in DEV and TEST: {r['n_exams_both_splits']}; DEV images whose fellow eye is in "
          f"TEST: {r['n_dev_images_fellow_in_test']} of {r['n_dev']}")
    print(f"clean TEST (no image of the examination in DEV): {r['n_test_clean_images']} images, "
          f"{r['n_test_clean_exams']} examinations")
    print(f'written: {a.out_dir}/messidor_test_clean.csv, messidor_clean_report.json')


if __name__ == '__main__':
    main()
