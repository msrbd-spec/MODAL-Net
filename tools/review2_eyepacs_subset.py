"""The EyePACS training subset of a joint-training run, rebuilt exactly (Review 2, item 9). CPU, seconds.

src/training/trainer.py (joint_eyepacs path) builds the EyePACS part of every fold as
    eye_df = eyepacs_frame(cfg)                                   # trainLabels.csv, image -> id_code
    eye_df = eye_df.sample(n=eyepacs_max, random_state=seed)      # only when len(eye_df) > eyepacs_max
with cfg = configs/config.yaml merged with the run's results/<phase>/<tag>/config.yaml. The subset is the same
for all folds of a run. This tool repeats these two lines with the run's own config and writes the list.

Outputs (--out_dir, default results/master/review2/eyepacs_subset)
  eyepacs_subset_<tag>.csv          id_code, diagnosis (the sampled rows, in sampling order)
  eyepacs_subset_counts_<tag>.csv   grade, n_subset, share_subset, n_label_file, share_label_file
  eyepacs_subset_<tag>.json         tag, run config used, seed, eyepacs_max, label file and its md5, rows in the
                                    label file, md5 of the sorted id list, images found on disk (with
                                    --check_images)

Usage
  env/bin/python tools/review2_eyepacs_subset.py --tags p3b_joint --check_images
"""

import argparse
import copy
import hashlib
import json
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.splits import eyepacs_frame  # noqa: E402
from src.utils.config import find_exp, merge_cfg  # noqa: E402

K = 5


def run_cfg(tag, base='configs/config.yaml'):
    cfg = yaml.safe_load(open(base)) if os.path.isfile(base) else {}
    exp_dir = find_exp(tag)
    p = os.path.join(exp_dir, 'config.yaml')
    used = base
    if os.path.isfile(p):
        cfg = merge_cfg(copy.deepcopy(cfg), yaml.safe_load(open(p)) or {})
        used = f'{base} + {p}'
    return cfg, used


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def subset(cfg):
    """Exactly the trainer lines (joint_eyepacs path)."""
    eye_df = eyepacs_frame(cfg)
    max_eye = int(cfg.get('eyepacs_max', 20000))
    full = eye_df
    if len(eye_df) > max_eye:
        eye_df = eye_df.sample(n=max_eye, random_state=int(cfg.get('seed', 0))).reset_index(drop=True)
    return full, eye_df


def analyse(tag, out_dir, check_images=False):
    cfg, used = run_cfg(tag)
    if not cfg.get('joint_eyepacs'):
        print(f'review2_eyepacs_subset: {tag}: joint_eyepacs is off in its config -> the run used no EyePACS images')
    full, sub = subset(cfg)
    os.makedirs(out_dir, exist_ok=True)
    sub[['id_code', 'diagnosis']].to_csv(os.path.join(out_dir, f'eyepacs_subset_{tag}.csv'), index=False)
    cs = sub['diagnosis'].value_counts().reindex(range(K), fill_value=0)
    cf = full['diagnosis'].value_counts().reindex(range(K), fill_value=0)
    pd.DataFrame({'grade': range(K), 'n_subset': cs.values, 'share_subset': (cs / cs.sum()).round(6).values,
                  'n_label_file': cf.values, 'share_label_file': (cf / cf.sum()).round(6).values}).to_csv(
        os.path.join(out_dir, f'eyepacs_subset_counts_{tag}.csv'), index=False)
    lab = cfg['paths']['eyepacs']['labels_csv']
    info = {'tag': tag, 'config_used': used, 'joint_eyepacs': bool(cfg.get('joint_eyepacs')),
            'seed': int(cfg.get('seed', 0)), 'eyepacs_max': int(cfg.get('eyepacs_max', 20000)),
            'label_file': lab, 'label_file_md5': md5(lab), 'rows_label_file': int(len(full)),
            'rows_subset': int(len(sub)),
            'subset_ids_md5': hashlib.md5('\n'.join(sorted(sub['id_code'].astype(str))).encode()).hexdigest(),
            'grade_counts_subset': {int(k): int(v) for k, v in cs.items()}}
    if check_images:
        d = cfg['paths']['eyepacs']['images']
        found = sum(any(os.path.isfile(os.path.join(d, str(i) + e)) for e in ('.jpeg', '.jpg', '.png', ''))
                    for i in sub['id_code'])
        info['images_found_on_disk'] = int(found)
    with open(os.path.join(out_dir, f'eyepacs_subset_{tag}.json'), 'w') as fh:
        json.dump(info, fh, indent=2)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', default='p3b_joint')
    ap.add_argument('--check_images', action='store_true', help='count sampled images present on disk')
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'review2', 'eyepacs_subset'))
    a = ap.parse_args(argv)
    for tag in [t.strip() for t in a.tags.split(',') if t.strip()]:
        info = analyse(tag, a.out_dir, a.check_images)
        print(json.dumps({k: v for k, v in info.items() if k != 'config_used'}))
    print(f'written to {a.out_dir}')


if __name__ == '__main__':
    main()
