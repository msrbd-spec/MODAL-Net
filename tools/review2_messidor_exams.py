"""Messidor-2 examination groups for the bootstrap (Review 2, item 6b). CPU, seconds, reads no prediction.

Why
  The Messidor-2 DEV/TEST split (src.data.splits.make_messidor_split) and the bootstrap groups of
  splits/external/messidor_{dev,test}.csv use an exam id parsed from the file name (first two '_' tokens,
  marked "ASSUMPTION ... verify" in the code). The recalibration bootstrap reported 'image' as the Messidor-2
  unit, i.e. that parsing gave one group per image. Messidor-2 has two images (one per eye) per examination.
  This tool finds out what the files really allow and writes a group file for
  tools/recalibration_suite.py --group_override messidor=<file>.

What it does
  1. Reads splits/external/messidor_dev.csv and messidor_test.csv (id_code, group). Reports images, distinct
     groups and the id formats (Messidor-Original 'YYYYMMDD_NNNNN_..._PP', Messidor-Extension 'IMnnnnnn').
  2. Looks for an examination list next to the label file (folder of paths.messidor.csv in the config, e.g.
     the ADCIS 'messidor-2.csv' with one examination per row and its two image names). Every CSV / XLS(X) / TXT
     file there (except the label file) is listed with its first line in messidor_files_found.csv. --exam_file
     PATH uses that file directly.
  3. Mode 'exam_file': a file was found in which >= 90 % of the split images appear in rows holding two image
     names. Each such row is one examination; group = 'exam_<row>'.
     Mode 'heuristic' (no usable exam file): images are paired by name, as an approximation only:
       Messidor-Original ids: within the same date token, sorted by the numeric second token, paired
       consecutively (1st+2nd, 3rd+4th, ...); Messidor-Extension ids: IMk paired with IMk+1 when both exist
       (greedy from the smallest number); everything else stays a singleton.
     The report says which mode was used. The paper must call a heuristic grouping approximate.
  4. Counts examinations whose images fall in both DEV and TEST (split leakage of partner eyes).

Outputs (--out_dir, default results/master/review2/messidor_exams)
  messidor_exam_groups.csv    id_code, split, group, source (exam_file / heuristic / singleton)
  messidor_exam_report.json   mode, file used, counts (images, groups, group sizes, exams split across
                              DEV/TEST, id formats), current split-file groups (distinct per split)
  messidor_files_found.csv    candidate files next to the label file with their first line

Usage (server, repo root)
  env/bin/python tools/review2_messidor_exams.py [--exam_file datasets/Messidor_2/messidor-2.csv]
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ORIG = re.compile(r'^(\d{8})_(\d+)_')
EXT = re.compile(r'^IM(\d+)$', re.IGNORECASE)


def stem(x):
    return os.path.splitext(os.path.basename(str(x).strip()))[0]


def id_format(i):
    s = stem(i)
    if ORIG.match(s):
        return 'messidor_original'
    if EXT.match(s):
        return 'messidor_extension'
    return 'other'


def load_split_ids(split_dir='splits/external'):
    out = []
    for split in ('dev', 'test'):
        p = os.path.join(split_dir, f'messidor_{split}.csv')
        if not os.path.isfile(p):
            raise FileNotFoundError(f'{p} not found (run from the repo root; the frozen split files are needed)')
        d = pd.read_csv(p, dtype={'id_code': str, 'group': str}, keep_default_na=False)
        d['split'] = split
        out.append(d[['id_code', 'split'] + (['group'] if 'group' in d.columns else [])])
    return pd.concat(out, ignore_index=True)


def _read_any(path):
    """DataFrame of a csv / txt (separator sniffed) or xls / xlsx file, all cells as strings, no header."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xls', '.xlsx'):
        return pd.read_excel(path, header=None, dtype=str)
    return pd.read_csv(path, header=None, dtype=str, sep=None, engine='python', keep_default_na=False)


def exams_from_file(path, ids):
    """{image stem: exam id} from rows that hold >= 2 known image names; ({}, info) when unusable."""
    known = {stem(i).lower(): stem(i) for i in ids}
    try:
        t = _read_any(path)
    except Exception as e:                                     # unreadable file -> not usable
        return {}, f'unreadable: {e}'
    m = {}
    for r, row in enumerate(t.itertuples(index=False)):
        hits = []
        for cell in row:
            if cell is None or (isinstance(cell, float)):
                continue
            for tok in re.split(r'[;,\s]+', str(cell)):
                k = stem(tok).lower()
                if k in known:
                    hits.append(known[k])
        hits = list(dict.fromkeys(hits))
        if len(hits) >= 2:
            for h in hits:
                m.setdefault(h, f'exam_{r:04d}')
    return m, f'{len(m)} of {len(known)} split images found in rows with >= 2 image names'


def heuristic_groups(ids):
    """{image stem: group} by name pairing (approximation, see module doc)."""
    stems = [stem(i) for i in ids]
    g = {}
    by_date = {}
    ext = {}
    for s in stems:
        mo, me = ORIG.match(s), EXT.match(s)
        if mo:
            by_date.setdefault(mo.group(1), []).append((int(mo.group(2)), s))
        elif me:
            ext[int(me.group(1))] = s
    for date, items in by_date.items():
        items.sort()
        for k in range(0, len(items), 2):
            pair = items[k:k + 2]
            gid = f'h_{date}_{pair[0][0]}'
            for _, s in pair:
                g[s] = gid
    used = set()
    for num in sorted(ext):
        if num in used:
            continue
        if num + 1 in ext and num + 1 not in used:
            g[ext[num]] = g[ext[num + 1]] = f'h_IM{num}'
            used |= {num, num + 1}
        else:
            g[ext[num]] = f'h_IM{num}'
            used.add(num)
    return g


def candidate_files(cfg_path):
    folder = '.'
    if os.path.isfile(cfg_path):
        c = yaml.safe_load(open(cfg_path)) or {}
        lab = ((c.get('paths') or {}).get('messidor') or {}).get('csv')
        if lab:
            folder = os.path.dirname(lab) or '.'
            label_file = os.path.abspath(lab)
        else:
            label_file = ''
    else:
        label_file = ''
    files = []
    for ext in ('csv', 'CSV', 'txt', 'TXT', 'xls', 'XLS', 'xlsx', 'XLSX'):
        files += glob.glob(os.path.join(folder, f'*.{ext}')) + glob.glob(os.path.join(folder, '*', f'*.{ext}'))
    files = sorted({f for f in files if os.path.abspath(f) != label_file})
    return folder, files


def first_line(path):
    try:
        if path.lower().endswith(('.xls', '.xlsx')):
            return ' | '.join(map(str, _read_any(path).iloc[0].tolist()))[:300]
        with open(path, errors='replace') as fh:
            return fh.readline().strip()[:300]
    except Exception as e:
        return f'unreadable: {e}'


def run(out_dir, exam_file='', cfg_path='configs/config.yaml', split_dir='splits/external', min_cover=0.9):
    d = load_split_ids(split_dir)
    ids = d['id_code'].astype(str).tolist()
    report = {'n_images': len(d), 'n_dev': int((d['split'] == 'dev').sum()), 'n_test': int((d['split'] == 'test').sum()),
              'id_formats': dict(Counter(id_format(i) for i in ids))}
    if 'group' in d.columns:
        report['split_file_groups'] = {s: int(d.loc[d['split'] == s, 'group'].nunique()) for s in ('dev', 'test')}
        report['split_file_groups_all_singletons'] = bool(d['group'].nunique() == len(d))
    folder, files = candidate_files(cfg_path)
    report['searched_folder'] = folder
    found = [{'file': f, 'first_line': first_line(f)} for f in files]
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(found, columns=['file', 'first_line']).to_csv(os.path.join(out_dir, 'messidor_files_found.csv'),
                                                               index=False)
    tried = ([exam_file] if exam_file else []) + [f for f in files if f != exam_file]
    mapping, mode, used, tried_info = {}, 'heuristic', '', []
    for f in tried:
        if not os.path.isfile(f):
            tried_info.append({'file': f, 'info': 'not found'})
            continue
        m, info = exams_from_file(f, ids)
        tried_info.append({'file': f, 'info': info})
        if len(m) >= min_cover * len(ids):
            mapping, mode, used = m, 'exam_file', f
            break
    report['exam_files_tried'] = tried_info
    if mode == 'heuristic':
        mapping = heuristic_groups(ids)
    rows = []
    for i, split in zip(ids, d['split']):
        s = stem(i)
        if s in mapping:
            rows.append({'id_code': i, 'split': split, 'group': mapping[s], 'source': mode})
        else:
            rows.append({'id_code': i, 'split': split, 'group': f'single_{s}', 'source': 'singleton'})
    g = pd.DataFrame(rows)
    sizes = g.groupby('group').size()
    cross = g.groupby('group')['split'].nunique()
    report.update({'mode': mode, 'exam_file_used': used, 'n_groups': int(len(sizes)),
                   'group_sizes': {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
                   'n_groups_dev': int(g.loc[g['split'] == 'dev', 'group'].nunique()),
                   'n_groups_test': int(g.loc[g['split'] == 'test', 'group'].nunique()),
                   'n_exams_split_across_dev_test': int((cross > 1).sum()),
                   'n_images_in_split_exams': int(g['group'].isin(cross[cross > 1].index).sum()),
                   'images_by_source': dict(Counter(g['source']))})
    g.to_csv(os.path.join(out_dir, 'messidor_exam_groups.csv'), index=False)
    with open(os.path.join(out_dir, 'messidor_exam_report.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exam_file', default='', help='examination list (two image names per row); optional')
    ap.add_argument('--config', default=os.path.join('configs', 'config.yaml'))
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'review2', 'messidor_exams'))
    a = ap.parse_args(argv)
    r = run(a.out_dir, a.exam_file, a.config)
    print(f"images {r['n_images']} (DEV {r['n_dev']}, TEST {r['n_test']}); id formats {r['id_formats']}")
    if 'split_file_groups' in r:
        print(f"split-file groups: {r['split_file_groups']} (all singletons: {r['split_file_groups_all_singletons']})")
    print(f"MODE {r['mode']}{' (' + r['exam_file_used'] + ')' if r['exam_file_used'] else ''}: "
          f"{r['n_groups']} groups, sizes {r['group_sizes']}, "
          f"exams split across DEV/TEST {r['n_exams_split_across_dev_test']}")
    print(f'written: {a.out_dir}/messidor_exam_groups.csv, messidor_exam_report.json, messidor_files_found.csv')


if __name__ == '__main__':
    main()
