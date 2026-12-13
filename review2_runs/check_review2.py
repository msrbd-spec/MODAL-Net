"""Review 2: quick checks after R2-7 / R2-8 (run from the repo root; reads CSVs only, writes nothing).

1. The exam-clustered recalibration runs must reproduce every point estimate of Review 1 exactly
   (only the Messidor-2 intervals may change).
2. Prints the Messidor-2 bootstrap unit and the median width of its QWK intervals before -> after.
3. Prints the key lines of the other Review-2 outputs, so the log shows at a glance that they exist.
"""
import json
import os

import pandas as pd

R = 'results/master'
K = ['tag', 'dataset', 'method', 'info', 'n']
CK = ['reference', 'tag', 'dataset', 'method', 'info', 'n', 'metric']
for old, new in (('recal_r1', 'review2/recal_r1_exam'), ('recal_unseen', 'review2/recal_unseen_exam')):
    try:
        a = pd.read_csv(f'{R}/{old}/recal_summary.csv')
        b = pd.read_csv(f'{R}/{new}/recal_summary.csv')
    except FileNotFoundError as e:
        print(f'{new}: NOT FOUND ({e.filename})')
        continue
    m = a.merge(b, on=K, suffixes=('_old', '_new'))
    d = float((m.qwk_mean_old - m.qwk_mean_new).abs().max())
    print(f'{new}: rows {len(b)} (Review 1: {len(a)}), compared {len(m)}, max |QWK point change| {d:.2e} '
          f'-> {"OK" if d < 1e-6 and len(m) == len(a) else "CHECK (tell Claude)"}')
    o = pd.read_csv(f'{R}/{old}/recal_compare.csv')
    c = pd.read_csv(f'{R}/{new}/recal_compare.csv')
    print('  Messidor-2 bootstrap unit:', sorted(c.loc[c.dataset == 'messidor', 'bootstrap_unit'].dropna().unique())[:1])
    j = o.merge(c, on=CK, suffixes=('_old', '_new'))
    j = j[(j.metric == 'qwk') & (j.dataset == 'messidor')]
    print('  Messidor-2 QWK interval width, median over comparisons: Review 1 %.4f -> exam-clustered %.4f'
          % ((j.diff_hi_old - j.diff_lo_old).median(), (j.diff_hi_new - j.diff_lo_new).median()))
p = f'{R}/review2/messidor_exams/messidor_exam_report.json'
if os.path.isfile(p):
    r = json.load(open(p))
    print(f"messidor exams: mode {r['mode']}, groups {r['n_groups']}, sizes {r['group_sizes']}, "
          f"exams split across DEV/TEST {r['n_exams_split_across_dev_test']}")
for f in ('head_ranking/head_ranking_summary.csv', 'loso_s6_s10/loso_winners.csv',
          'shift_single_fold/shift_decomposition_contrasts.csv', 'audit_counts/audit_count_summary.csv',
          'grade1_nodr/grade1_nodr.csv', 'eyepacs_subset/eyepacs_subset_p3b_joint.json'):
    q = f'{R}/review2/{f}'
    print(f'{f}: {"present" if os.path.isfile(q) else "MISSING"}')
q = f'{R}/review2/head_ranking/head_ranking_summary.csv'
if os.path.isfile(q):
    h = pd.read_csv(q)
    print('head ranking: max grade mismatch vs Review-1 head_preds =', h['max_preds_mismatch'].max(), '(expected 0)')
