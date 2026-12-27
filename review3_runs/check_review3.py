"""Review 3: quick checks after R3-1 ... R3-3 (run from the repo root; reads CSV/JSON only, writes nothing).

1. The clean-TEST list has the expected counts (from the Review-2 examination file on GitHub).
2. The two sensitivity runs reproduce every per-site number of the Review-2 runs EXACTLY for DDR, DeepDRiD,
   IDRiD and SUSTech-SYSU (point estimates and intervals; only Messidor-2 and the means may change).
3. Messidor-2 is scored on the 1,058 clean TEST images, and its head fine-tuning rows were recomputed (not NaN).
4. Prints Messidor-2 before -> after for a few key rules (information only).
"""
import json
import os

import numpy as np
import pandas as pd

R = 'results/master'
EXP = {'n_test': 1395, 'n_dev': 349, 'n_exams_both_splits': 337, 'n_dev_images_fellow_in_test': 337,
       'n_test_clean_images': 1058, 'n_test_clean_exams': 531}
K = ['tag', 'dataset', 'method', 'info', 'n']
CK = ['reference', 'tag', 'dataset', 'method', 'info', 'n', 'metric']
ok_all = True


def flag(ok):
    global ok_all
    ok_all &= bool(ok)
    return 'OK' if ok else 'CHECK (tell Claude)'


p = f'{R}/review3/messidor_clean/messidor_clean_report.json'
if os.path.isfile(p):
    r = json.load(open(p))
    bad = {k: (r.get(k), v) for k, v in EXP.items() if r.get(k) != v}
    print(f"clean TEST list: {r['n_test_clean_images']} images, {r['n_test_clean_exams']} examinations; "
          f"DEV images with fellow eye in TEST {r['n_dev_images_fellow_in_test']} of {r['n_dev']} -> "
          f"{flag(not bad)}{'' if not bad else ' ' + str(bad)}")
else:
    print(f'{p}: MISSING -> {flag(False)}')


def per_site(df):
    return df[~df['dataset'].isin(['messidor']) & ~df['dataset'].astype(str).str.startswith('MEAN')]


def max_diff(a, b, keys):
    m = a.merge(b, on=keys, suffixes=('_old', '_new'))
    cols = [c[:-4] for c in m.columns if c.endswith('_old') and c[:-4] + '_new' in m.columns
            and pd.api.types.is_numeric_dtype(m[c]) and pd.api.types.is_numeric_dtype(m[c[:-4] + '_new'])]
    d = 0.0
    for c in cols:
        x, y = m[c + '_old'].to_numpy(float), m[c + '_new'].to_numpy(float)
        both_nan = np.isnan(x) & np.isnan(y)
        diff = np.abs(x - y)
        diff[both_nan] = 0.0
        diff[np.isnan(diff)] = np.inf
        d = max(d, float(diff.max()) if len(diff) else 0.0)
    return len(m), d


for old, new in (('review2/recal_r1_exam', 'review3/recal_r1_exam_clean'),
                 ('review2/recal_unseen_exam', 'review3/recal_unseen_exam_clean')):
    try:
        a, b = pd.read_csv(f'{R}/{old}/recal_summary.csv'), pd.read_csv(f'{R}/{new}/recal_summary.csv')
        o, c = pd.read_csv(f'{R}/{old}/recal_compare.csv'), pd.read_csv(f'{R}/{new}/recal_compare.csv')
    except FileNotFoundError as e:
        print(f'{new}: NOT FOUND ({e.filename}) -> {flag(False)}')
        continue
    n1, d1 = max_diff(per_site(a), per_site(b), K)
    n2, d2 = max_diff(per_site(o), per_site(c), CK)
    print(f'{new}: other sites, summary rows {n1} (of {len(per_site(a))}) max |change| {d1:.1e}; compare rows {n2} '
          f'(of {len(per_site(o))}) max |change| {d2:.1e} -> '
          f'{flag(d1 < 1e-6 and d2 < 1e-6 and n1 == len(per_site(a)) and n2 == len(per_site(o)))}')
    ms = b[b['dataset'] == 'messidor']
    nt = sorted(ms['n_test'].dropna().astype(int).unique().tolist())
    print(f'  Messidor-2 n_test {nt} -> {flag(nt == [EXP["n_test_clean_images"]])}')
    h = ms[ms['method'].isin(['fewshot_head_ft', 'all_dev_head_ft'])]
    print(f'  Messidor-2 head fine-tuning rows {len(h)}, with a QWK {int(h["qwk_mean"].notna().sum())} -> '
          f'{flag(len(h) > 0 and h["qwk_mean"].notna().all())}')
    for t in sorted(b['tag'].unique()):
        rows = []
        for meth, n in (('argmax', 0), ('all_dev_cuts', -1), ('all_dev_cuts_g14', -1), ('fewshot_head_ft', 100),
                        ('mlls_bcts_quantile', 0)):
            def q(df):
                s = df[(df['tag'] == t) & (df['dataset'] == 'messidor') & (df['method'] == meth) & (df['n'] == n)]
                return float(s['qwk_mean'].iloc[0]) if len(s) else float('nan')
            rows.append(f'{meth}{"" if n in (0, -1) else " n=" + str(n)} {q(a):.3f}->{q(b):.3f}')
        print(f'  {t} Messidor-2 QWK all TEST -> clean TEST: ' + '; '.join(rows))
    notes = pd.read_csv(f'{R}/{new}/recal_notes.csv').astype(str)
    hit = notes.apply(lambda r: r.str.contains('TEST restricted to 1058 of 1395').any(), axis=1).any()
    print(f'  note "TEST restricted to 1058 of 1395" present -> {flag(hit)}')

print('ALL CHECKS OK' if ok_all else 'SOME CHECKS FAILED: upload anyway and tell Claude the CHECK lines')
