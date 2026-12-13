"""Grade-1 probability of no-DR images by prediction type (Review 2, item 5b). CPU, seconds.

The shift decomposition compares the source (APTOS OOF: one fold model per image) with site images (five-model
ensemble). This tool reports, for the images with true grade 0, the mean probability of grade 1 for every set
and prediction type, so that the site values can be compared with the APTOS TEST ensemble (same prediction
type) and not only with the OOF value.

Rows (one per tag, set, pred_type, scale)
  set        aptos_oof, aptos_test, <site>_dev, <site>_test (held-out sites of the run)
  pred_type  ensemble     mean over the fold models (the y_prob / y_prob_raw of the prediction files)
             single_fold  every image scored by one fold model: for OOF its own fold model; for the other
                          sets the mean over the fold models of the per-model value (y_prob_folds)
  scale      raw (no temperature) or scaled (the run's temperature T, recovered from the (raw, scaled) pairs
             of the prediction files exactly as recalibration_suite.load_source does)
  columns    n_nodr, mean_p1_nodr, median_p1_nodr, mean_p0_nodr, share_argmax1_nodr (share of grade-0 images
             whose argmax is grade 1), T

Output: --out (default results/master/review2/grade1_nodr/grade1_nodr.csv)

Usage
  env/bin/python tools/review2_grade1_nodr.py --tags p3b_joint,p10d_ce,p10q_ce
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import apply_temperature  # noqa: E402
from src.utils.config import find_exp  # noqa: E402
from tools.adaptation_curve import _heldout  # noqa: E402
from tools.recalibration_suite import _temperature_from_pair  # noqa: E402

DATASETS = ('messidor', 'ddr', 'deepdrid', 'idrid', 'sustech')
LEGACY = {'aptos_test': 'predictions_test.npz', 'messidor_dev': 'predictions_external_dev.npz',
          'messidor_test': 'predictions_external_test.npz'}


def _file(exp_dir, name):
    for f in (f'predictions_{name}.npz', LEGACY.get(name)):
        if f and os.path.isfile(os.path.join(exp_dir, f)):
            return os.path.join(exp_dir, f)
    return None


def _read(path):
    with np.load(path, allow_pickle=True) as f:
        keys = set(f.files)
        y = np.asarray(f['y_true'] if 'y_true' in keys else f['y'], dtype=int)
        P = np.asarray(f['y_prob'] if 'y_prob' in keys else f['P'], dtype=float)
        raw = np.asarray(f['y_prob_raw'], dtype=float) if 'y_prob_raw' in keys else None
        folds = np.asarray(f['y_prob_folds'], dtype=float) if 'y_prob_folds' in keys else None
    if folds is not None and (folds.ndim != 3 or folds.shape[1] != len(y)):
        folds = None
    if raw is None and folds is not None:
        raw = folds.mean(0)
    return y, P, raw, folds


def _row(tag, name, pred_type, scale, y, P, T):
    m = y == 0
    p1 = P[m, 1]
    return {'tag': tag, 'set': name, 'pred_type': pred_type, 'scale': scale, 'n_nodr': int(m.sum()),
            'mean_p1_nodr': float(p1.mean()) if m.any() else np.nan,
            'median_p1_nodr': float(np.median(p1)) if m.any() else np.nan,
            'mean_p0_nodr': float(P[m, 0].mean()) if m.any() else np.nan,
            'share_argmax1_nodr': float((P[m].argmax(1) == 1).mean()) if m.any() else np.nan, 'T': T}


def analyse(tag):
    exp_dir = find_exp(tag)
    sets = ['aptos_test'] + [f'{d}_{s}' for d in _heldout(exp_dir, list(DATASETS)) for s in ('dev', 'test')]
    data = {}
    for name in sets:
        p = _file(exp_dir, name)
        if p:
            data[name] = _read(p)
    est = [t for t in (_temperature_from_pair(raw, P) for (_, P, raw, _) in data.values() if raw is not None)
           if t is not None]
    T = float(np.median(est)) if est else np.nan
    rows = []
    with np.load(os.path.join(exp_dir, 'oof.npz'), allow_pickle=True) as f:
        y_o = np.asarray(f['y_true'] if 'y_true' in f.files else f['y'], dtype=int)
        P_o = np.asarray(f['y_prob'] if 'y_prob' in f.files else f['P'], dtype=float)
    rows.append(_row(tag, 'aptos_oof', 'single_fold', 'raw', y_o, P_o, T))
    if np.isfinite(T):
        rows.append(_row(tag, 'aptos_oof', 'single_fold', 'scaled', y_o, apply_temperature(P_o, T), T))
    for name, (y, P, raw, folds) in data.items():
        if raw is not None:
            rows.append(_row(tag, name, 'ensemble', 'raw', y, raw, T))
        rows.append(_row(tag, name, 'ensemble', 'scaled', y, P, T))
        if folds is not None:
            per = [_row(tag, name, 'single_fold', 'raw', y, folds[k], T) for k in range(len(folds))]
            rows.append({**per[0], **{c: float(np.mean([r[c] for r in per])) for c in
                                      ('mean_p1_nodr', 'median_p1_nodr', 'mean_p0_nodr', 'share_argmax1_nodr')}})
            if np.isfinite(T):
                per = [_row(tag, name, 'single_fold', 'scaled', y, apply_temperature(folds[k], T), T)
                       for k in range(len(folds))]
                rows.append({**per[0], **{c: float(np.mean([r[c] for r in per])) for c in
                                          ('mean_p1_nodr', 'median_p1_nodr', 'mean_p0_nodr', 'share_argmax1_nodr')}})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', default='p3b_joint')
    ap.add_argument('--out', default=os.path.join('results', 'master', 'review2', 'grade1_nodr', 'grade1_nodr.csv'))
    a = ap.parse_args(argv)
    rows = []
    for tag in [t.strip() for t in a.tags.split(',') if t.strip()]:
        try:
            rows += analyse(tag)
        except FileNotFoundError as e:
            print(f'review2_grade1_nodr: {tag}: {e} -> skipped')
    if not rows:
        sys.exit('review2_grade1_nodr: nothing analysed')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    d = pd.DataFrame(rows)
    d.round(6).to_csv(a.out, index=False)
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(d[d['scale'] == 'scaled'][['tag', 'set', 'pred_type', 'n_nodr', 'mean_p1_nodr',
                                         'share_argmax1_nodr']].round(4).to_string(index=False))
    print(f'written: {a.out} ({len(d)} rows)')


if __name__ == '__main__':
    main()
