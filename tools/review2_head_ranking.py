"""Ranking after few-label last-layer fine-tuning (Review 2, item 4a). CPU, on saved features; no GPU.

Question
  Refitting the last linear layer with n labelled DEV images (tools/fewshot_head.py) changes the severity
  score E(x) = sum_k k P_k(x), so it can change the ranking of eyes as well as the grade boundaries. Cut-point
  rules never change E. This tool measures, on every site's TEST split, whether the refitted heads rank eyes
  better than the original head, and how much of their QWK gain a pure boundary change of the ORIGINAL score
  would already give.

How (identical fits to tools/fewshot_head.py)
  For every tag, held-out dataset, n and draw it calls fewshot_head.analyse_tag(..., keep_fits=True) with the
  same arguments as fewshot_head.main (same draws, same lambda selection, same L-BFGS fits; deterministic).
  TEST probabilities P = temperature-scaled mean over folds of softmax(f W_k^T + b_k), exactly as
  fewshot_head.predict before its argmax. Per draw:
    qwk                     QWK of argmax P (equals the qwk of fewshot_head_draws.csv for the same draw)
    c_index                 ordinal concordance of E with the TEST grades (src.evaluation.clinical)
    auroc_referable         AUROC of P(grade >= 2) for referable DR
    qwk_matched_original    QWK of the ORIGINAL head's E cut so that it gives exactly the same number of TEST
                            images per grade as the refitted head (images sorted by original E, grades assigned
                            in that order; label-free). This is a boundary-only version of the refitted head.
    qwk_ranking_part        qwk - qwk_matched_original: the part of the refitted head's QWK that a boundary
                            change of the original score cannot give (the ranking part)
  The original head (n = 0, method original_head) is scored the same way; its c_index / auroc_referable are
  those of argmax and of every cut-point rule (cut-points do not change E).

Intervals
  Joint draws x TEST resamples, as recalibration_suite --joint_summary: resample b uses draw (b mod D) and
  TEST resample b (B = --B, default 1000; clusters from splits/external/<ds>_test.csv or --group_override, the
  units of recalibration_suite). For every (tag, dataset, n): mean and 95 % percentile interval of
  d_c_index = c_index(head) - c_index(original), d_auroc_referable, d_qwk (head - original argmax) and
  qwk_ranking_part. MEAN rows: the mean over the four original sites per resample b (written when all four
  are analysed for the tag). The all-DEV head fit (n = -1, --all_dev) is one draw.

Checks
  orig_vs_predfile_maxabs: max |P_original - y_prob of predictions_<ds>_test.npz| (features reproduce the
  normal predictions). --check_preds DIR: grades of every draw compared with the Review-1 files
  DIR/head_preds_<tag>_<ds>_n<n>.npz (column preds_mismatch = number of differing grades, expected 0).

Outputs (--out_dir, default results/master/review2/head_ranking)
  head_ranking_draws.csv    one row per (tag, dataset, method, n, draw)
  head_ranking_summary.csv  one row per (tag, dataset, n) incl. MEAN, with the intervals above
  head_ranking_notes.csv

Usage (server, repo root)
  env/bin/python tools/review2_head_ranking.py --tags p3b_joint --ns 10,25,50,100 --all_dev \\
      --datasets messidor,ddr,deepdrid,idrid,sustech --check_preds results/master/recal_unseen/head_preds
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import clinical as cl  # noqa: E402
from src.evaluation.cutpoints import expected_grade, qwk_from_pred  # noqa: E402
from src.evaluation.metrics import apply_temperature  # noqa: E402
from tools import fewshot_head as fh  # noqa: E402
from tools.adaptation_curve import _load  # noqa: E402
from tools.recalibration_suite import Notes, _split_groups, set_group_override  # noqa: E402
from src.utils.config import find_exp  # noqa: E402

K = 5
ORIGINAL_SITES = ('messidor', 'ddr', 'deepdrid', 'idrid')


def probs(F_folds, heads, T, use_T):
    """Temperature-scaled ensemble probabilities (fewshot_head.predict before argmax)."""
    P = []
    for k, (W, b) in enumerate(heads):
        Z = np.asarray(F_folds[k], dtype=np.float64) @ W.T + b
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        P.append(E / E.sum(1, keepdims=True))
    P = np.mean(P, axis=0)
    return apply_temperature(P, T) if use_T else P


def matched_grades(E, pred, K=K):
    """Grades from score E with exactly the per-grade counts of `pred` (lowest E -> grade 0, stable ties)."""
    counts = np.bincount(np.asarray(pred, dtype=int), minlength=K)
    order = np.argsort(np.asarray(E, dtype=float), kind='stable')
    out = np.empty(len(E), dtype=int)
    out[order] = np.repeat(np.arange(K), counts)
    return out


def scores(y, P, pred=None):
    pred = P.argmax(1) if pred is None else pred
    E = expected_grade(P)
    return {'qwk': qwk_from_pred(y, pred), 'c_index': cl.ordinal_c_index(y, E, K),
            'auroc_referable': cl._auroc(np.asarray(y) >= 2, P[:, 2:].sum(1)),
            'mild_recall': float((pred[y == 1] == 1).mean()) if (y == 1).any() else np.nan}, E, pred


def _resampled(y, E0, P0ref, pred0, E, Pref, pred, matched, idx):
    yb = y[idx]
    return {'d_c_index': cl.ordinal_c_index(yb, E[idx], K) - cl.ordinal_c_index(yb, E0[idx], K),
            'd_auroc_referable': cl._auroc(yb >= 2, Pref[idx]) - cl._auroc(yb >= 2, P0ref[idx]),
            'd_qwk': qwk_from_pred(yb, pred[idx]) - qwk_from_pred(yb, pred0[idx]),
            'qwk_ranking_part': qwk_from_pred(yb, pred[idx]) - qwk_from_pred(yb, matched[idx])}


BOOT_KEYS = ('d_c_index', 'd_auroc_referable', 'd_qwk', 'qwk_ranking_part')


def analyse(tag, ns, draws, seed, B, all_dev, datasets, pool, check_dir, notes):
    loaded = fh.load_tag(tag, datasets)
    if not loaded or not loaded['data']:
        notes.add(tag, '-', '-', 'no features: skipped', echo=True)
        return [], {}
    exp_dir = find_exp(tag)
    rows_fh, lam_rows, fits = fh.analyse_tag(tag, ns, draws, seed, keep_fits=True, loaded=loaded, all_dev=all_dev,
                                             pool=pool, datasets=datasets)
    lam_of = {(r['dataset'], r['n']): r['lam'] for r in lam_rows}
    qwk_fh = {(r['dataset'], r['n'], r['draw']): r['qwk'] for r in rows_fh}
    head = loaded['head']
    rows, boots = [], {}
    for ds, d in loaded['data'].items():
        ids_test, y, F_test = d['test']
        heads0 = [(head['W'][k], head['b'][k]) for k in range(len(head['W']))]
        P0 = probs(F_test, heads0, head['T'], head['use_T'])
        s0, E0, pred0 = scores(y, P0)
        pf = _load(exp_dir, ds, 'test')
        maxabs = float(np.abs(pf[2] - P0).max()) if pf is not None and np.array_equal(pf[0], ids_test) else np.nan
        if not np.isfinite(maxabs) or maxabs > 1e-3:
            notes.add(tag, ds, 'original_head', f'features do not reproduce the prediction file (max abs {maxabs})',
                      echo=True)
        rows.append({'tag': tag, 'dataset': ds, 'method': 'original_head', 'n': 0, 'draw': 0, 'lam': np.nan,
                     'n_test': len(y), **s0, 'qwk_matched_original': s0['qwk'], 'qwk_ranking_part': 0.0,
                     'orig_vs_predfile_maxabs': maxabs, 'qwk_fewshot_head': np.nan, 'preds_mismatch': np.nan})
        groups, unit = _split_groups(ds, ids_test, 'test', tag, notes)
        rng = np.random.default_rng([seed, sum(map(ord, ds)), 303])
        idx_b = cl.cluster_bootstrap_indices(groups, B, rng)
        P0ref = P0[:, 2:].sum(1)
        for n in sorted({k[1] for k in fits if k[0] == ds}):
            js = sorted(j for (dd, nn, j) in fits if dd == ds and nn == n)
            ref = None
            if check_dir:
                p = os.path.join(check_dir, f'head_preds_{tag}_{ds}_n{int(n)}.npz')
                if os.path.isfile(p):
                    with np.load(p, allow_pickle=False) as f:
                        if np.array_equal(np.asarray(f['ids']).astype(str), ids_test):
                            ref = dict(zip(np.asarray(f['draw']).tolist(), np.asarray(f['pred'])))
                if ref is None:
                    notes.add(tag, ds, f'n={n}', f'no matching check file {p}', echo=True)
            per = []
            for j in js:
                P = probs(F_test, fits[(ds, n, j)], head['T'], head['use_T'])
                s, E, pred = scores(y, P)
                matched = matched_grades(E0, pred)
                qm = qwk_from_pred(y, matched)
                mism = int((ref[j] != pred).sum()) if ref is not None and j in ref else np.nan
                rows.append({'tag': tag, 'dataset': ds, 'method': fh.ALL_DEV_METHOD if n == -1 else fh.METHOD,
                             'n': int(n), 'draw': int(j), 'lam': lam_of.get((ds, n), np.nan), 'n_test': len(y),
                             **s, 'qwk_matched_original': qm, 'qwk_ranking_part': s['qwk'] - qm,
                             'orig_vs_predfile_maxabs': np.nan, 'qwk_fewshot_head': qwk_fh.get((ds, n, j), np.nan),
                             'preds_mismatch': mism})
                per.append((E, P[:, 2:].sum(1), pred, matched))
            D = len(per)
            bt = {k: np.empty(B) for k in BOOT_KEYS}
            for b, idx in enumerate(idx_b):
                r = _resampled(y, E0, P0ref, pred0, *per[b % D], idx)
                for k in BOOT_KEYS:
                    bt[k][b] = r[k]
            boots[(ds, int(n))] = {'bt': bt, 'unit': unit, 'D': D}
    return rows, boots


def summarise(tag, draws, boots):
    d = draws[(draws['tag'] == tag)]
    out = []
    orig = d[d['method'] == 'original_head'].set_index('dataset')
    for (ds, n), bb in sorted(boots.items()):
        g = d[(d['dataset'] == ds) & (d['n'] == n) & (d['method'] != 'original_head')]
        o = orig.loc[ds]
        r = {'tag': tag, 'dataset': ds, 'n': n, 'draws': bb['D'], 'unit': bb['unit'],
             'c_index_original': o['c_index'], 'c_index_mean': g['c_index'].mean(), 'c_index_sd': g['c_index'].std(ddof=1),
             'auroc_referable_original': o['auroc_referable'], 'auroc_referable_mean': g['auroc_referable'].mean(),
             'qwk_original': o['qwk'], 'qwk_mean': g['qwk'].mean(),
             'qwk_matched_original_mean': g['qwk_matched_original'].mean(),
             'mild_recall_original': o['mild_recall'], 'mild_recall_mean': g['mild_recall'].mean(),
             'max_preds_mismatch': g['preds_mismatch'].max(),
             'max_abs_qwk_vs_fewshot_head': (g['qwk'] - g['qwk_fewshot_head']).abs().max()}
        point = {'d_c_index': r['c_index_mean'] - r['c_index_original'],
                 'd_auroc_referable': r['auroc_referable_mean'] - r['auroc_referable_original'],
                 'd_qwk': r['qwk_mean'] - r['qwk_original'],
                 'qwk_ranking_part': g['qwk_ranking_part'].mean()}
        for k in BOOT_KEYS:
            r[k] = point[k]
            r[f'{k}_lo'], r[f'{k}_hi'] = np.nanpercentile(bb['bt'][k], [2.5, 97.5])
        out.append(r)
    S = pd.DataFrame(out)
    if len(S):
        for n in sorted(S['n'].unique()):
            have = [ds for ds in ORIGINAL_SITES if (ds, n) in boots]
            if len(have) < len(ORIGINAL_SITES):
                continue
            sub = S[(S['n'] == n) & S['dataset'].isin(have)]
            r = {'tag': tag, 'dataset': 'MEAN', 'n': n, 'draws': int(sub['draws'].min()), 'unit': 'mean of sites'}
            for c in sub.columns:
                if c not in r and c not in ('tag', 'dataset', 'n', 'draws', 'unit') and not c.endswith(('_lo', '_hi')):
                    r[c] = sub[c].mean()
            for k in BOOT_KEYS:
                m = np.mean([boots[(ds, n)]['bt'][k] for ds in have], axis=0)
                r[f'{k}_lo'], r[f'{k}_hi'] = np.nanpercentile(m, [2.5, 97.5])
            S = pd.concat([S, pd.DataFrame([r])], ignore_index=True)
    return S


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', required=True)
    ap.add_argument('--ns', default='10,25,50,100')
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--all_dev', action='store_true', help='also the all-DEV head fit (n = -1)')
    ap.add_argument('--datasets', default='', help='as fewshot_head.py (default the four original sites)')
    ap.add_argument('--pool_sites', default=','.join(fh.DATASETS), help='as fewshot_head.py')
    ap.add_argument('--check_preds', default='', help='Review-1 head_preds folder to compare grades with')
    ap.add_argument('--group_override', action='append', default=[], help='as recalibration_suite.py')
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'review2', 'head_ranking'))
    a = ap.parse_args(argv)
    set_group_override(a.group_override)
    tags = [t.strip() for t in a.tags.split(',') if t.strip()]
    ns = [int(x) for x in a.ns.split(',') if x.strip()]
    datasets = [d.strip() for d in a.datasets.split(',') if d.strip()] or None
    pool = [d.strip() for d in a.pool_sites.split(',') if d.strip()]
    if datasets is None and set(pool) == set(fh.DATASETS):
        pool = None                                   # exactly fewshot_head.main
    notes = Notes()
    rows, sums = [], []
    for tag in tags:
        r, boots = analyse(tag, ns, a.draws, a.seed, a.B, a.all_dev, datasets, pool, a.check_preds, notes)
        rows += r
        if r:
            sums.append(summarise(tag, pd.DataFrame(rows), boots))
    if not rows:
        sys.exit('review2_head_ranking: nothing analysed')
    os.makedirs(a.out_dir, exist_ok=True)
    draws = pd.DataFrame(rows)
    summ = pd.concat(sums, ignore_index=True)
    draws.round(6).to_csv(os.path.join(a.out_dir, 'head_ranking_draws.csv'), index=False)
    summ.round(6).to_csv(os.path.join(a.out_dir, 'head_ranking_summary.csv'), index=False)
    pd.DataFrame(notes.rows, columns=['tag', 'dataset', 'method', 'note']).to_csv(
        os.path.join(a.out_dir, 'head_ranking_notes.csv'), index=False)
    cols = ['tag', 'dataset', 'n', 'c_index_original', 'c_index_mean', 'd_c_index_lo', 'd_c_index_hi',
            'qwk_original', 'qwk_mean', 'qwk_matched_original_mean', 'qwk_ranking_part', 'max_preds_mismatch']
    with pd.option_context('display.width', 220, 'display.max_rows', 200):
        print(summ[cols].round(3).to_string(index=False))
    print(f'\nwritten: {a.out_dir}/head_ranking_draws.csv ({len(draws)} rows), head_ranking_summary.csv '
          f'({len(summ)} rows), head_ranking_notes.csv')


if __name__ == '__main__':
    main()
