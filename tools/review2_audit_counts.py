"""Grade counts of the few-label audit samples (Review 2, item 4b). CPU, seconds; reads DEV labels only.

The few-label rules (recalibration_suite fewshot_* and fewshot_head.py) draw n labelled DEV images per site
with adaptation_curve._draw_indices(len(y_dev), n, draws, dataset, seed) on the DEV images sorted by id (the
order of adaptation_curve._load). This tool rebuilds exactly those draws and counts the images of every grade
in each of them, then joins the per-draw TEST results of the earlier runs, so that weak draws can be traced to
their grade mix.

Inputs (server, repo root)
  results/<phase>/<tag>/predictions_<ds>_dev.npz   (ids, y_true) of each tag
  --recal_draws  recal_draws.csv of tools/recalibration_suite.py (Review 1: results/master/recal_r1/...)
  --head_draws   fewshot_head_draws.csv of tools/fewshot_head.py (Review 1: results/master/recal_r1/...)
  Both are optional; their rows with info n_labels are joined on (tag, dataset, n, draw).

Outputs (--out_dir, default results/master/review2/audit_counts)
  audit_draw_counts.csv   tag, dataset, n, draw, n_dev, g0..g4 (grade counts of the draw), then for every
                          joined method qwk_<method> and mild_recall_<method>; argmax_qwk of the site
  audit_count_summary.csv per (tag, dataset, n): for each grade mean / min / max count and the number of
                          draws without that grade (zero_g<k>); for each joined method the mean, sd, min and
                          max QWK over draws, the number of draws below argmax (below_argmax_<method>) and
                          the Spearman correlation of the draw QWK with the number of grade-1, -3 and -4
                          images (rho_g1_<method>, ...)

Usage
  env/bin/python tools/review2_audit_counts.py --tags p3b_joint --datasets messidor,ddr,deepdrid,idrid,sustech \\
      --recal_draws results/master/recal_unseen/recal_draws.csv --head_draws results/master/recal_unseen/fewshot_head_draws.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import find_exp  # noqa: E402
from tools.adaptation_curve import _draw_indices, _load  # noqa: E402

K = 5
METHODS_DEFAULT = 'fewshot_plain,fewshot_shrink,fewshot_g14,fewshot_head_ft'


def counts_table(tags, datasets, ns, draws, seed):
    rows = []
    for tag in tags:
        exp_dir = find_exp(tag)
        for ds in datasets:
            dev = _load(exp_dir, ds, 'dev')
            if dev is None:
                print(f'review2_audit_counts: {tag}: no {ds} DEV predictions -> skipped')
                continue
            y = dev[1]
            for n in ns:
                if n >= len(y):
                    continue
                for j, idx in enumerate(_draw_indices(len(y), n, draws, ds, seed)):
                    c = np.bincount(y[idx], minlength=K)
                    rows.append({'tag': tag, 'dataset': ds, 'n': int(n), 'draw': j, 'n_dev': len(y),
                                 **{f'g{k}': int(c[k]) for k in range(K)}})
    return pd.DataFrame(rows)


def join_results(t, recal_draws, head_draws, methods):
    frames = [pd.read_csv(p) for p in (recal_draws, head_draws) if p and os.path.isfile(p)]
    for p in (recal_draws, head_draws):
        if p and not os.path.isfile(p):
            print(f'review2_audit_counts: {p} not found -> not joined')
    if not frames:
        return t, []
    d = pd.concat(frames, ignore_index=True)
    argmax = d[d['method'] == 'argmax'].groupby(['tag', 'dataset'])['qwk'].first().rename('argmax_qwk')
    d = d[(d['info'] == 'n_labels') & d['method'].isin(methods)]
    d = d.drop_duplicates(['tag', 'dataset', 'method', 'n', 'draw'])
    used = [m for m in methods if m in set(d['method'])]
    for m in used:
        s = d[d['method'] == m][['tag', 'dataset', 'n', 'draw', 'qwk', 'mild_recall']]
        s = s.rename(columns={'qwk': f'qwk_{m}', 'mild_recall': f'mild_recall_{m}'})
        t = t.merge(s, on=['tag', 'dataset', 'n', 'draw'], how='left')
    if len(argmax):
        t = t.merge(argmax.reset_index(), on=['tag', 'dataset'], how='left')
    return t, used


def summary(t, used):
    out = []
    for (tag, ds, n), g in t.groupby(['tag', 'dataset', 'n'], sort=False):
        r = {'tag': tag, 'dataset': ds, 'n': n, 'draws': len(g), 'n_dev': int(g['n_dev'].iloc[0])}
        for k in range(K):
            c = g[f'g{k}']
            r.update({f'g{k}_mean': c.mean(), f'g{k}_min': int(c.min()), f'g{k}_max': int(c.max()),
                      f'zero_g{k}': int((c == 0).sum())})
        for m in used:
            q = g[f'qwk_{m}']
            if q.notna().sum() == 0:
                continue
            r.update({f'qwk_mean_{m}': q.mean(), f'qwk_sd_{m}': q.std(ddof=1), f'qwk_min_{m}': q.min(),
                      f'qwk_max_{m}': q.max()})
            if 'argmax_qwk' in g:
                r[f'below_argmax_{m}'] = int((q < g['argmax_qwk']).sum())
            for k in (1, 3, 4):
                ok = q.notna()
                x = g.loc[ok, f'g{k}']
                r[f'rho_g{k}_{m}'] = spearmanr(x, q[ok])[0] if x.nunique() > 1 and q[ok].nunique() > 1 else np.nan
        out.append(r)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', default='p3b_joint')
    ap.add_argument('--datasets', default='messidor,ddr,deepdrid,idrid')
    ap.add_argument('--ns', default='10,25,50,100')
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--recal_draws', default='')
    ap.add_argument('--head_draws', default='')
    ap.add_argument('--methods', default=METHODS_DEFAULT, help='few-label methods to join')
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'review2', 'audit_counts'))
    a = ap.parse_args(argv)
    split = lambda s: [x.strip() for x in s.split(',') if x.strip()]  # noqa: E731
    t = counts_table(split(a.tags), split(a.datasets), [int(x) for x in split(a.ns)], a.draws, a.seed)
    if t.empty:
        sys.exit('review2_audit_counts: no DEV predictions found for any tag / dataset')
    t, used = join_results(t, a.recal_draws, a.head_draws, split(a.methods))
    s = summary(t, used)
    os.makedirs(a.out_dir, exist_ok=True)
    t.round(6).to_csv(os.path.join(a.out_dir, 'audit_draw_counts.csv'), index=False)
    s.round(6).to_csv(os.path.join(a.out_dir, 'audit_count_summary.csv'), index=False)
    show = ['tag', 'dataset', 'n'] + [f'g{k}_mean' for k in range(K)] + [f'zero_g{k}' for k in (1, 3, 4)]
    with pd.option_context('display.width', 220, 'display.max_rows', 200):
        print(s[show].round(2).to_string(index=False))
    print(f'joined methods: {used or "none"}')
    print(f'written: {a.out_dir}/audit_draw_counts.csv ({len(t)} rows), audit_count_summary.csv ({len(s)} rows)')


if __name__ == '__main__':
    main()
