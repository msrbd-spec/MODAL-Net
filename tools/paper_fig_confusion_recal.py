"""Paper figure (Supplementary, review-1 item C4c): row-normalised TEST confusion matrices of the main model at each
external site before and after recalibration (no experiment code names in the figure).

Rows of panels = grading rules, columns = sites:
  argmax                     the model's own prediction                       (recal_summary method argmax, n 0)
  all-DEV cut-points         cut-points fitted on all labelled DEV images     (method all_dev_cuts, n -1)
  head fine-tuning, n = N    few-label last-layer fine-tuning, N DEV labels   (method fewshot_head_ft, n N), OPTIONAL
Each cell = share of the images of a reference grade (row) given each predicted grade (column), in %. Panel titles
give the summary's qwk_mean (for head fine-tuning: the mean QWK over draws, as in the tables).

Reads
  results/master/recal_r1/recal_summary.csv   columns cm_i_j (true i, predicted j) of the per-site rows. For the
                                              draw-based head fine-tuning rows the summed / mean confusion over
                                              draws is read from cm_i_j or cm_i_j_mean (row-normalising a mean over
                                              equal-sized draws equals row-normalising the sum over draws).
  OPTIONAL fallback for the head rows when the summary has no confusion columns for them:
    --head_preds_dir/head_preds_<tag>_<site>_n<N>.npz (tools/fewshot_head.py --save_preds): key `cm`
    ((draws, 5, 5) or (5, 5) counts) if present, else keys ids + pred (draws, N_test) with the TEST labels of
    results/<phase>/<tag>/predictions_<site>_test.npz matched by id; confusion summed over draws.
  Order of use: run AFTER tools/fewshot_head.py (--per_grade --save_preds results/master/recal_r1/head_preds) and
  tools/recalibration_suite.py (--per_grade --out_dir results/master/recal_r1); --per_grade on both tools is what
  writes the head fine-tuning cm_i_j columns (the defaults of --summary / --head_preds_dir are those paths).
  If head fine-tuning confusion counts are found nowhere, only argmax and all-DEV cut-points are drawn (a note is
  printed).
Writes
  <out>.png and <out>.pdf at 300 dpi (default results/figures/figS_confusion_recal); an existing figure is never
  overwritten unless --overwrite is given.

Usage
  env/bin/python tools/paper_fig_confusion_recal.py --tag p3b_joint \\
      --summary results/master/recal_r1/recal_summary.csv --out results/figures/figS_confusion_recal
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

K = 5
SITE_NAMES = {'messidor': 'Messidor-2', 'ddr': 'DDR', 'deepdrid': 'DeepDRiD', 'idrid': 'IDRiD',
              'sustech': 'SUSTech-SYSU'}
DEFAULT_SITES = 'messidor,ddr,deepdrid,idrid'
DEFAULT_SUMMARY = os.path.join('results', 'master', 'recal_r1', 'recal_summary.csv')
DEFAULT_OUT = os.path.join('results', 'figures', 'figS_confusion_recal')
DEFAULT_HEAD_PREDS = os.path.join('results', 'master', 'recal_r1', 'head_preds')


def rules(head_n):
    """[(key, method, n, label)] in drawing order."""
    return [('argmax', 'argmax', 0, 'Argmax'),
            ('all_dev_cuts', 'all_dev_cuts', -1, 'All-DEV cut-points'),
            ('head', 'fewshot_head_ft', int(head_n), f'Head fine-tuning, n = {int(head_n)}')]


def confusion_from_row(row):
    """(K, K) confusion counts of one summary row from cm_i_j, else cm_i_j_mean; None when neither is complete."""
    for fmt in ('cm_{}_{}', 'cm_{}_{}_mean'):
        cols = [fmt.format(i, j) for i in range(K) for j in range(K)]
        if all(c in row.index for c in cols):
            v = np.array([row[c] for c in cols], dtype=float)
            if np.all(np.isfinite(v)):
                return v.reshape(K, K)
    return None


def row_normalise(cm):
    """Row shares; rows without images stay NaN."""
    cm = np.asarray(cm, dtype=float)
    s = cm.sum(1, keepdims=True)
    return np.divide(cm, s, out=np.full_like(cm, np.nan), where=s > 0)


def _head_from_preds(head_dir, tag, site, n, exp_dir):
    """Summed confusion over draws from the stored head predictions, or None."""
    if not head_dir:
        return None
    p = os.path.join(head_dir, f'head_preds_{tag}_{site}_n{int(n)}.npz')
    if not os.path.isfile(p):
        return None
    with np.load(p, allow_pickle=True) as f:
        if 'cm' in f.files:
            cm = np.asarray(f['cm'], dtype=float)
            return cm.reshape(-1, K, K).sum(0)
        if 'ids' not in f.files or 'pred' not in f.files:
            return None
        ids = np.array([str(i) for i in f['ids']])
        pred = np.atleast_2d(np.asarray(f['pred'], dtype=int))
    if not exp_dir:
        return None
    from tools.adaptation_curve import _load
    test = _load(exp_dir, site, 'test')
    if test is None:
        return None
    lab = dict(zip(test[0], test[1]))
    if pred.shape[1] != len(ids) or any(i not in lab for i in ids):
        print(f'paper_fig_confusion_recal: {p}: ids do not match the TEST prediction file -> not used')
        return None
    y = np.array([lab[i] for i in ids], dtype=int)
    return sum(np.bincount(y * K + d, minlength=K * K).reshape(K, K) for d in pred).astype(float)


def collect(summ, tag, sites, head_n, head_dir='', exp_dir=''):
    """{rule key: {site: (cm (K, K), qwk or nan)}} for every rule with a confusion matrix at EVERY site,
    plus a list of notes."""
    out, notes = {}, []
    s = summ[summ['tag'] == tag]
    for key, method, n, label in rules(head_n):
        got = {}
        for site in sites:
            r = s[(s['dataset'] == site) & (s['method'] == method) & (s['n'] == n)]
            cm = confusion_from_row(r.iloc[0]) if len(r) else None
            q = float(r['qwk_mean'].iloc[0]) if len(r) and 'qwk_mean' in r.columns else np.nan
            if cm is None and key == 'head':
                cm = _head_from_preds(head_dir, tag, site, n, exp_dir)
            if cm is not None:
                got[site] = (cm, q)
        if len(got) == len(sites):
            out[key] = got
        elif key == 'head':
            notes.append(f'note: no head fine-tuning (n = {n}) confusion counts for '
                         f'{",".join(x for x in sites if x not in got)} (summary cm_i_j / cm_i_j_mean or stored '
                         'head predictions): drawing argmax vs all-DEV cut-points only')
        else:
            raise SystemExit(f'paper_fig_confusion_recal: no {method} confusion columns (cm_i_j) for tag {tag} at '
                             f'{",".join(x for x in sites if x not in got)} in the summary: required')
    return out, notes


def draw(data, sites, head_n, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'font.weight': 'bold',
                         'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'axes.titlesize': 11.5,
                         'axes.labelsize': 11, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
                         'savefig.dpi': 300})
    rl = [r for r in rules(head_n) if r[0] in data]
    nr, nc = len(rl), len(sites)
    fig, axes = plt.subplots(nr, nc, figsize=(2.55 * nc + 0.9, 2.55 * nr + 0.35), squeeze=False)
    cmap = plt.get_cmap('Blues')
    im = None
    for i, (key, _, _, label) in enumerate(rl):
        for j, site in enumerate(sites):
            ax = axes[i][j]
            cm, q = data[key][site]
            R = row_normalise(cm)
            im = ax.imshow(np.nan_to_num(R, nan=0.0), cmap=cmap, vmin=0.0, vmax=1.0)
            for a in range(K):
                for b in range(K):
                    v = R[a, b]
                    txt = '–' if not np.isfinite(v) else f'{100 * v:.0f}'
                    ax.text(b, a, txt, ha='center', va='center', fontsize=10, fontweight='bold',
                            color='white' if np.isfinite(v) and v > 0.55 else 'black')
            ax.set_xticks(range(K))
            ax.set_yticks(range(K))
            ax.tick_params(length=2.5, width=0.6)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.6)
            name = SITE_NAMES.get(site, site)
            qtxt = f'QWK {q:.2f}' if np.isfinite(q) else ''
            ax.set_title(f'{name}\n{qtxt}' if i == 0 else qtxt, fontsize=11.5)
            if i == nr - 1:
                ax.set_xlabel('Predicted grade')
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(f'{label}\nReference grade', fontsize=11)
            else:
                ax.set_yticklabels([])
    fig.tight_layout(rect=(0, 0, 0.93, 1), w_pad=0.6, h_pad=0.8)
    cax = fig.add_axes([0.945, 0.18, 0.015, 0.64])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(['0', '25', '50', '75', '100'])
    cb.set_label('Share of reference grade (%)', fontweight='bold')
    for t in cb.ax.get_yticklabels():
        t.set_fontweight('bold')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return [r[0] for r in rl]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', default='p3b_joint')
    ap.add_argument('--summary', default=DEFAULT_SUMMARY)
    ap.add_argument('--sites', default=DEFAULT_SITES)
    ap.add_argument('--head_n', type=int, default=100)
    ap.add_argument('--head_preds_dir', default=DEFAULT_HEAD_PREDS,
                    help='fallback for the head rows: stored head predictions (optional)')
    ap.add_argument('--exp_dir', default='', help='results/<phase>/<tag> (default: found from --tag); only for the '
                                                  'stored-prediction fallback')
    ap.add_argument('--out', default=DEFAULT_OUT, help='output stem (.png and .pdf are written)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    if not os.path.isfile(a.summary):
        raise SystemExit(f'paper_fig_confusion_recal: {a.summary} not found (run tools/recalibration_suite.py first)')
    for ext in ('png', 'pdf'):
        if os.path.exists(f'{a.out}.{ext}') and not a.overwrite:
            raise SystemExit(f'paper_fig_confusion_recal: {a.out}.{ext} exists; refusing to overwrite (pass '
                             '--overwrite or another --out)')
    import pandas as pd
    summ = pd.read_csv(a.summary)
    sites = [s.strip() for s in a.sites.split(',') if s.strip()]
    exp_dir = a.exp_dir
    if not exp_dir:
        try:
            from src.utils.config import find_exp
            exp_dir = find_exp(a.tag)
        except FileNotFoundError:
            exp_dir = ''
    head_dir = a.head_preds_dir if a.head_preds_dir and os.path.isdir(a.head_preds_dir) else ''
    data, notes = collect(summ, a.tag, sites, a.head_n, head_dir, exp_dir)
    for n in notes:
        print(f'paper_fig_confusion_recal: {n}')
    drawn = draw(data, sites, a.head_n, a.out)
    print(f'paper_fig_confusion_recal: rules drawn: {", ".join(drawn)}; sites: {", ".join(sites)}')
    print(f'paper_fig_confusion_recal: written {a.out}.png/.pdf (300 dpi)')


if __name__ == '__main__':
    main()
