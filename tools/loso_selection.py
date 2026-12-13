"""Leave-one-site-out (LOSO) repeat of the stage-3 and stage-5 model selection (Review 1, item C1a).

Purpose
  Stage 3 (phase2b_preprocess) and stage 5 (phase3b_joint) chose the main model with the DEV splits of all
  four external sites (amended endpoint: mean DEV QWK over messidor, ddr, deepdrid, idrid). This tool asks
  whether the same model would have been chosen if one site had been left out of selection: for every
  left-out site s it re-runs the unchanged selection code (src.evaluation.tables.phase_select, amended
  endpoint, report only) with select_dev_sets = the other three sites. No TEST file is read (the selection
  guard of phase_select stays active); WINNER.txt, summary.csv files and the phase's own phase_table*.csv
  are never written (checked by a before/after hash of every file of the phase folder).

  Rules implemented
  * amended (both stages): exactly phase_select(select_endpoint=amended). ADOPT iff the 95 % CI lower bound
    of the paired mean-DEV Delta QWK (each DEV set resampled independently, B=2000, seed 0) > 0, its Holm-
    adjusted p < 0.05 within the phase, Delta OOF QWK >= -noninf_margin and Delta mean-DEV referable AUROC
    >= -noninf_margin; winner = eligible ADOPT/REFERENCE arm with the largest paired Delta mean-DEV QWK.
  * original_stage3 (phase2b_preprocess only, left-out site = messidor): the original stage-3 rule used
    Messidor-2 DEV only: ADOPT iff [Delta Messidor-DEV QWK CI lower bound > 0] and [Delta QWK > 0.05] and
    [Delta Messidor-DEV mild (grade-1) recall CI lower bound > 0] and [Delta OOF QWK >= -0.005] and
    [Delta OOF referable AUROC >= -0.005]; winner = eligible ADOPT/REFERENCE arm with the highest OOF QWK
    (ties: OOF referable AUROC delta). With Messidor-2 left out, every Messidor-DEV quantity is replaced by
    the same quantity on the MEAN over the other three DEV sets (ddr, deepdrid, idrid), paired bootstrap
    with each DEV set resampled independently (B=2000, seed 0, percentile 95 % CI). Thresholds unchanged.
    The full-site version of this rule (Messidor DEV only) is cross-checked against
    phase_select(select_endpoint=original). For s != messidor the original rule does not use site s, so
    its winner cannot change; no row is written for those cases.
  The original stage-5 rule uses APTOS OOF only (no external DEV set) and is therefore not affected by LOSO.

Inputs (server paths, run from the repo root)
  results/<phase>/<tag>/{oof.npz, summary.csv, predictions_<site>_dev.npz} for every arm of the phase
  (Messidor-2 also as legacy predictions_external_dev.npz), the same files of the reference
  (stage 3: p2a_reg in results/phase2a_recipe/, stage 5: p2b_none), configs/config.yaml (noninf_margin,
  tost_margin). A missing DEV prediction file stops the run (as phase_select does).

Outputs
  results/<phase>/phase_table_amended_loso_<s>.csv     report-only tables of phase_select (s = left-out site)
  results/<phase>/phase_table_amended_loso_full.csv    the same run with all four sites (reproduces the
                                                       recorded phase_table_amended.csv)
  results/<phase>/phase_table_original_loso_full.csv   (phase2b only) phase_select original endpoint, cross-check
  <out_dir>/loso_winners.csv   one row per (stage, rule, left-out site): winner_full, winner_loso, same,
                               winner_recorded (winner column of the recorded phase_table_amended.csv),
                               winner_txt (first line of results/<phase>/WINNER.txt = lineage parent),
                               same_as_lineage (winner_loso == winner_txt; the RESULT line uses this),
                               runner_up_any + margin_any, margin_any_ci_lo/hi (eligible arm other than
                               the winner with the largest Delta mean-DEV QWK, any decision; paired
                               bootstrap of winner minus runner-up on the row's DEV sets, B=2000, seed 0),
                               runner_up_loso and margin_loso (amended: winner minus runner-up paired Delta
                               mean-DEV QWK; original_stage3: OOF QWK difference, the rule's ranking key),
                               crosscheck, and per arm <arm>_d_dev_mean_qwk, <arm>_ci_lo, <arm>_ci_hi,
                               <arm>_decision (paired Delta vs the reference on the row's DEV sets)
  <out_dir>/loso_arms.csv      long format: every arm under every selection (left_out = none for all sites)
  <out_dir>/phase_tables/      copies of the suffixed phase tables

Usage
  env/bin/python tools/loso_selection.py --phases phase2b_preprocess,phase3b_joint --out_dir results/master/loso_selection
  review 2 (stages 6 and 10; same rules, amended endpoint; training-source sites of the reference dropped):
  env/bin/python tools/loso_selection.py --phases phase4j_label_loss,phase10_ms_ddr,phase10_ms_deepdrid \
      --out_dir results/master/review2/loso_s6_s10
"""

import argparse
import glob
import hashlib
import os
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.tables import (EXT_DATASETS_ORDER, _align, _auroc, _dev_file, _load_npz, _mild, _paired,
                                   _paired_multi, _qwk, _train_sources_of, phase_select)
from src.evaluation.stats import holm
from src.utils.config import find_exp, resolve

# phase -> (paper stage, reference used by the recorded amended selection; SERVER_TODO.md D1/D2)
PHASES = {
    'phase2b_preprocess': ('3', 'p2a_reg'),
    'phase3b_joint': ('5', 'p2b_none'),
    # review 2: stages 6 and 10 (references as in SERVER_TODO.md E2 / E3). A site that is a training source
    # of the stage reference (DDR for phase10_ms_ddr, DeepDRiD for phase10_ms_deepdrid) is not a selection
    # site of that stage: run() drops it from the site list of that phase (never left out, never used).
    'phase4j_label_loss': ('6', 'p3b_joint'),
    'phase10_ms_ddr': ('10', 'p10d_ce'),
    'phase10_ms_deepdrid': ('10', 'p10q_ce'),
}
B_DEV = 2000          # same B and seed as phase_select for the DEV deltas
SEED = 0
ORIG_THR = 0.005      # original rule guards (hard-coded in phase_select)
ORIG_MIN_GAIN = 0.05  # original stage-3 rule: Delta QWK > 0.05


def loso_suffix(site):
    return f'_loso_{site}'


# ---------------------------------------------------------------------------
# protection of the phase's own files
# ---------------------------------------------------------------------------

def _tool_owned(path):
    return '_loso_' in os.path.basename(path)


def snapshot(phase, ref_tag):
    """sha256 of every file directly in results/<phase>/, every arm summary.csv and the reference summary."""
    files = [p for p in glob.glob(os.path.join('results', phase, '*')) if os.path.isfile(p)]
    files += glob.glob(os.path.join('results', phase, '*', 'summary.csv'))
    try:
        files.append(os.path.join(find_exp(ref_tag), 'summary.csv'))
    except FileNotFoundError:
        pass
    out = {}
    for p in sorted(set(files)):
        if os.path.isfile(p) and not _tool_owned(p):
            with open(p, 'rb') as fh:
                out[p] = hashlib.sha256(fh.read()).hexdigest()
    return out


def check_untouched(before, after):
    changed = [p for p in before if after.get(p) != before[p]]
    added = [p for p in after if p not in before]
    if changed or added:
        raise RuntimeError(f'loso_selection: files of the phase were changed {changed} or created {added}; '
                           f'the original phase tables / WINNER.txt / summaries must stay untouched')


# ---------------------------------------------------------------------------
# per-arm statistics (same helpers, B and seed as phase_select -> same numbers, unrounded)
# ---------------------------------------------------------------------------

def collect(phase, ref_tag, dev_sets):
    """Records in phase_select order: experiment, is_ref, eligible, oof_qwk_full, d_oof_qwk, d_bin_auroc,
    per_ds (list of (y, P_arm, P_ref) on the held-out DEV sets in common), dev_sets_used."""
    ref_dir = find_exp(ref_tag)
    _, y_oof_ref, P_oof_ref = _load_npz(os.path.join(ref_dir, 'oof.npz'))
    ref_dev = {}
    for ds in dev_sets:
        p = _dev_file(ref_dir, ds)
        if p:
            ref_dev[ds] = _load_npz(p)
    ref_sources = _train_sources_of(pd.read_csv(os.path.join(ref_dir, 'summary.csv')).iloc[0].to_dict(), ref_dir)
    exp_dirs = sorted(d for d in glob.glob(os.path.join('results', phase, '*'))
                      if os.path.isdir(d) and os.path.isfile(os.path.join(d, 'summary.csv')))
    recs = []
    for ed in exp_dirs:
        tag = os.path.basename(ed)
        summ = pd.read_csv(os.path.join(ed, 'summary.csv')).iloc[0].to_dict()
        eligible = str(summ.get('winner_eligible', 'true')).lower() != 'false'
        if tag == ref_tag:
            recs.append({'experiment': tag, 'is_ref': True, 'eligible': eligible,
                         'oof_qwk_full': _qwk(y_oof_ref, P_oof_ref), 'd_oof_qwk': 0.0, 'd_bin_auroc': None,
                         'per_ds': [], 'dev_sets_used': ''})
            continue
        if not os.path.isfile(os.path.join(ed, 'oof.npz')):
            continue
        _, y_oof, P_oof = _load_npz(os.path.join(ed, 'oof.npz'))
        assert np.array_equal(y_oof, y_oof_ref), f'OOF labels mismatch between {ref_tag} and {tag}'
        arm_dev = {}
        for ds in dev_sets:
            p = _dev_file(ed, ds)
            if p:
                arm_dev[ds] = _load_npz(p)
        arm_sources = _train_sources_of(summ, ed)
        common = [ds for ds in dev_sets if ds not in arm_sources and ds not in ref_sources
                  and ds in arm_dev and ds in ref_dev]
        recs.append({'experiment': tag, 'is_ref': False, 'eligible': eligible,
                     'oof_qwk_full': _qwk(y_oof, P_oof),
                     'd_oof_qwk': _qwk(y_oof, P_oof) - _qwk(y_oof_ref, P_oof_ref),
                     'd_bin_auroc': _auroc(y_oof, P_oof) - _auroc(y_oof_ref, P_oof_ref),
                     'per_ds': [_align(arm_dev[ds], ref_dev[ds], f'{tag}/{ds}', ref_tag, phase) for ds in common],
                     'dev_sets_used': ','.join(common)})
    return recs


def _dev_delta(per_ds, fn, single_paired=False):
    """Point estimate and 95 % CI of the paired DEV delta over the sets in per_ds (mean over sets, each
    resampled independently: _paired_multi, as the amended endpoint). single_paired=True and one set ->
    _paired, as phase_select's original Messidor-DEV rule (same resamples for one set, kept explicit)."""
    if not per_ds:
        return np.nan, np.nan, np.nan, 1.0
    if single_paired and len(per_ds) == 1:
        y, Pa, Pr = per_ds[0]
        d, (lo, hi), p, _ = _paired(y, Pa, Pr, fn, B_DEV, seed=SEED)
    else:
        d, (lo, hi), p = _paired_multi(per_ds, fn, B_DEV, seed=SEED)
    return float(d), float(lo), float(hi), float(p)


def amended_arms(phase, ref_tag, dev_sets, table_path):
    """Unrounded paired mean-DEV Delta QWK + CI and Holm-adjusted p (Holm over the phase's arms, as
    phase_select) per arm, with the decision read from phase_select's table."""
    tab = pd.read_csv(table_path).set_index('experiment')
    arms = []
    for r in collect(phase, ref_tag, dev_sets):
        if r['is_ref']:
            d, lo, hi, p = 0.0, np.nan, np.nan, np.nan
        else:
            d, lo, hi, p = _dev_delta(r['per_ds'], _qwk)
        row = tab.loc[r['experiment']] if r['experiment'] in tab.index else {}
        arms.append({'experiment': r['experiment'], 'is_ref': r['is_ref'], 'eligible': r['eligible'],
                     'd_dev_mean_qwk': d, 'ci_lo': lo, 'ci_hi': hi, 'dev_p': p,
                     'd_oof_qwk': r['d_oof_qwk'], 'oof_qwk_full': r['oof_qwk_full'],
                     'dev_p_holm': np.nan,
                     'decision': row.get('decision_amended', '') if len(row) else '',
                     'dev_sets_used': r['dev_sets_used'],
                     'table_d_dev_mean_qwk': row.get('d_dev_mean_qwk', np.nan) if len(row) else np.nan})
        t = arms[-1]['table_d_dev_mean_qwk']
        if not r['is_ref'] and not (pd.isna(t) or np.isnan(d)) and abs(float(t) - d) > 0.0051:
            print(f'WARNING loso_selection {phase}: {r["experiment"]} recomputed Delta {d:.4f} differs from the '
                  f'phase_select table value {t}')
    non_ref = [a for a in arms if not a['is_ref']]
    for a, ph in zip(non_ref, holm([a['dev_p'] for a in non_ref]) if non_ref else []):
        a['dev_p_holm'] = float(ph)
    return arms


def original_stage3(phase, ref_tag, dev_sets):
    """Original stage-3 rule on `dev_sets` (['messidor'] = the recorded rule; three sites = its LOSO version).
    Returns (arms, winner)."""
    recs = collect(phase, ref_tag, dev_sets)
    arms = []
    for r in recs:
        a = {'experiment': r['experiment'], 'is_ref': r['is_ref'], 'eligible': r['eligible'],
             'oof_qwk_full': r['oof_qwk_full'], 'd_oof_qwk': r['d_oof_qwk'], 'd_bin_auroc': r['d_bin_auroc'],
             'dev_sets_used': r['dev_sets_used']}
        if r['is_ref']:
            a.update({'d_dev_mean_qwk': 0.0, 'ci_lo': np.nan, 'ci_hi': np.nan, 'd_mild': 0.0,
                      'mild_ci_lo': np.nan, 'decision': 'REFERENCE'})
        else:
            a['d_dev_mean_qwk'], a['ci_lo'], a['ci_hi'], _ = _dev_delta(r['per_ds'], _qwk, single_paired=True)
            a['d_mild'], a['mild_ci_lo'], _, _ = _dev_delta(r['per_ds'], _mild, single_paired=True)
            ok = (a['ci_lo'] > 0.0 and a['d_dev_mean_qwk'] > ORIG_MIN_GAIN and a['mild_ci_lo'] > 0.0
                  and a['d_oof_qwk'] >= -ORIG_THR and a['d_bin_auroc'] >= -ORIG_THR)
            a['decision'] = 'ADOPT' if ok else 'REJECT'
        arms.append(a)
    cands = [a for a in arms if a['decision'] in ('REFERENCE', 'ADOPT') and a['eligible']]
    if not cands:
        return arms, ref_tag
    key = lambda x: (x.get('oof_qwk_full', 0.0), x.get('d_bin_auroc') or 0.0)
    return arms, sorted(cands, key=key, reverse=True)[0]['experiment']


def _runner_up(arms, winner, value='d_dev_mean_qwk'):
    cands = [a for a in arms if a['decision'] in ('REFERENCE', 'ADOPT', 'TENTATIVE') and a['eligible']
             and a['experiment'] != winner]
    w = [a for a in arms if a['experiment'] == winner]
    if not cands or not w:
        return '', np.nan
    best = sorted(cands, key=lambda a: np.nan_to_num(a[value], nan=-9.0), reverse=True)[0]
    return best['experiment'], float(w[0][value] - best[value])


def _dev_of(tag, dev_sets):
    ed = find_exp(tag)
    summ = pd.read_csv(os.path.join(ed, 'summary.csv')).iloc[0].to_dict()
    dev = {}
    for ds in dev_sets:
        p = _dev_file(ed, ds)
        if p:
            dev[ds] = _load_npz(p)
    return dev, _train_sources_of(summ, ed)


def margin_any(phase, arms, winner, dev_sets):
    """runner_up_any = eligible arm other than the winner with the largest paired Delta mean-DEV QWK vs the
    reference, whatever its decision; margin = paired mean-DEV QWK of winner minus runner_up_any on the
    DEV sets of the row (each set resampled independently, B=2000, seed 0) -> (runner, d, lo, hi)."""
    others = [a for a in arms if a['experiment'] != winner and a['eligible'] and not np.isnan(a['d_dev_mean_qwk'])]
    if not others:
        return '', np.nan, np.nan, np.nan
    ru = sorted(others, key=lambda a: a['d_dev_mean_qwk'], reverse=True)[0]['experiment']
    w_dev, w_src = _dev_of(winner, dev_sets)
    r_dev, r_src = _dev_of(ru, dev_sets)
    common = [ds for ds in dev_sets if ds in w_dev and ds in r_dev and ds not in w_src and ds not in r_src]
    if not common:
        return ru, np.nan, np.nan, np.nan
    per_ds = [_align(w_dev[ds], r_dev[ds], f'{winner}/{ds}', ru, phase) for ds in common]
    d, (lo, hi), _ = _paired_multi(per_ds, _qwk, B_DEV, seed=SEED)
    return ru, float(d), float(lo), float(hi)


def _winner_txt(phase):
    p = os.path.join('results', phase, 'WINNER.txt')
    if os.path.isfile(p):
        tok = open(p).read().split()
        return tok[0] if tok else ''
    return ''


def _margin_cols(phase, arms, winner, dev):
    ru, d, lo, hi = margin_any(phase, arms, winner, dev)
    return {'runner_up_any': ru, 'margin_any': round(d, 4), 'margin_any_ci_lo': round(lo, 4),
            'margin_any_ci_hi': round(hi, 4)}


def _lineage(winner_loso, winner_txt):
    return (winner_loso == winner_txt) if winner_txt else np.nan


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def _recorded_winner(phase):
    for name in ('phase_table_amended.csv', 'phase_table.csv'):
        p = os.path.join('results', phase, name)
        if os.path.isfile(p):
            t = pd.read_csv(p)
            amended = name != 'phase_table.csv' or ('endpoint' in t and (t['endpoint'] == 'amended').all())
            if 'winner' in t and amended:
                w = t.loc[t['winner'].astype(str).str.lower() == 'true', 'experiment']
                if len(w):
                    return str(w.iloc[0]), p
    return '', ''


def _sel_cfg(base, endpoint, dev_sets, suffix):
    c = dict(base)
    c.update({'select_endpoint': endpoint, 'select_report_only': True, 'select_dev_sets': list(dev_sets),
              'select_out_suffix': suffix})
    return c


def _arm_columns(arms):
    out = {}
    for a in arms:
        if a['is_ref']:
            continue
        e = a['experiment']
        out.update({f'{e}_d_dev_mean_qwk': round(a['d_dev_mean_qwk'], 4), f'{e}_ci_lo': round(a['ci_lo'], 4),
                    f'{e}_ci_hi': round(a['ci_hi'], 4), f'{e}_decision': a['decision']})
    return out


def _long(stage, phase, rule, left_out, arms, winner):
    rows = []
    for a in arms:
        r = {'stage': stage, 'phase': phase, 'rule': rule, 'left_out': left_out, 'experiment': a['experiment'],
             'is_reference': a['is_ref'], 'winner_eligible': a['eligible'], 'decision': a['decision'],
             'd_dev_mean_qwk': a['d_dev_mean_qwk'], 'ci_lo': a['ci_lo'], 'ci_hi': a['ci_hi'],
             'd_oof_qwk': a['d_oof_qwk'], 'oof_qwk': a['oof_qwk_full'], 'dev_sets_used': a['dev_sets_used'],
             'winner': a['experiment'] == winner}
        for k in ('dev_p_holm', 'd_bin_auroc', 'd_mild', 'mild_ci_lo'):
            if k in a:
                r[k] = a[k]
        rows.append(r)
    return rows


def phase_sites(ref_tag, sites):
    """Selection sites of a phase: `sites` without the training sources of its reference run (a site the
    reference was trained on is in-source for every arm of that phase and never drives its selection)."""
    ref_dir = find_exp(ref_tag)
    src = {str(x).strip().lower() for x in
           _train_sources_of(pd.read_csv(os.path.join(ref_dir, 'summary.csv')).iloc[0].to_dict(), ref_dir)}
    dropped = [s for s in sites if s in src]
    if dropped:
        print(f'note: {",".join(dropped)} = training source(s) of reference {ref_tag}: not a selection site here')
    return [s for s in sites if s not in src]


def run(phases, sites, out_dir, references=None, base_cfg=None):
    references = references or {}
    base_cfg = dict(base_cfg or {})
    sites = list(sites)
    os.makedirs(os.path.join(out_dir, 'phase_tables'), exist_ok=True)
    win_rows, long_rows = [], []
    all_sites = sites
    for phase in phases:
        stage = PHASES.get(phase, ('', None))[0]
        ref = resolve(references.get(phase) or PHASES.get(phase, ('', None))[1])
        if not ref:
            raise ValueError(f'loso_selection: no reference known for {phase}; give --references {phase}=<tag>')
        if not os.path.isdir(os.path.join('results', phase)):
            raise FileNotFoundError(f'loso_selection: results/{phase} not found (run from the repo root)')
        sites = phase_sites(ref, all_sites)
        if len(sites) < 2:
            raise ValueError(f'loso_selection {phase}: fewer than two selection sites left ({sites})')
        print(f'\n=== stage {stage or "?"}: {phase}, reference {ref}, sites {",".join(sites)} ===')
        before = snapshot(phase, ref)
        rec_winner, rec_path = _recorded_winner(phase)
        w_txt = _winner_txt(phase)
        if not w_txt:
            print(f'note: results/{phase}/WINNER.txt not found -> same_as_lineage left empty')

        def _sel(endpoint, dev, suffix):
            w = phase_select(phase, ref, cfg=_sel_cfg(base_cfg, endpoint, dev, suffix))
            tp = os.path.join('results', phase, f'phase_table_{endpoint}{suffix}.csv')
            shutil.copy2(tp, os.path.join(out_dir, 'phase_tables', f'{phase}_{os.path.basename(tp)}'))
            return w, tp

        # amended endpoint, all sites, then each left-out site
        w_full, tp_full = _sel('amended', sites, '_loso_full')
        if rec_winner and rec_winner != w_full:
            print(f'WARNING loso_selection {phase}: re-run winner {w_full} differs from the recorded winner '
                  f'{rec_winner} ({rec_path}); inputs may have changed since the recorded selection')
        arms_full = amended_arms(phase, ref, sites, tp_full)
        long_rows += _long(stage, phase, 'amended', 'none', arms_full, w_full)
        for s in sites:
            dev = [d for d in sites if d != s]
            w_s, tp = _sel('amended', dev, loso_suffix(s))
            used = pd.read_csv(tp)['dev_sets_used'].fillna('').astype(str)
            leak = [u for u in used if s in u.split(',')]
            if leak:
                raise RuntimeError(f'loso_selection {phase}: left-out site {s} appears in dev_sets_used {leak}')
            arms = amended_arms(phase, ref, dev, tp)
            ru, margin = _runner_up(arms, w_s)
            row = {'stage': stage, 'phase': phase, 'rule': 'amended', 'reference': ref, 'left_out': s,
                   'dev_sets': ','.join(dev), 'winner_full': w_full, 'winner_loso': w_s, 'same': w_s == w_full,
                   'winner_recorded': rec_winner, 'winner_txt': w_txt, 'same_as_lineage': _lineage(w_s, w_txt),
                   'runner_up_loso': ru, 'margin_loso': round(margin, 4), 'crosscheck': ''}
            row.update(_margin_cols(phase, arms, w_s, dev))
            row.update(_arm_columns(arms))
            win_rows.append(row)
            long_rows += _long(stage, phase, 'amended', s, arms, w_s)

        # original stage-3 rule with Messidor-2 left out
        if phase == 'phase2b_preprocess' and 'messidor' in sites:
            arms_o, w_o_full = original_stage3(phase, ref, ['messidor'])
            w_ps, _ = _sel('original', sites, '_loso_full')
            check = 'ok' if w_ps == w_o_full else f'MISMATCH phase_select original winner {w_ps}'
            if w_ps != w_o_full:
                print(f'WARNING loso_selection {phase}: original-rule re-implementation winner {w_o_full} '
                      f'differs from phase_select(original) {w_ps}')
            long_rows += _long(stage, phase, 'original_stage3', 'none', arms_o, w_o_full)
            dev = [d for d in sites if d != 'messidor']
            arms_l, w_o_loso = original_stage3(phase, ref, dev)
            ru, margin = _runner_up(arms_l, w_o_loso, value='oof_qwk_full')
            row = {'stage': stage, 'phase': phase, 'rule': 'original_stage3', 'reference': ref,
                   'left_out': 'messidor', 'dev_sets': ','.join(dev), 'winner_full': w_o_full,
                   'winner_loso': w_o_loso, 'same': w_o_loso == w_o_full, 'winner_recorded': rec_winner,
                   'winner_txt': w_txt, 'same_as_lineage': _lineage(w_o_loso, w_txt),
                   'runner_up_loso': ru, 'margin_loso': round(margin, 4), 'crosscheck': check}
            row.update(_margin_cols(phase, arms_l, w_o_loso, dev))
            row.update(_arm_columns(arms_l))
            win_rows.append(row)
            long_rows += _long(stage, phase, 'original_stage3', 'messidor', arms_l, w_o_loso)

        check_untouched(before, snapshot(phase, ref))
        print(f'{phase}: original phase tables, WINNER.txt and summaries unchanged (hash check)')

    win = pd.DataFrame(win_rows)
    base_cols = ['stage', 'phase', 'rule', 'reference', 'left_out', 'dev_sets', 'winner_full', 'winner_loso',
                 'same', 'winner_recorded', 'winner_txt', 'same_as_lineage', 'runner_up_loso', 'margin_loso',
                 'runner_up_any', 'margin_any', 'margin_any_ci_lo', 'margin_any_ci_hi', 'crosscheck']
    if len(win):
        win = win[base_cols + [c for c in win.columns if c not in base_cols]]
    win.to_csv(os.path.join(out_dir, 'loso_winners.csv'), index=False)
    pd.DataFrame(long_rows).to_csv(os.path.join(out_dir, 'loso_arms.csv'), index=False)
    print_summary(win)
    print(f'\nWritten: {os.path.join(out_dir, "loso_winners.csv")}, {os.path.join(out_dir, "loso_arms.csv")}')
    return win


def print_summary(win):
    """RESULT line rests on same_as_lineage (winner_loso == first line of results/<phase>/WINNER.txt, the
    lineage parent actually used), for the amended and the original-rule rows alike."""
    print('\n=== LOSO selection summary ===')
    if not len(win):
        print('no rows')
        return
    for (phase, rule), g in win.groupby(['phase', 'rule'], sort=False):
        head = (f'stage {g["stage"].iloc[0]} ({phase}, {rule} rule): WINNER.txt = {g["winner_txt"].iloc[0] or "?"}, '
                f're-run with all sites = {g["winner_full"].iloc[0]}')
        for _, r in g.iterrows():
            lin = r['same_as_lineage']
            tag = 'UNKNOWN (no WINNER.txt)' if pd.isna(lin) or lin == '' else ('same' if bool(lin) else 'DIFFERENT')
            print(f'{head}; left out {r["left_out"]} -> {r["winner_loso"]} ({tag} vs WINNER.txt; '
                  f'{"same" if bool(r["same"]) else "different"} vs re-run; runner-up {r["runner_up_any"]}, '
                  f'margin {r["margin_any"]} [{r["margin_any_ci_lo"]}, {r["margin_any_ci_hi"]}])')
    lin = win['same_as_lineage']
    unknown = lin.isna() | (lin.astype(str) == '')
    if unknown.any():
        print('RESULT: WINNER.txt missing for ' + ', '.join(sorted(set(win.loc[unknown, 'phase'])))
              + ' -> lineage comparison not possible there.')
    known = win[~unknown]
    bad = known[~known['same_as_lineage'].astype(bool)]
    if len(known) and bad.empty and not unknown.any():
        print('RESULT: main model unchanged for every left-out site.')
    elif len(bad):
        print('RESULT: the winner differs from WINNER.txt for: ' + '; '.join(
            f'stage {r.stage} {r.rule} without {r.left_out} -> {r.winner_loso} (WINNER.txt {r.winner_txt})'
            for r in bad.itertuples()))
        print('Next steps (REVIEW1_TODO C1a/C1b): a different stage-5 winner that exists already -> '
              'tools/recalibration_suite.py --tags <winner> --out_dir results/master/recal_loso; '
              'a different stage-3 winner -> C1b (GPU).')


def _parse_refs(s):
    out = {}
    for tok in (s or '').split(','):
        if tok.strip():
            if '=' not in tok:
                raise ValueError(f'--references entries must be phase=tag, got {tok!r}')
            k, v = tok.split('=', 1)
            out[k.strip()] = v.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phases', default='phase2b_preprocess,phase3b_joint')
    ap.add_argument('--sites', default=','.join(EXT_DATASETS_ORDER),
                    help='external sites used for selection; each is left out in turn')
    ap.add_argument('--references', default='',
                    help='phase=tag overrides (defaults: phase2b_preprocess=p2a_reg, phase3b_joint=p2b_none)')
    ap.add_argument('--out_dir', default=os.path.join('results', 'master', 'loso_selection'))
    ap.add_argument('--config', default=os.path.join('configs', 'config.yaml'),
                    help='noninf_margin / tost_margin are read from here (defaults 0.005 / 0.01)')
    a = ap.parse_args(argv)
    if not os.path.isdir('results'):
        sys.exit('loso_selection: no results/ folder here; run from the repo root')
    base = {}
    if os.path.isfile(a.config):
        y = yaml.safe_load(open(a.config)) or {}
        base = {k: y[k] for k in ('noninf_margin', 'tost_margin') if k in y}
    else:
        print(f'note: {a.config} not found -> noninf_margin 0.005, tost_margin 0.01')
    sites = [s.strip() for s in a.sites.split(',') if s.strip()]
    if len(sites) < 2:
        sys.exit('loso_selection: need at least two sites')
    run([p.strip() for p in a.phases.split(',') if p.strip()], sites, a.out_dir,
        references=_parse_refs(a.references), base_cfg=base)


if __name__ == '__main__':
    main()
