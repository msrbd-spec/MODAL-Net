"""Evaluation datasets and extra training sources: Messidor-2, DDR, DeepDRiD, IDRiD (+ unseen SUSTech-SYSU).

Every evaluation set has a frozen split file written by `--mode make_external_splits`:

    splits/external/<dataset>_<split>.csv      columns: id_code, diagnosis, path, group
    splits/external/exclusions.csv             evaluation images removed as duplicates of training images
    splits/external/manifest.json              counts per split and the rules that produced them

Splits (official splits wherever the dataset ships them):
    messidor : dev / test        = the exam-grouped DEV (~20 %) / TEST (~80 %) of splits/messidor_*_ids.json
                                    (never filtered: every finished run was reported on exactly these images)
    ddr      : train / dev / test = official DR_grading train / valid / test, grade 5 (ungradable) removed
    deepdrid : train / dev / test = official regular-fundus training / validation / Challenge-1 evaluation set,
                                    one label per IMAGE from the eye-level column (left_eye_DR_Level or right_eye_DR_Level)
    idrid    : dev / test        = official Disease-Grading training set (413) / testing set (103)

    sustech  : dev / test        = UNSEEN site (review 1), see "Unseen sites" below

The `train` split exists only for datasets that can be added as a training source (extra_sources).
The APTOS test set (366 images) and Messidor-2 DEV / TEST stay exactly as before and are never filtered;
their overlap with each run's training images is reported by tools/leakage_check.py instead.
Duplicate exclusion applies to DDR, DeepDRiD and IDRiD (dev and test), which no finished run was scored on.

Unseen sites (src.utils.config.UNSEEN_DATASETS = ('sustech',)), added after the study:
    They are NOT in EXTERNAL_DATASETS, so external_sets / select_dev_sets cannot name them (validate_cfg),
    eval_set_names / heldout_datasets / available_datasets never return them, and the default modes
    (make_external_splits, dedup_external, evaluate, target_adapt, extract_features) behave exactly as before.
    They are processed only with --set only_sets=[sustech], which ADDS files and never rewrites existing ones:
        dedup_external        results/phase0_protocol/audit/duplicates_external_<d>.csv (pairs involving <d>)
        make_external_splits  splits/external/<d>_{dev,test}.csv, exclusions_<d>.csv, summary_<d>.csv and two
                              new entries "<d>_dev", "<d>_test" in manifest.json["splits"] plus
                              manifest.json["added_sets"][<d>] (all existing entries are kept unchanged)
    SUSTech-SYSU (Lin et al., Sci Data 2020; paths: sustech): originalImages/<nnnn>.jpg + drLabels.csv, columns
    by POSITION (header names vary): file name, eye (0 left / 1 right), ICDR 0-5, AAO, Scottish. Rules fixed
    before any prediction was looked at: grade = ICDR column (paths.sustech.grade_column = 2); ICDR 5 ("DR with
    laser spots or scars") excluded (exclude_grades); no patient ids -> group = image; DEV ~20 % / TEST ~80 %
    = fold 0 of a 5-fold stratified split by grade, shuffle=True, random_state=42 (the Messidor-2 DEV/TEST rule;
    StratifiedKFold because every group is one image, which keeps the split identical across scikit-learn versions)
    on the image-id-sorted frame, BEFORE duplicate exclusion; then images that duplicate a training-pool image
    (pHash Hamming <= dedup_exclude_max, like DDR / DeepDRiD / IDRiD) are removed from DEV and TEST.
    Ids are 'sustech_<file stem>' (e.g. sustech_0001), so they are never read as numbers.
"""

import glob
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from src.utils.config import EXTERNAL_DATASETS, UNSEEN_DATASETS

SPLIT_DIR = os.path.join('splits', 'external')
AUDIT_DIR = os.path.join('results', 'phase0_protocol', 'audit')

# Domain ids carried by every sample (DRDataset.domain); used by multi-source sampling and coral_src offsets.
DOMAIN_IDS = {'aptos': 0, 'eyepacs': 1, 'messidor': 2, 'ddr': 3, 'deepdrid': 4, 'idrid': 5, 'sustech': 6}

# Which splits each external dataset provides.
DATASET_SPLITS = {
    'messidor': ('dev', 'test'),
    'ddr': ('train', 'dev', 'test'),
    'deepdrid': ('train', 'dev', 'test'),
    'idrid': ('dev', 'test'),
    'sustech': ('dev', 'test'),
}

# Dataset labels used inside the duplicate-audit CSVs.
AUDIT_LABELS = {'aptos': 'APTOS', 'eyepacs': 'EyePACS', 'messidor': 'Messidor',
                'ddr': 'DDR', 'deepdrid': 'DeepDRiD', 'idrid': 'IDRiD', 'sustech': 'SUSTech'}

# Evaluation sets that are never filtered (protocol frozen before the external datasets were added).
UNFILTERED = ('messidor',)

DISPLAY_NAMES = {'aptos_test': 'APTOS test', 'oof': 'APTOS OOF',
                 'messidor_dev': 'Messidor-2 DEV', 'messidor_test': 'Messidor-2 TEST',
                 'ddr_dev': 'DDR dev', 'ddr_test': 'DDR test',
                 'deepdrid_dev': 'DeepDRiD dev', 'deepdrid_test': 'DeepDRiD test',
                 'idrid_dev': 'IDRiD dev', 'idrid_test': 'IDRiD test',
                 'sustech_dev': 'SUSTech-SYSU DEV', 'sustech_test': 'SUSTech-SYSU TEST'}

# Split rule of the unseen sites without official splits (identical to make_messidor_split).
UNSEEN_SPLIT_FOLDS = 5
UNSEEN_SPLIT_SEED = 42


# ---------------------------------------------------------------------------
# Minimal .xlsx reader (the cluster has no openpyxl; DeepDRiD ships its test labels as .xlsx)
# ---------------------------------------------------------------------------

_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def _col_index(cell_ref):
    letters = re.match(r'([A-Z]+)', cell_ref).group(1)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord('A') + 1)
    return idx - 1


def read_xlsx_first_sheet(path):
    """Read the first worksheet of an .xlsx file into a DataFrame (first row = header).

    Supports shared strings, inline strings and numeric cells, which is what DeepDRiD uses.
    """
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.findall('m:si', _NS):
                shared.append(''.join(t.text or '' for t in si.iter('{%s}t' % _NS['m'])))
        sheets = sorted(n for n in z.namelist() if re.match(r'xl/worksheets/sheet\d+\.xml$', n))
        if not sheets:
            raise ValueError(f'{path}: no worksheet found')
        root = ET.fromstring(z.read(sheets[0]))
    rows = []
    for r in root.iter('{%s}row' % _NS['m']):
        vals = {}
        for c in r.findall('m:c', _NS):
            ref, typ = c.get('r'), c.get('t')
            v = c.find('m:v', _NS)
            if typ == 's' and v is not None:
                val = shared[int(v.text)]
            elif typ == 'inlineStr':
                val = ''.join(t.text or '' for t in c.iter('{%s}t' % _NS['m']))
            elif v is not None:
                txt = v.text
                try:
                    f = float(txt)
                    val = int(f) if f.is_integer() else f
                except (TypeError, ValueError):
                    val = txt
            else:
                val = None
            vals[_col_index(ref)] = val
        if vals:
            width = max(vals) + 1
            rows.append([vals.get(i) for i in range(width)])
    if not rows:
        return pd.DataFrame()
    header = [str(h).strip() for h in rows[0]]
    body = [row + [None] * (len(header) - len(row)) for row in rows[1:]]
    return pd.DataFrame([row[:len(header)] for row in body], columns=header)


# ---------------------------------------------------------------------------
# Raw frames, built from the files each dataset ships
# ---------------------------------------------------------------------------

def _frame(ids, labels, paths, groups):
    df = pd.DataFrame({'id_code': [str(i) for i in ids], 'diagnosis': [int(v) for v in labels],
                       'path': [str(p) for p in paths], 'group': [str(g) for g in groups]})
    assert df['id_code'].is_unique, 'duplicate id_code inside one split'
    assert df['diagnosis'].between(0, 4).all(), 'labels outside 0..4'
    return df.reset_index(drop=True)


def _messidor_raw(cfg, split):
    from src.data.splits import messidor_frame, _exam_groups
    d = messidor_frame(cfg, split)
    return _frame(d['id_code'], d['diagnosis'], [''] * len(d), _exam_groups(d))


def _ddr_raw(cfg, split):
    root = cfg['paths']['ddr']['root']
    official = {'train': 'train', 'dev': 'valid', 'test': 'test'}[split]
    txt = os.path.join(root, f'{official}.txt')
    if not os.path.isfile(txt):
        raise FileNotFoundError(f'DDR label file not found: {txt}')
    ids, labels, paths = [], [], []
    for line in open(txt):
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        fname, grade = parts[0], int(parts[1])
        if grade == 5:          # ungradable
            continue
        ids.append(os.path.splitext(fname)[0])
        labels.append(grade)
        paths.append(os.path.join(root, official, fname))
    return _frame(ids, labels, paths, ids)


def _deepdrid_raw(cfg, split):
    P = cfg['paths']['deepdrid']
    root = P['root']
    if split in ('train', 'dev'):
        sub = P['train_dir'] if split == 'train' else P['val_dir']
        csv = os.path.join(root, sub, P['train_csv'] if split == 'train' else P['val_csv'])
        if not os.path.isfile(csv):
            raise FileNotFoundError(f'DeepDRiD csv not found: {csv}')
        d = pd.read_csv(csv)
        img = d['image_id'].astype(str)
        left, right = d['left_eye_DR_Level'], d['right_eye_DR_Level']
        # Each row carries exactly one eye-level label. The file name normally says which eye
        # (_l / _r), but a few rows (e.g. 56_l3) have the label in the other column, so the
        # non-empty column is used and rows with two different labels are rejected.
        both = left.notna() & right.notna() & (left != right)
        if both.any():
            raise ValueError(f'{csv}: rows with two different eye-level labels: {img[both].tolist()[:5]}')
        lab = left.where(left.notna(), right)
        if lab.isna().any():
            raise ValueError(f'{csv}: images without an eye-level DR label: {img[lab.isna()].tolist()[:5]}')
        lab = lab.to_numpy()
        pats = d['patient_id'].astype(str)
        paths = [os.path.join(root, sub, 'Images', p, f'{i}.jpg') for p, i in zip(pats, img)]
        return _frame(img, lab.astype(int), paths, pats)
    sub = P['test_dir']
    xl = os.path.join(root, sub, P['test_labels'])
    if not os.path.isfile(xl):
        raise FileNotFoundError(f'DeepDRiD test labels not found: {xl}')
    d = read_xlsx_first_sheet(xl)
    lab_col = [c for c in d.columns if c.lower().startswith('dr_level')][0]
    d = d.dropna(subset=['image_id', lab_col])
    img = d['image_id'].astype(str)
    pats = img.str.split('_').str[0]
    paths = [os.path.join(root, sub, 'Images', p, f'{i}.jpg') for p, i in zip(pats, img)]
    return _frame(img, d[lab_col].astype(int), paths, pats)


def _idrid_raw(cfg, split):
    P = cfg['paths']['idrid']
    root = P['root']
    csv = os.path.join(root, P['train_csv'] if split == 'dev' else P['test_csv'])
    img_dir = os.path.join(root, P['train_images'] if split == 'dev' else P['test_images'])
    if not os.path.isfile(csv):
        raise FileNotFoundError(f'IDRiD label file not found: {csv}')
    d = pd.read_csv(csv)
    d = d.loc[:, ~d.columns.str.startswith('Unnamed')]
    name_col = [c for c in d.columns if c.strip().lower() == 'image name'][0]
    lab_col = [c for c in d.columns if c.strip().lower() == 'retinopathy grade'][0]
    d = d.dropna(subset=[name_col])
    prefix = 'tr_' if split == 'dev' else 'te_'
    names = d[name_col].astype(str).str.strip()
    # train and test folders reuse the same file names, so the id carries the split prefix
    return _frame(prefix + names, d[lab_col], [os.path.join(img_dir, f'{n}.jpg') for n in names], prefix + names)


def _is_int(v):
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return False
    return f == int(f)


# Published ICDR counts of the 1,219 SUSTech-SYSU images (Lin et al. 2020, Table 1); used only for a warning.
SUSTECH_PUBLISHED_N = 1219
SUSTECH_PUBLISHED_ICDR = {0: 631, 1: 24, 2: 365, 3: 73, 4: 58, 5: 68}
_NOTED = set()


def sustech_paths(cfg):
    """(labels_csv, images_dir) of SUSTech-SYSU. The configured paths are used when the label file exists.
    Otherwise (e.g. the zip was unpacked with an extra top-level folder) drLabels.csv is searched recursively
    under the dataset root paths.sustech.root (datasets/SUSTech_SYSU; no search without it): exactly
    one match -> it and its folder are used (a NOTE prints the resolved paths); none or several -> ValueError
    with the paths found and the configs/config.yaml lines to edit."""
    P = cfg['paths']['sustech']
    csv, img_dir = P['labels_csv'], P['images']
    if os.path.isfile(csv):
        return csv, img_dir
    root = P.get('root')
    target = os.path.basename(csv).lower()
    found = []
    if root and os.path.isdir(root):
        for dp, dns, fns in os.walk(root):
            dns.sort()
            found += [os.path.join(dp, f) for f in sorted(fns) if f.lower() == target]
    if len(found) == 1:
        csv = found[0]
        img_dir = os.path.dirname(csv)
        if csv not in _NOTED:
            _NOTED.add(csv)
            print(f'sustech: NOTE {P["labels_csv"]} not found; using the only {target} under {root}: '
                  f'labels_csv={csv}, images={img_dir}')
        return csv, img_dir
    lines = ('  sustech:\n    images: <folder that holds 0001.jpg ... 1219.jpg>\n'
             '    labels_csv: <that folder>/drLabels.csv')
    if not found:
        msg = (f'SUSTech-SYSU label file not found: {P["labels_csv"]}, and no {target} under '
               f'{root if root else "(no dataset root)"}')
    else:
        msg = f'SUSTech-SYSU label file not found: {P["labels_csv"]}; several {target} under {root}: {found}'
    raise ValueError(f'{msg}. Edit these lines of configs/config.yaml (paths:):\n{lines}')


def _read_label_table(csv, min_cols):
    """Raw string table of a label file: first (encoding, separator) of utf-8-sig/gbk/latin-1 x , ; tab that
    yields >= min_cols non-empty columns. Raises ValueError listing every attempt."""
    tried = []
    for enc in ('utf-8-sig', 'gbk', 'latin-1'):
        for sep in (',', ';', '\t'):
            try:
                raw = pd.read_csv(csv, header=None, dtype=str, keep_default_na=False, skip_blank_lines=True,
                                  encoding=enc, sep=sep)
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                tried.append(f'{enc}/{sep!r}: {type(e).__name__}')
                continue
            raw = raw.loc[:, [c for c in raw.columns if not raw[c].astype(str).str.strip().eq('').all()]]
            raw.columns = range(raw.shape[1])
            if raw.shape[1] >= min_cols:
                return raw, enc, sep
            tried.append(f'{enc}/{sep!r}: {raw.shape[1]} columns')
    raise ValueError(f'{csv}: no encoding/separator gives >= {min_cols} columns; tried ' + '; '.join(tried))


def read_sustech_labels(cfg, verbose=True):
    """drLabels.csv of SUSTech-SYSU as a DataFrame with columns file, eye, grade (by position).

    The header names of the file are not relied on: the first row is treated as a header when its grade cell
    is not an integer. Columns: 0 = file name, 1 = eye (0 left, 1 right), cfg grade_column (default 2, ICDR).
    Sanity checks (ValueError with the header and the first rows): eye only 0/1; grade only 0-5 with >= 4
    distinct values. A WARNING is printed when the row count or the ICDR counts differ from the published ones.
    """
    P = cfg['paths']['sustech']
    csv, _ = sustech_paths(cfg)
    gcol = int(P.get('grade_column', 2))
    raw, enc, sep = _read_label_table(csv, max(5, gcol + 1))
    header = None
    if len(raw) and not _is_int(raw.iloc[0, gcol]):
        header = [str(h).strip() for h in raw.iloc[0].tolist()]
        raw = raw.iloc[1:].reset_index(drop=True)
    raw = raw[raw[0].astype(str).str.strip() != ''].reset_index(drop=True)
    names = header if header is not None else [f'col{i}' for i in range(raw.shape[1])]

    def _fail(what):
        raise ValueError(f'{csv} (encoding {enc}, separator {sep!r}): {what}. Header: {names}; first rows: '
                         f'{raw.head(3).values.tolist()}. Check the file or paths.sustech.grade_column.')

    if not raw[gcol].map(_is_int).all():
        bad = raw[~raw[gcol].map(_is_int)]
        _fail(f'non-integer grades in column {gcol} for {len(bad)} rows, first: {bad.iloc[0].tolist()}')
    if not raw[1].map(_is_int).all() or not raw[1].map(lambda v: int(float(v))).isin([0, 1]).all():
        _fail(f'eye column 1 is not only 0/1 (values {sorted(set(raw[1].astype(str)))[:10]})')
    d = pd.DataFrame({'file': raw[0].astype(str).str.strip(),
                      'eye': raw[1].map(lambda v: str(int(float(v)))),
                      'grade': raw[gcol].map(lambda v: int(float(v))).astype(int)})
    if not d['grade'].between(0, 5).all() or d['grade'].nunique() < 4:
        _fail(f'grade column {gcol} must hold only 0-5 with >= 4 distinct values, found '
              f'{d["grade"].value_counts().sort_index().to_dict()}')
    counts = {int(k): int(v) for k, v in d['grade'].value_counts().sort_index().items()}
    if verbose:
        print(f'sustech: {csv} (encoding {enc}, separator {sep!r}): {len(d)} rows, {raw.shape[1]} columns, header '
              f'{"found" if header is not None else "absent"}: {names}')
        print(f'sustech: using column {gcol} ({names[gcol] if gcol < len(names) else "?"}) as the grade; '
              f'grade counts {counts}; eye counts {d["eye"].value_counts().sort_index().to_dict()}')
        if len(d) != SUSTECH_PUBLISHED_N or (gcol == 2 and counts != SUSTECH_PUBLISHED_ICDR):
            print(f'sustech: WARNING {len(d)} rows / grade counts {counts} differ from the published '
                  f'{SUSTECH_PUBLISHED_N} images / ICDR counts {SUSTECH_PUBLISHED_ICDR} (Lin et al. 2020, Table 1)')
    return d


def _sustech_image_path(img_dir, fname):
    """Path of an image named in drLabels.csv ('0001.jpg', '0001', '1' ...): the file as written if it exists,
    else the stem (or the 4-digit zero-padded stem, the dataset's own naming) with .jpg/.JPG/.jpeg/.png.
    A file that does not exist keeps its expected path (make_external_splits then stops with the list)."""
    fname = os.path.basename(str(fname).strip())
    stem, ext = os.path.splitext(fname)
    stems = [stem] + ([stem.zfill(4)] if stem.isdigit() and len(stem) < 4 else [])
    cands = ([fname] if ext else []) + [st + e for st in stems for e in ('.jpg', '.JPG', '.jpeg', '.png')]
    for c in cands:
        p = os.path.join(img_dir, c)
        if os.path.isfile(p):
            return p
    return os.path.join(img_dir, fname if ext else stems[-1] + '.jpg')


def sustech_all(cfg, verbose=False):
    """(frame of every gradable image kept by the rules, info dict), sorted by id_code.

    Excludes the grades in paths.sustech.exclude_grades (default [5] = laser spots / scars)."""
    P = cfg['paths']['sustech']
    lab = read_sustech_labels(cfg, verbose=verbose)
    _, img_dir = sustech_paths(cfg)
    dup = sorted(lab.loc[lab['file'].duplicated(keep=False), 'file'].unique())
    all_paths = [_sustech_image_path(img_dir, f) for f in lab['file']]
    stems = pd.Series([os.path.splitext(os.path.basename(p))[0] for p in all_paths])
    dup_img = sorted(set(lab.loc[stems.duplicated(keep=False).to_numpy(), 'file']) - set(dup))
    if dup or dup_img:
        raise ValueError(f'SUSTech-SYSU label file lists images more than once: duplicated file names {dup[:20]}'
                         + (f'; different names for the same image file {dup_img[:20]}' if dup_img else ''))
    excl = [int(g) for g in (P.get('exclude_grades', [5]) or [])]
    keep_mask = ~lab['grade'].isin(excl).to_numpy()
    keep = lab[keep_mask].reset_index(drop=True)
    paths = [p for p, k in zip(all_paths, keep_mask) if k]
    ids = ['sustech_' + os.path.splitext(os.path.basename(p))[0] for p in paths]
    fr = _frame(ids, keep['grade'], paths, ids)
    order = np.argsort(fr['id_code'].to_numpy(), kind='stable')
    fr = fr.iloc[order].reset_index(drop=True)
    info = {'n_label_rows': int(len(lab)), 'excluded_grades': excl,
            'n_excluded_by_grade': int(lab['grade'].isin(excl).sum()),
            'grade_counts_all': {int(k): int(v) for k, v in lab['grade'].value_counts().sort_index().items()},
            'grade_column': int(P.get('grade_column', 2))}
    if verbose:
        print(f'sustech: {info["n_excluded_by_grade"]} images with grade in {excl} excluded, {len(fr)} kept')
    return fr, info


def _unseen_dev_mask(fr):
    """True for the DEV rows: fold 0 (test indices) of a 5-fold stratified split by grade, shuffle=True,
    random_state=42 (the Messidor-2 rule of src.data.splits.make_messidor_split).

    With one group per image (SUSTech-SYSU has no patient ids) StratifiedKFold is used: it is exactly the
    grouped split with singleton groups, and unlike StratifiedGroupKFold its fold assignment is identical across
    scikit-learn versions (StratifiedGroupKFold gave a different, less balanced DEV split on scikit-learn 1.6.1
    than on 1.9). Real multi-image groups still use StratifiedGroupKFold."""
    import warnings
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    singleton = fr['group'].nunique() == len(fr)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)      # tiny classes (e.g. 24 mild images) only warn
        if singleton:
            skf = StratifiedKFold(n_splits=UNSEEN_SPLIT_FOLDS, shuffle=True, random_state=UNSEEN_SPLIT_SEED)
            _, dev_idx = next(iter(skf.split(fr, fr['diagnosis'])))
        else:
            sgkf = StratifiedGroupKFold(n_splits=UNSEEN_SPLIT_FOLDS, shuffle=True, random_state=UNSEEN_SPLIT_SEED)
            _, dev_idx = next(iter(sgkf.split(fr, fr['diagnosis'], fr['group'])))
    mask = np.zeros(len(fr), dtype=bool)
    mask[dev_idx] = True
    return mask


def _sustech_raw(cfg, split):
    fr, _ = sustech_all(cfg)
    mask = _unseen_dev_mask(fr)
    return fr[mask if split == 'dev' else ~mask].reset_index(drop=True)


_RAW = {'messidor': _messidor_raw, 'ddr': _ddr_raw, 'deepdrid': _deepdrid_raw, 'idrid': _idrid_raw,
        'sustech': _sustech_raw}


def raw_frame(cfg, name, split):
    """Frame built directly from the dataset's own files (no duplicate exclusion)."""
    if split not in DATASET_SPLITS[name]:
        raise ValueError(f'{name} has no {split!r} split (available: {DATASET_SPLITS[name]})')
    return _RAW[name](cfg, split)


# ---------------------------------------------------------------------------
# Duplicate-based exclusion of evaluation images
# ---------------------------------------------------------------------------

def _stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def training_pool_ids(cfg, available):
    """Audit ids of every image that ANY run could train on: APTOS pool, labelled EyePACS, DDR/DeepDRiD train."""
    from src.data.splits import aptos_frames, eyepacs_frame
    pool = {}
    try:
        merged, _ = aptos_frames(cfg)
        pool['APTOS'] = {_stem(i) for i in merged['id_code']}
    except FileNotFoundError:
        pool['APTOS'] = set()
    try:
        pool['EyePACS'] = {_stem(i) for i in eyepacs_frame(cfg)['id_code']}
    except FileNotFoundError:
        pool['EyePACS'] = set()
    for name in ('ddr', 'deepdrid'):
        if name in available:
            pool[AUDIT_LABELS[name]] = set(raw_frame(cfg, name, 'train')['id_code'])
    return pool


def load_audit_pairs(extra_files=()):
    """All candidate duplicate pairs from the original and the external audit (empty frame if none ran).
    extra_files: further audit CSVs under AUDIT_DIR (e.g. duplicates_external_sustech.csv); default none."""
    frames = []
    for fname in ('duplicates.csv', 'duplicates_external.csv') + tuple(extra_files):
        p = os.path.join(AUDIT_DIR, fname)
        if os.path.isfile(p):
            frames.append(pd.read_csv(p, dtype=str))
    if not frames:
        return pd.DataFrame(columns=['dataset_a', 'id_a', 'dataset_b', 'id_b', 'hamming_distance'])
    d = pd.concat(frames, ignore_index=True)
    d['hamming_distance'] = pd.to_numeric(d['hamming_distance'], errors='coerce')
    return d


def find_exclusions(cfg, name, split, frame, pairs, pool, max_dist):
    """Rows of `frame` (an evaluation split of dataset `name`) that duplicate a training-pool image."""
    label = AUDIT_LABELS[name]
    ids = {_stem(i): i for i in frame['id_code']}
    out = []
    pairs = pairs[pairs['hamming_distance'] <= max_dist]
    for side, other in (('a', 'b'), ('b', 'a')):
        sub = pairs[pairs[f'dataset_{side}'] == label]
        for _, r in sub.iterrows():
            sid = _stem(r[f'id_{side}'])
            if sid not in ids:
                continue
            o_ds, o_id = r[f'dataset_{other}'], _stem(r[f'id_{other}'])
            if o_id in pool.get(o_ds, set()) and not (o_ds == label and o_id == sid):
                out.append({'dataset': name, 'split': split, 'id_code': ids[sid], 'matched_dataset': o_ds,
                            'matched_id': o_id, 'hamming_distance': int(r['hamming_distance'])})
    return pd.DataFrame(out, columns=['dataset', 'split', 'id_code', 'matched_dataset', 'matched_id',
                                      'hamming_distance'])


def available_datasets(cfg):
    """External datasets whose label files exist on this machine."""
    out = []
    for name in EXTERNAL_DATASETS:
        try:
            raw_frame(cfg, name, DATASET_SPLITS[name][-1])
            out.append(name)
        except (FileNotFoundError, KeyError):
            continue
    return out


def make_external_splits(cfg):
    """Freeze every evaluation / extra-source split to splits/external/*.csv (see module docstring).

    Raises if a dataset listed in cfg['external_sets'] or cfg['extra_sources'] is missing.
    Evaluation images that duplicate a training-pool image (pHash Hamming <= dedup_exclude_max in the
    audit CSVs) are removed and listed in splits/external/exclusions.csv.
    With --set only_sets=[...] (unseen sites) only make_unseen_splits runs: nothing existing is rewritten.
    """
    from src.utils.config import only_sets
    if only_sets(cfg):
        return make_unseen_splits(cfg, only_sets(cfg))
    wanted = set(cfg.get('external_sets') or []) | {s for s in (cfg.get('extra_sources') or []) if s != 'eyepacs'}
    available = available_datasets(cfg)
    missing = sorted(wanted - set(available))
    if missing:
        raise FileNotFoundError(
            f'make_external_splits: datasets listed in external_sets/extra_sources are missing on disk: {missing}. '
            f'Check cfg paths (configs/config.yaml -> paths) or remove them from external_sets.')
    max_dist = int(cfg.get('dedup_exclude_max', 4))
    pairs = load_audit_pairs()
    pool = training_pool_ids(cfg, available)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    manifest = {'dedup_exclude_max': max_dist,
                'audit_files': [f for f in ('duplicates.csv', 'duplicates_external.csv')
                                if os.path.isfile(os.path.join(AUDIT_DIR, f))],
                'splits': {}}
    excl_all = []
    for name in available:
        for split in DATASET_SPLITS[name]:
            fr = raw_frame(cfg, name, split)
            n_raw = len(fr)
            if split != 'train' and name not in UNFILTERED:
                ex = find_exclusions(cfg, name, split, fr, pairs, pool, max_dist)
                if len(ex):
                    excl_all.append(ex)
                    fr = fr[~fr['id_code'].isin(set(ex['id_code']))].reset_index(drop=True)
            missing_files = [p for p in fr['path'] if p and not os.path.isfile(p)]
            if missing_files:
                raise FileNotFoundError(f'{name}/{split}: {len(missing_files)} image files missing, '
                                        f'first: {missing_files[0]}')
            fr.to_csv(os.path.join(SPLIT_DIR, f'{name}_{split}.csv'), index=False)
            counts = fr['diagnosis'].value_counts().reindex(range(5), fill_value=0).astype(int).tolist()
            manifest['splits'][f'{name}_{split}'] = {'n_raw': n_raw, 'n': len(fr), 'class_counts': counts}
            share = (n_raw - len(fr)) / max(1, n_raw)
            msg = f'{name}_{split}: {len(fr)} images (removed as duplicates: {n_raw - len(fr)})'
            if share > 0.02:
                msg += '  <-- more than 2 % removed: review the pairs with tools/dup_review.py'
            print('make_external_splits:', msg)
    ex_df = pd.concat(excl_all, ignore_index=True) if excl_all else pd.DataFrame(
        columns=['dataset', 'split', 'id_code', 'matched_dataset', 'matched_id', 'hamming_distance'])
    ex_df.to_csv(os.path.join(SPLIT_DIR, 'exclusions.csv'), index=False)
    if not manifest['audit_files']:
        manifest['warning'] = 'no duplicate audit found: nothing was excluded (run dedup_audit / dedup_external first)'
        print('make_external_splits: WARNING no duplicate audit CSV found, no exclusions applied')
    _carry_forward_unseen(manifest, max_dist)
    with open(os.path.join(SPLIT_DIR, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    _append_split_summary({**manifest, 'splits': {k: v for k, v in manifest['splits'].items()
                                                  if split_set_name(k)[0] not in UNSEEN_DATASETS}})
    return manifest


def _carry_forward_unseen(manifest, max_dist):
    """Keep the unseen sites' entries (added_sets and their <d>_<split> split entries) of the manifest.json
    being replaced: their split files are not rewritten by the default make_external_splits."""
    p = os.path.join(SPLIT_DIR, 'manifest.json')
    if not os.path.isfile(p):
        return
    try:
        old = json.load(open(p))
    except ValueError:
        return
    added = old.get('added_sets') or {}
    if not added:
        return
    for name in added:
        for k, v in old.get('splits', {}).items():
            if split_set_name(k)[0] == name:
                manifest['splits'][k] = v
        if int(added[name].get('dedup_exclude_max', max_dist)) != max_dist:
            print(f'make_external_splits: WARNING {name} was frozen with dedup_exclude_max='
                  f'{added[name].get("dedup_exclude_max")}, now {max_dist}: re-freeze it on purpose if needed')
    manifest['added_sets'] = added
    print(f'make_external_splits: kept the manifest entries of the unseen sites {sorted(added)}')


def _append_split_summary(manifest):
    """Add the external split counts to results/phase0_protocol/splits_summary.csv (rows replaced, not duplicated)."""
    out = os.path.join('results', 'phase0_protocol', 'splits_summary.csv')
    # Messidor rows written by make_splits are kept; only the new datasets are added / refreshed.
    rows = [{'split': k, 'class': c, 'count': n}
            for k, v in manifest['splits'].items() if not k.startswith(UNFILTERED)
            for c, n in enumerate(v['class_counts'])]
    new = pd.DataFrame(rows)
    if os.path.isfile(out):
        old = pd.read_csv(out)
        old = old[~old['split'].isin(new['split'].unique())]
        new = pd.concat([old, new], ignore_index=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new.to_csv(out, index=False)


def _crossing_pairs(pairs, label, split_ids):
    """Within-site candidate pairs (both images of `label`) with one image in DEV and the other in TEST."""
    w = pairs[(pairs['dataset_a'] == label) & (pairs['dataset_b'] == label)]
    dev, test = split_ids.get('dev', set()), split_ids.get('test', set())
    a, b = w['id_a'].astype(str).map(_stem), w['id_b'].astype(str).map(_stem)
    return int((((a.isin(dev)) & (b.isin(test))) | ((a.isin(test)) & (b.isin(dev)))).sum())


def unseen_audit_file(name):
    """Audit CSV (under AUDIT_DIR) of the pairs that involve unseen dataset `name`."""
    return f'duplicates_external_{name}.csv'


def _csv_text(df):
    return df.to_csv(index=False)


def _atomic_write_text(path, text):
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w', newline='') as f:
        f.write(text)
    os.replace(tmp, path)


def make_unseen_splits(cfg, names):
    """Freeze the DEV / TEST split files of unseen sites (src.utils.config.UNSEEN_DATASETS) WITHOUT touching
    anything that exists: the split files of the other datasets, exclusions.csv and
    results/phase0_protocol/splits_summary.csv are not opened for writing; manifest.json keeps every existing
    entry and gains "<d>_dev", "<d>_test" in "splits" and "added_sets"[<d>].

    Needs (fails loudly otherwise): splits/external/manifest.json (make_external_splits ran before),
    results/phase0_protocol/audit/duplicates_external_<d>.csv (dedup_external --set only_sets=[<d>]), the label
    file and every image of <d>. Writes splits/external/<d>_dev.csv, <d>_test.csv, exclusions_<d>.csv,
    summary_<d>.csv. Re-running with identical inputs changes nothing; if a frozen file would change, it stops
    (delete the files of <d> by hand to re-freeze on purpose).
    """
    names = list(names)
    bad = [n for n in names if n not in UNSEEN_DATASETS]
    if bad:
        raise ValueError(f'make_unseen_splits: {bad} are not unseen datasets {UNSEEN_DATASETS}')
    man_path = os.path.join(SPLIT_DIR, 'manifest.json')
    if not os.path.isfile(man_path):
        raise FileNotFoundError(f'{man_path} not found: freeze the existing external splits first '
                                f'(python main.py --mode make_external_splits), then add the unseen sites')
    with open(man_path) as f:
        man_text = f.read()
    manifest = json.loads(man_text)
    max_dist = int(cfg.get('dedup_exclude_max', 4))
    if int(manifest.get('dedup_exclude_max', max_dist)) != max_dist:
        raise ValueError(f'dedup_exclude_max={max_dist} differs from the value of the frozen splits '
                         f'({manifest["dedup_exclude_max"]}, splits/external/manifest.json): use the same threshold')
    pool = training_pool_ids(cfg, available_datasets(cfg))
    print('make_external_splits (only_sets): training pool ' +
          ', '.join(f'{k}={len(v)}' for k, v in pool.items()))
    plan = {}        # path -> text to write
    new_entries, added = {}, {}
    for name in names:
        audit = unseen_audit_file(name)
        if not os.path.isfile(os.path.join(AUDIT_DIR, audit)):
            raise FileNotFoundError(f'{os.path.join(AUDIT_DIR, audit)} not found: run python main.py --mode '
                                    f'dedup_external --set only_sets=[{name}] first')
        pairs = load_audit_pairs(extra_files=(audit,))
        _, info = sustech_all(cfg, verbose=True) if name == 'sustech' else (None, {})
        label = AUDIT_LABELS[name]
        p_n = pairs[(pairs['hamming_distance'] <= max_dist) &
                    ((pairs['dataset_a'] == label) | (pairs['dataset_b'] == label))]
        other = np.where(p_n['dataset_a'] == label, p_n['dataset_b'], p_n['dataset_a'])
        excl_all, counts_out, split_ids = [], {}, {}
        for split in DATASET_SPLITS[name]:
            fr = raw_frame(cfg, name, split)
            n_raw = len(fr)
            ex = find_exclusions(cfg, name, split, fr, pairs, pool, max_dist)
            if len(ex):
                excl_all.append(ex)
                fr = fr[~fr['id_code'].isin(set(ex['id_code']))].reset_index(drop=True)
            missing_files = [p for p in fr['path'] if not (p and os.path.isfile(p))]
            if missing_files:
                raise FileNotFoundError(f'{name}/{split}: {len(missing_files)} image files missing, '
                                        f'first: {missing_files[0]}')
            split_ids[split] = set(fr['id_code'])
            plan[os.path.join(SPLIT_DIR, f'{name}_{split}.csv')] = _csv_text(fr)
            counts = fr['diagnosis'].value_counts().reindex(range(5), fill_value=0).astype(int).tolist()
            new_entries[f'{name}_{split}'] = {'n_raw': n_raw, 'n': len(fr), 'class_counts': counts}
            counts_out[split] = counts
            print(f'make_external_splits (only_sets): {name}_{split}: {len(fr)} images '
                  f'(removed as duplicates of training images: {n_raw - len(fr)}), grades {counts}')
        ex_df = pd.concat(excl_all, ignore_index=True) if excl_all else pd.DataFrame(
            columns=['dataset', 'split', 'id_code', 'matched_dataset', 'matched_id', 'hamming_distance'])
        plan[os.path.join(SPLIT_DIR, f'exclusions_{name}.csv')] = _csv_text(ex_df)
        plan[os.path.join(SPLIT_DIR, f'summary_{name}.csv')] = _csv_text(pd.DataFrame(
            [{'split': f'{name}_{sp}', 'class': c, 'count': n} for sp, cc in counts_out.items()
             for c, n in enumerate(cc)]))
        pair_counts = {str(k): int(v) for k, v in pd.Series(other).value_counts().sort_index().items()}
        added[name] = {
            'rule': ('grade column {gc} of the label file; grades {eg} excluded; group = image; DEV = fold 0 of '
                     'StratifiedKFold({k}, shuffle=True, random_state={s}) by grade (one group per image) on the id-sorted frame, '
                     'before duplicate exclusion; training-pool duplicates (Hamming <= {d}) removed from DEV and '
                     'TEST').format(gc=info.get('grade_column', ''), eg=info.get('excluded_grades', ''),
                                    k=UNSEEN_SPLIT_FOLDS, s=UNSEEN_SPLIT_SEED, d=max_dist),
            'audit_file': audit, 'dedup_exclude_max': max_dist,
            'n_label_rows': info.get('n_label_rows'), 'n_excluded_by_grade': info.get('n_excluded_by_grade'),
            'grade_counts_label_file': {str(k): v for k, v in info.get('grade_counts_all', {}).items()},
            'n_excluded_duplicates': int(len(ex_df)),
            'candidate_pairs_le_max_by_other_dataset': pair_counts,
            'within_site_pairs_le_max': int(pair_counts.get(label, 0)),
            'within_site_pairs_le_max_crossing_dev_test': _crossing_pairs(p_n, label, split_ids),
        }
        print(f'make_external_splits (only_sets): {name}: candidate pairs with Hamming <= {max_dist} by other '
              f'dataset {pair_counts} (only training-pool images are excluded, as for DDR / DeepDRiD / IDRiD)')

    # manifest: existing entries are kept as they are; the new ones must be absent or identical
    man_new = json.loads(man_text)
    for k, v in new_entries.items():
        if k in man_new['splits'] and man_new['splits'][k] != v:
            raise RuntimeError(f'manifest.json already has a different entry {k}: {man_new["splits"][k]} vs {v}. '
                               f'The frozen split of this site would change; stop (delete its files to re-freeze).')
        man_new['splits'][k] = v
    for k, v in added.items():
        old = man_new.get('added_sets', {}).get(k)
        if old is not None and old != v:
            raise RuntimeError(f'manifest.json added_sets[{k}] differs from the recomputed one; stop')
        man_new.setdefault('added_sets', {})[k] = v
    changed = []
    for path, text in plan.items():
        if os.path.isfile(path):
            with open(path, newline='') as f:
                cur = f.read()
            if cur != text:
                raise RuntimeError(f'{path} exists with different content: the frozen split would change. '
                                   f'Nothing was written. Delete the files of this site by hand to re-freeze.')
        else:
            changed.append(path)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    for path in changed:
        _atomic_write_text(path, plan[path])
    man_out = json.dumps(man_new, indent=2)
    if man_out != man_text:
        _atomic_write_text(man_path, man_out)
        changed.append(man_path)
    print('make_external_splits (only_sets): ' + (f'written {changed}' if changed else
                                                 'every file already frozen with identical content; nothing written'))
    return {'splits': new_entries, 'added_sets': added, 'written': changed}


# ---------------------------------------------------------------------------
# Frozen frames used by training and evaluation
# ---------------------------------------------------------------------------

def external_frame(cfg, name, split):
    """Frozen split of an external dataset (raises with instructions when make_external_splits has not run)."""
    p = os.path.join(SPLIT_DIR, f'{name}_{split}.csv')
    if not os.path.isfile(p) and name in UNSEEN_DATASETS:
        raise FileNotFoundError(
            f'{p} not found. {name} is an unseen site: run, in this order,\n'
            f"  python main.py --mode dedup_external --set 'only_sets=[{name}]'\n"
            f"  python main.py --mode make_external_splits --set 'only_sets=[{name}]'")
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f'{p} not found. Run: python main.py --mode make_external_splits  (after the duplicate audit).')
    d = pd.read_csv(p, dtype={'id_code': str, 'path': str, 'group': str}, keep_default_na=False)
    d['diagnosis'] = d['diagnosis'].astype(int)
    return d


def eval_set_names(cfg):
    """Ordered evaluation sets of an experiment: APTOS test, then dev/test of every external dataset."""
    names = ['aptos_test']
    for d in (cfg.get('external_sets') or []):
        for s in ('dev', 'test'):
            names.append(f'{d}_{s}')
    return names


def split_set_name(set_name):
    """'ddr_test' -> ('ddr', 'test'); 'aptos_test' -> ('aptos', 'test')."""
    ds, split = set_name.rsplit('_', 1)
    return ds, split


def eval_frame(cfg, set_name):
    """(frame, image_dirs, domain_id) for an evaluation set name."""
    from src.data.splits import test_frame
    if set_name == 'aptos_test':
        d = test_frame(cfg)
        return d, [cfg['paths']['aptos']['test_images']], DOMAIN_IDS['aptos']
    ds, split = split_set_name(set_name)
    d = external_frame(cfg, ds, split)
    dirs = [cfg['paths']['messidor']['images']] if ds == 'messidor' else []
    return d, dirs, DOMAIN_IDS[ds]


def source_frame(cfg, name):
    """Training frame of an extra source: EyePACS labelled images or the frozen DDR / DeepDRiD train split."""
    if name == 'eyepacs':
        from src.data.splits import eyepacs_frame
        return eyepacs_frame(cfg), [cfg['paths']['eyepacs']['images']]
    return external_frame(cfg, name, 'train'), []


def check_eval_inputs(cfg, set_names=None):
    """Fail fast (before any training) when an evaluation or source split is missing.
    set_names: check only these evaluation sets (and no source split); default every set of the experiment."""
    problems = []
    for s in (eval_set_names(cfg) if set_names is None else set_names):
        try:
            d, dirs, _ = eval_frame(cfg, s)
            if len(d) == 0:
                problems.append(f'{s}: empty split')
                continue
            first = d.iloc[0]
            path = str(first.get('path', '') or '')
            if path:
                if not os.path.isfile(path):
                    problems.append(f'{s}: image missing {path}')
            elif not any(glob.glob(os.path.join(dd, str(first['id_code']) + '*')) for dd in dirs):
                problems.append(f'{s}: image {first["id_code"]} not found in {dirs}')
        except FileNotFoundError as e:
            problems.append(f'{s}: {e}')
    for s in ((cfg.get('extra_sources') or []) if set_names is None else []):
        if s == 'eyepacs':
            continue
        try:
            external_frame(cfg, s, 'train')
        except FileNotFoundError as e:
            problems.append(f'{s}_train: {e}')
    if problems:
        raise FileNotFoundError('Evaluation inputs missing:\n  ' + '\n  '.join(problems))
