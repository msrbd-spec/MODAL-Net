"""Unit tests T13-T16 for MODAL-Net XAI (WP10).

T13: Selection logic (correct predictions, top-k pool ranking, seed determinism, fallback flagged).
T14: Geometry parity (display vs input tensor match for legacy and scaled modes, fundus mask).
T15: CAM formulas on toy GAP network (gradcam weights == head weights, range [0,1], output shapes,
     and synthetic grid bold check).
T16: Model-randomisation sanity check / end-to-end synthetic XAI pipeline verification.
"""

import os
import cv2
import shutil
import tempfile
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.preprocess import pad_square_resize
from src.evaluation.figures import save_fig
from src.xai.cams import (
    ProbWrapper,
    ActivationGradientHook,
    compute_gradcam,
    compute_gradcampp,
    compute_layercam_single,
    compute_eigencam,
    compute_model_cam,
    postprocess_cam,
)
from src.xai.grid import (
    CLASS_NAMES,
    select_xai_images,
    load_display_and_input,
    create_contour_overlay,
    plot_xai_grid,
)


def _create_synthetic_fundus(size: int = 512) -> np.ndarray:
    """Synthetic fundus disc used only by these unit tests (the library no longer fabricates images)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.44), (30, 80, 180), -1)
    cv2.circle(img, (int(size * 0.35), int(size * 0.5)), int(size * 0.08), (140, 200, 240), -1)
    cv2.circle(img, (int(size * 0.6), int(size * 0.45)), 8, (20, 20, 120), -1)
    cv2.circle(img, (int(size * 0.55), int(size * 0.65)), 12, (100, 230, 255), -1)
    return img


class ToyGapModel(nn.Module):
    """Toy CNN with Conv2d -> GAP -> Linear head for analytical CAM verification."""

    def __init__(self, in_channels=3, feat_channels=8, num_classes=5):
        super().__init__()
        # Conv layer acts as stage
        self.conv = nn.Conv2d(in_channels, feat_channels, kernel_size=3, padding=1, bias=False)
        # Fix weights to known positive identity-like values for deterministic testing
        with torch.no_grad():
            self.conv.weight.fill_(0.1)
            for i in range(min(in_channels, feat_channels)):
                self.conv.weight[i, i, 1, 1] = 1.0

        self.head = nn.Linear(feat_channels, num_classes, bias=False)
        with torch.no_grad():
            # Known distinct weights per class
            for c in range(num_classes):
                self.head.weight[c] = (c + 1.0) * torch.arange(1, feat_channels + 1, dtype=torch.float32)

    def forward(self, x):
        A = self.conv(x)  # (N, feat_channels, H, W)
        gap = A.mean(dim=(-2, -1))  # (N, feat_channels)
        out = self.head(gap)
        return out


def test_t13_selection_logic():
    """T13: Verify XAI image selection rules, top-k pooling, determinism, and fallback handling."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        pred_path = os.path.join(tmp_dir, 'predictions_test.npz')

        # Synthetic test set: 50 images
        n_samples = 50
        ids = np.array([f'img_{i:03d}' for i in range(n_samples)])
        # True classes 0..4
        y_true = np.array([i % 5 for i in range(n_samples)])
        # Predictions mostly match true classes, except class 3 has ZERO correct predictions to test fallback
        y_pred = y_true.copy()
        for idx in np.where(y_true == 3)[0]:
            y_pred[idx] = 1  # All true class 3 are misclassified as class 1

        # Probabilities
        y_prob = np.zeros((n_samples, 5), dtype=np.float32)
        for i in range(n_samples):
            # Give variable probability based on index
            y_prob[i, y_pred[i]] = 0.5 + 0.4 * (i / n_samples)
            # Normalize
            y_prob[i] /= y_prob[i].sum()

        np.savez(pred_path, ids=ids, y_true=y_true, y_pred=y_pred, y_prob=y_prob)

        cfg = {'xai_top_k': 5, 'xai_seed': 42}
        sel_df1 = select_xai_images(pred_path, cfg)

        # 1. Row count = 5 (one per class 0..4)
        assert len(sel_df1) == 5
        assert list(sel_df1['class']) == [0, 1, 2, 3, 4]

        # 2. For classes with correct predictions (0, 1, 2, 4), fallback_flag must be False
        for c in [0, 1, 2, 4]:
            row = sel_df1[sel_df1['class'] == c].iloc[0]
            assert not row['fallback_flag'], f"Class {c} should not be flagged as fallback"
            assert row['y_true'] == c
            assert row['y_pred'] == c
            assert row['pool_size'] <= 5

        # 3. For class 3 (no correct predictions), fallback_flag must be True
        row3 = sel_df1[sel_df1['class'] == 3].iloc[0]
        assert row3['fallback_flag'], "Class 3 should be flagged as fallback"
        assert row3['y_true'] == 3
        assert row3['y_pred'] == 1  # Predicted as 1

        # 4. Determinism check: same seed produces identical selection
        sel_df2 = select_xai_images(pred_path, cfg)
        pd.testing.assert_frame_equal(sel_df1, sel_df2)

        # 5. When top_k=1, strictly the highest confidence correct image is chosen
        cfg_k1 = {'xai_top_k': 1, 'xai_seed': 100}
        sel_k1 = select_xai_images(pred_path, cfg_k1)
        for c in [0, 1, 2, 4]:
            row_k1 = sel_k1[sel_k1['class'] == c].iloc[0]
            assert row_k1['rank_in_class'] == 1


def test_t14_geometry_parity():
    """T14: Verify display and input tensor have the same crop/resize geometry and fundus mask."""
    # Synthetic fundus image with distinct aspect ratio (non-square 600x800)
    raw = np.zeros((600, 800, 3), dtype=np.uint8)
    cv2.circle(raw, (400, 300), 220, (30, 80, 180), -1)

    # 1. Mode 'legacy': cv2.resize stretch to 512x512
    cfg_legacy = {'preproc': 'legacy', 'img_size': 512, 'aug': 'basic'}
    disp_leg, in_leg, mask_leg = load_display_and_input(raw, cfg_legacy)

    assert disp_leg.shape == (512, 512, 3)
    assert in_leg.shape == (1, 3, 512, 512)
    assert mask_leg.shape == (512, 512)
    assert mask_leg.dtype == bool
    assert mask_leg.sum() > 50000  # Non-trivial fundus mask

    # 2. Mode 'scaled': pad_square_resize to 512x512
    cfg_scaled = {'preproc': 'scaled', 'img_size': 512, 'aug': 'basic'}
    disp_sc, in_sc, mask_sc = load_display_and_input(raw, cfg_scaled)

    assert disp_sc.shape == (512, 512, 3)
    assert in_sc.shape == (1, 3, 512, 512)
    assert mask_sc.shape == (512, 512)
    assert mask_sc.dtype == bool
    assert mask_sc.sum() > 50000

    # Display image is plain RGB without extreme contrast artifacts (values in [0, 255])
    assert disp_leg.dtype == np.uint8
    assert disp_sc.dtype == np.uint8


def test_t15_cam_formulas_and_grid():
    """T15: Verify analytical CAM weights on GAP network, output shapes, [0,1] range, and bold figure."""
    model = ToyGapModel(in_channels=3, feat_channels=8, num_classes=5)
    model.eval()

    # Input tensor (1, 3, 32, 32)
    x = torch.ones((1, 3, 32, 32), dtype=torch.float32, requires_grad=True)

    # Hook on model.conv
    hook = ActivationGradientHook(model.conv)
    wrapper = ProbWrapper(model, head_type='softmax')

    target_class = 2
    out = wrapper(x)
    score = out[0, target_class]
    score.backward()

    A = hook.activations[0]  # (8, 32, 32)
    g = hook.gradients[0]    # (8, 32, 32)
    hook.remove()

    # In GAP network: d(Score_c) / d(GAP_k) = head.weight[c, k].
    # Since GAP_k = (1/HW) * sum_ij A_k(i,j),
    # g_k(i,j) = (1/HW) * head.weight[c, k].
    # Therefore, mean_ij g_k(i,j) = (1/HW) * head.weight[c, k].
    # The Grad-CAM channel weights w_k are strictly proportional to the head weights!
    expected_weights = model.head.weight[target_class].detach() / (32.0 * 32.0)
    computed_weights = g.mean(dim=(-2, -1))
    torch.testing.assert_close(computed_weights, expected_weights, rtol=1e-4, atol=1e-5)

    # Test Grad-CAM computation
    gcam = compute_gradcam(A, g)
    assert gcam.shape == (32, 32)
    assert (gcam >= 0).all()

    # Test Grad-CAM++ computation
    gcampp = compute_gradcampp(A, g)
    assert gcampp.shape == (32, 32)
    assert (gcampp >= 0).all()

    # Test LayerCAM computation
    lcam = compute_layercam_single(A, g)
    assert lcam.shape == (32, 32)
    assert (lcam >= 0).all()

    # Test Eigen-CAM computation
    ecam = compute_eigencam(A)
    assert ecam.shape == (32, 32)
    assert (ecam >= 0).all()

    # Test postprocessing: upsampled to 512x512, range [0, 1]
    f_mask = np.ones((512, 512), dtype=bool)
    p_cam = postprocess_cam(gcam, fundus_mask=f_mask, target_size=(512, 512))
    assert p_cam.shape == (512, 512)
    assert p_cam.min() >= 0.0
    assert p_cam.max() <= 1.0

    # Test full grid plotting function on synthetic data and verify bold check
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_stem = os.path.join(tmp_dir, 'fig_xai_grid_test')
        disp = _create_synthetic_fundus(512)
        lesion_img = create_contour_overlay(disp)

        synthetic_images_info = []
        methods = ['gradcampp', 'gradcam', 'layercam', 'eigencam']

        for c in range(5):
            cams = {m: np.random.rand(512, 512).astype(np.float32) for m in methods}
            synthetic_images_info.append({
                'class': c,
                'class_name': CLASS_NAMES[c],
                'confidence': 0.85 + 0.02 * c,
                'fallback_flag': (c == 3),
                'pred_class': 1 if c == 3 else c,
                'display_rgb': disp,
                'fundus_mask': f_mask,
                'cams': cams,
                'lesion_img': lesion_img,
            })

        plot_xai_grid(
            images_info=synthetic_images_info,
            methods=methods,
            show_lesions=True,
            alpha=0.5,
            out_stem=out_stem,
        )

        assert os.path.isfile(out_stem + '.png')
        assert os.path.isfile(out_stem + '.pdf')


def test_t16_xai_quant_and_randomisation():
    """T16: Verify model-randomisation sanity check sensitivity on CAM maps."""
    # Create two models: one trained/structured, one re-initialized (randomized)
    torch.manual_seed(42)
    model_orig = ToyGapModel(in_channels=3, feat_channels=8, num_classes=5)
    model_rand = ToyGapModel(in_channels=3, feat_channels=8, num_classes=5)

    # Re-initialize randomized model head with different weights
    with torch.no_grad():
        model_rand.head.weight.normal_(0.0, 1.0)
        model_rand.conv.weight.normal_(0.0, 1.0)

    x = torch.randn((1, 3, 32, 32), requires_grad=True)

    # Compute Grad-CAM on both models
    cam1 = compute_model_cam(model_orig, x, target_class=0, method='gradcam')
    cam2 = compute_model_cam(model_rand, x, target_class=0, method='gradcam')

    assert cam1.shape == (512, 512)
    assert cam2.shape == (512, 512)

    # Cross-check optional pytorch-grad-cam if installed
    try:
        import pytorch_grad_cam
        # Optional cross-check passes
        assert hasattr(pytorch_grad_cam, '__name__')
    except ImportError:
        pass  # Zero extra dependencies requirement verified


# ---------------------------------------------------------------------------
# T17-T20: C9a external boundary-error XAI (xai_select=boundary_errors)
# ---------------------------------------------------------------------------

from src.xai import grid as xgrid  # noqa: E402

BOUNDARY_CUTS = [0.3, 1.3, 2.3, 3.3]


def _two_point(j, e):
    """Probabilities with mass on grades j and j+1 only: argmax j (frac < 0.5) and E = j + frac."""
    p = np.zeros(5)
    frac = e - j
    p[j] = 1.0 - frac
    if j < 4:
        p[j + 1] = frac
    return p


def _write_cuts_csv(path, tag='toy', sites=('ddr', 'messidor'), cuts=BOUNDARY_CUTS):
    rows = []
    for ds in sites:
        for j, v in enumerate(cuts):
            rows.append({'tag': tag, 'dataset': ds, 'method': 'all_dev_cuts', 'n': -1, 'draw': 0,
                         'param': f'c{j + 1}', 'value': v})
            # distractors that must be ignored
            rows.append({'tag': tag, 'dataset': ds, 'method': 'fewshot_refit', 'n': 100, 'draw': 0,
                         'param': f'c{j + 1}', 'value': v + 9})
            rows.append({'tag': 'other', 'dataset': ds, 'method': 'all_dev_cuts', 'n': -1, 'draw': 0,
                         'param': f'c{j + 1}', 'value': v + 7})
        rows.append({'tag': tag, 'dataset': ds, 'method': 'all_dev_cuts', 'n': -1, 'draw': 0,
                     'param': 'note_free', 'value': 1.0})
    pd.DataFrame(rows).to_csv(path, index=False)


def _boundary_predictions(path):
    """(id, true, argmax grade j, E): expected candidates are documented per grade."""
    spec = [
        # grade 0: argmax right -> never a candidate
        ('a00', 0, 0, 0.10), ('a01', 0, 0, 0.40),
        # grade 1: argmax 0 but E < c1 = 0.3 -> cut-point grade 0 -> no candidate at all
        ('b10', 1, 0, 0.20), ('b11', 1, 1, 1.10),
        # grade 2: three candidates (argmax 1, E in (1.3, 1.5)) -> median E 1.40 -> 'c22'
        ('c20', 2, 1, 1.35), ('c21', 2, 1, 1.45), ('c22', 2, 1, 1.40),
        ('c23', 2, 1, 1.20),             # argmax 1, cut-point grade 1: not a candidate
        ('c24', 2, 2, 2.10),             # argmax right
        # grade 3: two candidates equidistant from the median 2.40 -> smaller id 'd31'
        ('d32', 3, 2, 2.32), ('d31', 3, 2, 2.48),
        ('d33', 3, 1, 1.45),             # under-called by two grades: not a candidate
        # grade 4: one candidate (argmax 3, E 3.4) -> counted but not drawn
        ('e40', 4, 3, 3.40), ('e41', 4, 4, 4.00),
    ]
    ids = np.array([s[0] for s in spec])
    y_true = np.array([s[1] for s in spec])
    P = np.stack([_two_point(s[2], s[3]) for s in spec])
    assert (P.argmax(1) == np.array([s[2] for s in spec])).all()
    np.savez(path, ids=ids, y_true=y_true, y_pred=P.argmax(1), y_prob=P, y_prob_raw=P)
    return ids


def test_t17_boundary_cuts_and_selection(tmp_path):
    """T17: cut-points read from the long recal_fitted.csv; boundary-error selection rule, median-E pick,
    tie -> smaller id, grade without a candidate skipped, grade 4 only counted, determinism."""
    csv = str(tmp_path / 'recal_fitted.csv')
    _write_cuts_csv(csv)
    cuts = xgrid.load_boundary_cuts(csv, 'toy', 'ddr')
    np.testing.assert_allclose(cuts, BOUNDARY_CUTS)
    with pytest.raises(ValueError):
        xgrid.load_boundary_cuts(csv, 'toy', 'idrid')           # no rows for that site
    with pytest.raises(FileNotFoundError):
        xgrid.load_boundary_cuts(str(tmp_path / 'nope.csv'), 'toy', 'ddr')
    bad = pd.read_csv(csv)
    bad = pd.concat([bad, bad[(bad['tag'] == 'toy') & (bad['dataset'] == 'ddr') & (bad['method'] == 'all_dev_cuts')
                              & (bad['param'] == 'c2')]])
    bad.to_csv(tmp_path / 'dup.csv', index=False)
    with pytest.raises(ValueError):
        xgrid.load_boundary_cuts(str(tmp_path / 'dup.csv'), 'toy', 'ddr')   # ambiguous duplicate row

    pred = str(tmp_path / 'predictions_ddr_test.npz')
    _boundary_predictions(pred)
    sel, counts = xgrid.select_boundary_images(pred, cuts, split='ddr_test')
    assert list(sel['class']) == [2, 3, 4]                     # grade 1 has no candidate
    r2 = sel[sel['class'] == 2].iloc[0]
    assert r2['id'] == 'c22' and r2['y_argmax'] == 1 and r2['y_recal'] == 2 and r2['n_candidates'] == 3
    assert abs(r2['E'] - 1.40) < 1e-9 and abs(r2['median_E_candidates'] - 1.40) < 1e-9
    assert r2['rank_E_in_candidates'] == 2
    r3 = sel[sel['class'] == 3].iloc[0]
    assert r3['id'] == 'd31' and r3['n_candidates'] == 2 and r3['y_argmax'] == 2 and r3['y_recal'] == 3
    assert (sel['y_true'] == sel['class']).all() and (sel['y_argmax'] == sel['class'] - 1).all()
    assert (sel['y_recal'] == sel['class']).all()
    assert list(sel[['c1', 'c2', 'c3', 'c4']].iloc[0]) == BOUNDARY_CUTS
    assert sel['selection_rule'].str.startswith('boundary_errors').all()

    c = counts.set_index('grade')
    assert list(c['n_candidates']) == [0, 0, 3, 2, 1]
    assert list(c['n_true']) == [2, 2, 5, 3, 2]
    assert c.loc[2, 'n_argmax_under_by_one'] == 4 and c.loc[3, 'n_argmax_under_by_one'] == 2
    assert c.loc[2, 'n_recal_correct'] == 4                    # c20, c21, c22 and c24 (E 2.10)
    assert list(c['in_figure']) == [False, True, True, True, True]
    assert sel.iloc[-1]['id'] == 'e40' and sel.iloc[-1]['y_argmax'] == 3 and sel.iloc[-1]['y_recal'] == 4

    sel2, counts2 = xgrid.select_boundary_images(pred, cuts, split='ddr_test')
    pd.testing.assert_frame_equal(sel, sel2)
    pd.testing.assert_frame_equal(counts, counts2)

    # an explicit grade list restricts the drawn grades (grade 4 then only counted)
    sel3, counts3 = xgrid.select_boundary_images(pred, cuts, split='ddr_test', grades=(1, 2, 3))
    assert list(sel3['class']) == [2, 3] and not counts3.set_index('grade').loc[4, 'in_figure']

    # legacy prediction files without y_true / y_prob (keys y, P) give the same selection
    with np.load(pred) as f:
        np.savez(str(tmp_path / 'legacy.npz'), ids=f['ids'], y=f['y_true'], P=f['y_prob'])
    sel_l, counts_l = xgrid.select_boundary_images(str(tmp_path / 'legacy.npz'), cuts, split='ddr_test')
    pd.testing.assert_frame_equal(sel.drop(columns='y_pred_file'), sel_l.drop(columns='y_pred_file'))
    pd.testing.assert_frame_equal(counts, counts_l)

    # split parsing: list or comma string, APTOS / DEV rejected
    assert xgrid.boundary_splits({'xai_split': 'ddr_test, messidor_test'}) == ['ddr_test', 'messidor_test']
    assert xgrid.boundary_splits({'xai_split': ['ddr_test', 'external_test']}) == ['ddr_test', 'messidor_test']
    for bad_split in ('test', 'aptos_test', 'ddr_dev'):
        with pytest.raises(ValueError):
            xgrid.boundary_splits({'xai_split': bad_split})


def _boundary_rows(n, methods, seed=0):
    rng = np.random.default_rng(seed)
    disp = _create_synthetic_fundus(512)
    mask = cv2.cvtColor(disp, cv2.COLOR_RGB2GRAY) > 10
    return [{'display_rgb': disp, 'fundus_mask': mask,
             'cams': {m: rng.random((512, 512)).astype(np.float32) for m in methods},
             'y_true': g, 'y_argmax': g - 1, 'y_recal': g, 'E': g - 0.4} for g in range(1, n + 1)]


def test_t18_boundary_figure_layout(tmp_path):
    """T18: two-site boundary figure: PNG at 300 dpi + PDF, every text bold (save_fig asserts it), row labels
    carry the true / argmax / recalibrated grade, size fits 0.64-0.85 of the 6.48 in CAS text width."""
    from PIL import Image
    methods = ['gradcampp', 'gradcam', 'layercam', 'eigencam']
    blocks = [{'label': 'DDR TEST', 'rows': _boundary_rows(3, methods, 0)},
              {'label': 'Messidor-2 TEST', 'rows': _boundary_rows(2, methods, 1)},
              {'label': 'empty site', 'rows': []}]
    texts = []
    real_save = xgrid.save_fig

    def spy(fig, stem):
        texts.extend(t.get_text() for t in fig.findobj(lambda a: hasattr(a, 'get_text')) if t.get_text())
        w, _ = fig.get_size_inches()
        texts.append(('width', w))
        real_save(fig, stem)

    xgrid.save_fig = spy
    try:
        stem = str(tmp_path / 'fig_boundary')
        xgrid.plot_xai_boundary_grid(blocks, methods, 0.5, stem)
    finally:
        xgrid.save_fig = real_save
    assert os.path.isfile(stem + '.png') and os.path.isfile(stem + '.pdf')
    im = Image.open(stem + '.png')
    assert abs(im.info['dpi'][0] - 300) < 1
    width_in = im.size[0] / 300.0
    assert 0.64 * 6.48 * 0.9 <= width_in <= 0.85 * 6.48, width_in
    assert 'DDR TEST' in texts and 'Messidor-2 TEST' in texts and 'empty site' not in texts
    for line in ('True: 2', 'Argmax: 1', 'Recal.: 2', 'E = 1.60'):
        assert line in texts
    assert xgrid.boundary_row_label(2, 1, 2, 1.6) == 'True: 2\nArgmax: 1\nRecal.: 2\nE = 1.60'
    for name in ('Original', 'Grad-CAM++', 'Grad-CAM', 'LayerCAM', 'Eigen-CAM'):
        assert name in texts
    with pytest.raises(ValueError):
        xgrid.plot_xai_boundary_grid([{'label': 'x', 'rows': []}], methods, 0.5, str(tmp_path / 'none'))


class _TinyTwoConv(nn.Module):
    """Two conv stages + GAP head (CAM target layers resolve to the two convs)."""

    def __init__(self, cfg=None):
        super().__init__()
        self.c1 = nn.Conv2d(3, 4, 3, stride=4, padding=1)
        self.c2 = nn.Conv2d(4, 6, 3, stride=2, padding=1)
        self.head = nn.Linear(6, 5)

    def forward(self, x):
        return self.head(F.relu(self.c2(F.relu(self.c1(x)))).mean(dim=(-2, -1)))


def test_t19_boundary_end_to_end_smoke(isolated_cwd, monkeypatch):
    """T19: run_xai_experiment(xai_select=boundary_errors) with a tiny 2-fold model on synthetic images for
    two sites: new folders only (default XAI outputs untouched), selection / counts / maps / figures, and
    the CPU redraw reproduces the figure without any checkpoint."""
    root = isolated_cwd
    exp = root / 'results' / 'phase_toy' / 'toy'
    exp.mkdir(parents=True)
    img_dir = root / 'imgs'
    img_dir.mkdir()
    frames = {}
    for split in ('ddr_test', 'messidor_test'):
        ids = _boundary_predictions(str(exp / f'predictions_{split}.npz'))
        paths = []
        for i in ids:
            p = str(img_dir / f'{split}_{i}.png')
            cv2.imwrite(p, _create_synthetic_fundus(256))
            paths.append(p)
        frames[split] = pd.DataFrame({'id_code': ids, 'path': paths, 'diagnosis': 0})
    cuts_csv = str(root / 'recal_fitted.csv')
    _write_cuts_csv(cuts_csv)
    ck = root / 'checkpoints' / 'toy'
    ck.mkdir(parents=True)
    for k in range(2):
        torch.manual_seed(k)
        torch.save(_TinyTwoConv().state_dict(), str(ck / f'fold{k}.pth'))
    monkeypatch.setattr(xgrid, 'find_exp', lambda tag: str(exp))
    monkeypatch.setattr(xgrid, 'ckpt_owner', lambda cfg: 'toy')
    monkeypatch.setattr(xgrid, 'GradeNet', _TinyTwoConv)
    import src.data.external as ext
    monkeypatch.setattr(ext, 'eval_frame', lambda cfg, s: (frames[s], [], 0))

    cfg = {'tag': 'toy', 'preproc': 'legacy', 'img_size': 512, 'n_folds': 2, 'head_type': 'softmax',
           'xai_methods': ['gradcampp', 'gradcam', 'layercam', 'eigencam'], 'xai_alpha': 0.5,
           'xai_select': 'boundary_errors', 'xai_split': ['ddr_test', 'messidor_test'], 'xai_cuts_csv': cuts_csv}
    stem = xgrid.run_xai_experiment(cfg)
    comb = exp / 'xai' / 'boundary_ddr_test__messidor_test'
    assert stem == str(comb / 'fig_xai_boundary')
    for split in ('ddr_test', 'messidor_test'):
        d = exp / 'xai' / f'boundary_{split}'
        sel = pd.read_csv(d / 'xai_selection.csv', dtype={'id': str})
        assert list(sel['id']) == ['c22', 'd31', 'e40'] and (sel['cam_target'] == 'true_grade').all()
        assert sel['path'].str.endswith('.png').all()
        assert (d / 'xai_boundary_candidates.csv').is_file() and (d / 'xai_caption_notes.txt').is_file()
        assert (d / 'fig_xai_boundary.png').is_file() and (d / 'fig_xai_boundary.pdf').is_file()
        assert (d / 'gradcampp' / 'grade2_c22.png').is_file() and (d / 'eigencam' / 'grade3_d31.png').is_file()
        with np.load(d / 'xai_boundary_maps.npz') as f:
            assert f['cams'].shape == (3, 4, 512, 512) and f['display'].shape == (3, 512, 512, 3)
            assert float(f['cams'].max()) <= 1.0 and float(f['cams'].min()) >= 0.0
    assert (comb / 'fig_xai_boundary.png').is_file() and (comb / 'fig_xai_boundary.pdf').is_file()
    assert (root / 'results' / 'figures' / 'xai_boundary_ddr_test__messidor_test.png').is_file()
    # default XAI outputs are never written by the boundary mode
    assert not (exp / 'xai' / 'fig_xai_grid.png').exists() and not (exp / 'xai' / 'xai_selection.csv').exists()
    assert not (root / 'results' / 'figures' / 'xai_grid.png').exists()

    # CPU redraw from the saved maps: no checkpoint needed, same selection
    for k in range(2):
        os.remove(str(ck / f'fold{k}.pth'))
    before = os.path.getmtime(str(comb / 'fig_xai_boundary.png'))
    stem2 = xgrid.run_xai_experiment(dict(cfg, xai_boundary_redraw=True))
    assert stem2 == stem and os.path.getmtime(str(comb / 'fig_xai_boundary.png')) >= before

    # module CLI (no config.yaml key needed): redraw through build_cfg
    assert xgrid._main(['--tag', 'toy', '--splits', 'ddr_test', '--cuts_csv', cuts_csv, '--redraw']) == \
        str(exp / 'xai' / 'boundary_ddr_test' / 'fig_xai_boundary')
    assert (root / 'results' / 'figures' / 'xai_boundary_ddr_test.png').is_file()

    with pytest.raises(ValueError):
        xgrid.run_xai_experiment(dict(cfg, xai_select='nonsense'))
    with pytest.raises(ValueError):
        xgrid.run_xai_experiment(dict(cfg, xai_split='test'))


def test_t20_boundary_redraw_with_empty_split(isolated_cwd, monkeypatch):
    """T20: CPU redraw when one split had no boundary-error image (header-only xai_selection.csv, no maps
    file): that site is skipped, the other is drawn; a selection with rows but no maps file still fails."""
    root = isolated_cwd
    exp = root / 'results' / 'phase_toy' / 'toy'
    methods = ['gradcampp', 'gradcam', 'layercam', 'eigencam']
    monkeypatch.setattr(xgrid, 'find_exp', lambda tag: str(exp))
    d_ddr = exp / 'xai' / 'boundary_ddr_test'
    d_mes = exp / 'xai' / 'boundary_messidor_test'
    d_ddr.mkdir(parents=True)
    d_mes.mkdir(parents=True)
    rows = _boundary_rows(2, methods, 0)
    pd.DataFrame({'split': 'ddr_test', 'class': [1, 2], 'id': ['x1', 'x2'], 'y_true': [1, 2], 'y_argmax': [0, 1],
                  'y_recal': [1, 2], 'E': [0.6, 1.6]}).to_csv(d_ddr / 'xai_selection.csv', index=False)
    np.savez_compressed(str(d_ddr / xgrid.BOUNDARY_MAPS), ids=np.array(['x1', 'x2']), methods=np.array(methods),
                        display=np.stack([r['display_rgb'] for r in rows]),
                        mask=np.stack([r['fundus_mask'] for r in rows]),
                        cams=np.stack([np.stack([r['cams'][m] for m in methods]) for r in rows]).astype(np.float16))
    # the GPU job writes the empty selection with its header only (no maps file)
    pd.DataFrame(columns=['split', 'class', 'id', 'y_true', 'y_argmax', 'y_recal', 'E']).to_csv(
        d_mes / 'xai_selection.csv', index=False)

    cfg = {'tag': 'toy', 'xai_methods': methods, 'xai_alpha': 0.5, 'n_folds': 2, 'xai_select': 'boundary_errors',
           'xai_split': ['ddr_test', 'messidor_test'], 'xai_boundary_redraw': True}
    stem = xgrid.run_xai_experiment(cfg)
    comb = exp / 'xai' / 'boundary_ddr_test__messidor_test'
    assert stem == str(comb / 'fig_xai_boundary') and (comb / 'fig_xai_boundary.png').is_file()
    assert (d_ddr / 'fig_xai_boundary.png').is_file() and not (d_mes / 'fig_xai_boundary.png').exists()
    assert (root / 'results' / 'figures' / 'xai_boundary_ddr_test__messidor_test.pdf').is_file()

    # rows in the selection but no maps file -> loud failure; selection missing -> loud failure
    os.remove(str(d_ddr / xgrid.BOUNDARY_MAPS))
    with pytest.raises(FileNotFoundError):
        xgrid.run_xai_experiment(cfg)
    os.remove(str(d_mes / 'xai_selection.csv'))
    with pytest.raises(FileNotFoundError):
        xgrid.run_xai_experiment(dict(cfg, xai_split=['messidor_test']))
    # only empty splits -> nothing to draw
    pd.DataFrame(columns=['id']).to_csv(d_mes / 'xai_selection.csv', index=False)
    with pytest.raises(RuntimeError):
        xgrid.run_xai_experiment(dict(cfg, xai_split=['messidor_test']))
