"""XAI Grid visualization and evaluation for MODAL-Net (WP10).

Generates a publication-ready 5-row XAI grid comparing CAM methods against
detected lesion contours across all 5 diabetic retinopathy grades:
  Rows: Classes 0..4 (No DR, Mild, Moderate, Severe, Proliferative)
  Columns: [Original | Grad-CAM++ | Grad-CAM | LayerCAM | Eigen-CAM | Detected lesions]

Saves:
  - results/<phase>/<tag>/xai/fig_xai_grid.{png,pdf}
  - Copied to results/figures/xai_grid.{png,pdf}
  - results/<phase>/<tag>/xai/<method>/class<c>_<id>.png
  - results/<phase>/<tag>/xai/xai_selection.csv
  - results/<phase>/<tag>/xai/xai_caption_notes.txt
  - results/<phase>/<tag>/xai/xai_metrics.csv (when xai_quant=true: enrichment on the heuristic
    lesion-detector masks; the expert-mask localisation metrics are --mode xai_localization)

xai_select=boundary_errors (C9a, review 1; default unchanged): external TEST images that argmax under-calls by
one grade and the all-DEV cut-points grade right, one row per true grade 1-4 (with a candidate) and site; written only to
results/<phase>/<tag>/xai/boundary_*/ and results/figures/xai_boundary_*. See run_xai_boundary and
`python -m src.xai.grid --help`.
"""

import os
import shutil
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

from src.data.augment import build_transform
from src.data.preprocess import crop_fundus, pad_square_resize, preprocess
from src.evaluation.figures import save_fig, set_bold_style
from src.models.gradenet import GradeNet
from src.preprocessing.lesion_detection import LesionDetector
from src.utils.config import ckpt_owner, find_exp
from src.xai.cams import (
    compute_eigencam,
    compute_gradcam,
    compute_gradcampp,
    compute_layercam_single,
    compute_model_cam,
    postprocess_cam,
)

CLASS_NAMES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

METHOD_LABELS = {
    'gradcampp': 'Grad-CAM++',
    'gradcam': 'Grad-CAM',
    'layercam': 'LayerCAM',
    'eigencam': 'Eigen-CAM',
}


def select_xai_images(predictions_path: str, cfg: dict) -> pd.DataFrame:
    """Select representative test images for XAI grid.

    For each class c:
      1. Filter candidates where y_true == c AND y_pred == c.
      2. Rank descending by confidence y_prob[:, c].
      3. Take top xai_top_k candidate pool.
      4. Sample one deterministically with np.random.default_rng(xai_seed + c).
      5. Fallback if class has no correct image: highest probability image of that class,
         flagged as misclassified.
    """
    if not os.path.isfile(predictions_path):
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    data = np.load(predictions_path, allow_pickle=True)
    ids = np.array(data['ids'])
    y_true = np.array(data['y_true'])
    y_pred = np.array(data['y_pred'])
    y_prob = np.array(data['y_prob'])

    top_k = int(cfg.get('xai_top_k', 10))
    seed = int(cfg.get('xai_seed', 0))

    records = []
    for c in range(5):
        # Correct candidates
        cand_idx = np.where((y_true == c) & (y_pred == c))[0]
        fallback_flag = False

        if len(cand_idx) > 0:
            probs = y_prob[cand_idx, c]
            sort_order = np.argsort(-probs)
            sorted_candidates = cand_idx[sort_order]
            pool = sorted_candidates[:top_k]

            rng = np.random.default_rng(seed + c)
            chosen_idx = int(rng.choice(pool))
            rank = int(np.where(sorted_candidates == chosen_idx)[0][0]) + 1
            pool_size = len(pool)
        else:
            # Fallback: take highest probability image for true class c
            true_idx = np.where(y_true == c)[0]
            fallback_flag = True
            if len(true_idx) > 0:
                probs = y_prob[true_idx, c]
                sort_order = np.argsort(-probs)
                sorted_candidates = true_idx[sort_order]
                chosen_idx = int(sorted_candidates[0])
                rank = 1
                pool_size = 1
            else:
                # Extreme fallback (empty split for class c)
                chosen_idx = 0
                rank = 1
                pool_size = 0

        conf = float(y_prob[chosen_idx, c]) if len(y_prob) > chosen_idx else 0.0
        records.append({
            'class': c,
            'id': str(ids[chosen_idx]),
            'y_true': int(y_true[chosen_idx]) if len(y_true) > chosen_idx else c,
            'y_pred': int(y_pred[chosen_idx]) if len(y_pred) > chosen_idx else c,
            'confidence': conf,
            'rank_in_class': rank,
            'pool_size': pool_size,
            'seed': seed + c,
            'fallback_flag': bool(fallback_flag),
        })

    return pd.DataFrame(records)


def _find_image_file(image_id: str, cfg: dict) -> Optional[str]:
    """Search candidate directories for an image by ID."""
    image_str = str(image_id).strip()
    if os.path.isfile(image_str):
        return image_str

    candidate_dirs = []
    paths_cfg = cfg.get('paths', {})
    if 'aptos' in paths_cfg:
        apt = paths_cfg['aptos']
        if 'test_images' in apt:
            candidate_dirs.append(apt['test_images'])
        if 'train_images' in apt:
            candidate_dirs.append(apt['train_images'])
    if 'messidor' in paths_cfg and 'images' in paths_cfg['messidor']:
        candidate_dirs.append(paths_cfg['messidor']['images'])

    extensions = ['', '.png', '.jpg', '.jpeg', '.JPG', '.PNG']
    for d in candidate_dirs:
        for ext in extensions:
            cand = os.path.join(d, image_str + ext)
            if os.path.isfile(cand):
                return cand

    return None


def load_display_and_input(
    row: Union[dict, pd.Series, np.ndarray, str],
    cfg: dict,
) -> Tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """Load and prepare display image, model input tensor, and fundus mask.

    Returns:
      display_rgb: uint8 (512, 512, 3) cropped fundus resized with same geometry as input.
      input_tensor: float32 (1, 3, 512, 512) eval pipeline tensor.
      fundus_mask: bool (512, 512) True inside fundus disc.
    """
    raw_bgr = None

    if isinstance(row, np.ndarray):
        raw_bgr = row.copy()
    elif isinstance(row, dict) and 'image' in row and isinstance(row['image'], np.ndarray):
        raw_bgr = row['image'].copy()
    elif isinstance(row, (dict, pd.Series)):
        img_id = str(row.get('id', row.get('id_code', '')))
        explicit = row.get('path', '')
        fpath = explicit if isinstance(explicit, str) and explicit and os.path.isfile(explicit) \
            else _find_image_file(img_id, cfg)
        if fpath:
            raw_bgr = cv2.imread(fpath)
    elif isinstance(row, str):
        fpath = _find_image_file(row, cfg)
        if fpath:
            raw_bgr = cv2.imread(fpath)

    if raw_bgr is None:
        raise FileNotFoundError(f'XAI: image not found or unreadable for row {row if isinstance(row, str) else dict(row)}')

    cropped = crop_fundus(raw_bgr)
    preproc_mode = cfg.get('preproc', 'legacy')
    img_size = int(cfg.get('img_size', 512))

    # Display image geometry matches input without CLAHE or Ben Graham
    if preproc_mode == 'legacy':
        disp_bgr = cv2.resize(cropped, (512, 512), interpolation=cv2.INTER_LINEAR)
    else:
        disp_bgr = pad_square_resize(cropped, 512)

    display_rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)

    # Fundus mask: grayscale > 10, morphological closing, largest connected component
    gray = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2GRAY)
    binary = (gray > 10).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        fundus_mask = (labels == largest_label)
    else:
        fundus_mask = (closed > 0)

    # Model input tensor via evaluation pipeline
    pre_bgr = preprocess(raw_bgr, preproc_mode, img_size)
    rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
    tf = build_transform(cfg, train=False)
    transformed = tf(image=rgb)['image']

    if isinstance(transformed, torch.Tensor):
        input_tensor = transformed.unsqueeze(0).float()
    else:
        input_tensor = torch.from_numpy(transformed).permute(2, 0, 1).unsqueeze(0).float()

    return display_rgb, input_tensor, fundus_mask.astype(bool)


def create_contour_overlay(display_rgb: np.ndarray) -> np.ndarray:
    """Generate image with classical LesionDetector contours in yellow/white."""
    detector = LesionDetector(mask_size=512)
    display_bgr = cv2.cvtColor(display_rgb, cv2.COLOR_RGB2BGR)
    res = detector.detect_all(display_bgr)

    lesion_img = display_rgb.copy()

    # Draw individual lesion contours if present
    # Microaneurysms: bright yellow (255, 255, 0)
    ma_mask = (res['mask'][:, :, 0] > 0).astype(np.uint8)
    ma_contours, _ = cv2.findContours(ma_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(lesion_img, ma_contours, -1, (255, 255, 0), 1)

    # Hemorrhages: orange-gold (255, 200, 0)
    hem_mask = (res['mask'][:, :, 1] > 0).astype(np.uint8)
    hem_contours, _ = cv2.findContours(hem_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(lesion_img, hem_contours, -1, (255, 200, 0), 1)

    # Exudates: crisp white (255, 255, 255)
    exu_mask = (res['mask'][:, :, 2] > 0).astype(np.uint8)
    exu_contours, _ = cv2.findContours(exu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(lesion_img, exu_contours, -1, (255, 255, 255), 1)

    # If no individual contours were found, draw combined contours
    total_contours = len(ma_contours) + len(hem_contours) + len(exu_contours)
    if total_contours == 0:
        comb_mask = np.any(res['mask'] > 0, axis=-1).astype(np.uint8)
        comb_c, _ = cv2.findContours(comb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(lesion_img, comb_c, -1, (255, 255, 0), 1)

    return lesion_img


def apply_cam_overlay(
    display_rgb: np.ndarray,
    cam_map: np.ndarray,
    fundus_mask: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Compute alpha blend overlay: (1 - a) * display + a * jet(cam) inside fundus mask."""
    cam_norm = np.clip(cam_map, 0.0, 1.0)
    cam_u8 = np.uint8(255 * cam_norm)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay = display_rgb.copy().astype(np.float32)
    overlay[fundus_mask] = (
        (1.0 - alpha) * display_rgb[fundus_mask] + alpha * heatmap_rgb[fundus_mask]
    )
    overlay[~fundus_mask] = 0.0
    return np.clip(overlay, 0.0, 255.0).astype(np.uint8)


def plot_xai_grid(
    images_info: List[dict],
    methods: List[str],
    show_lesions: bool,
    alpha: float,
    out_stem: str,
):
    """Render publication-grade 5-row XAI grid with shared colorbar and bold styling."""
    set_bold_style()

    col_names = ['Original'] + [METHOD_LABELS.get(m, m.upper()) for m in methods]
    if show_lesions:
        col_names.append('Detected lesions')

    n_rows = len(images_info)
    n_cols = len(col_names)

    # Width 7.2 in, square cells
    fig_w = 7.2
    cell_w = fig_w / n_cols
    fig_h = cell_w * n_rows + 0.8  # Extra height for titles and bottom colorbar

    fig = plt.figure(figsize=(fig_w, fig_h))

    # GridSpec: n_rows + 1 (last row for shared colorbar)
    # Heights: image rows equal, bottom row thin
    height_ratios = [1.0] * n_rows + [0.12]
    gs = fig.add_gridspec(
        n_rows + 1,
        n_cols,
        height_ratios=height_ratios,
        wspace=0.04,
        hspace=0.06,
        left=0.10,
        right=0.98,
        top=0.94,
        bottom=0.08,
    )

    for r_idx, info in enumerate(images_info):
        display_rgb = info['display_rgb']
        fundus_mask = info['fundus_mask']
        cams = info['cams']
        lesion_img = info.get('lesion_img')

        # Row label (rotated 90 degrees on leftmost cell)
        c_name = info['class_name']
        conf_val = info['confidence']
        if info.get('fallback_flag', False):
            row_txt = f"{c_name}\n(pred={CLASS_NAMES[info['pred_class']]})\np = {conf_val:.2f}"
        else:
            row_txt = f"{c_name}\np = {conf_val:.2f}"

        c_idx = 0

        # 1. Original
        ax = fig.add_subplot(gs[r_idx, c_idx])
        ax.imshow(display_rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if r_idx == 0:
            ax.set_title(col_names[c_idx], fontweight='bold', fontsize=8.5, pad=4)
        ax.set_ylabel(row_txt, fontweight='bold', fontsize=8.0, rotation=90, labelpad=4)
        c_idx += 1

        # 2. CAM methods
        for m in methods:
            ax = fig.add_subplot(gs[r_idx, c_idx])
            cam_map = cams[m]
            overlay = apply_cam_overlay(display_rgb, cam_map, fundus_mask, alpha=alpha)
            ax.imshow(overlay)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r_idx == 0:
                ax.set_title(col_names[c_idx], fontweight='bold', fontsize=8.5, pad=4)
            c_idx += 1

        # 3. Detected lesions
        if show_lesions:
            ax = fig.add_subplot(gs[r_idx, c_idx])
            if lesion_img is None:
                lesion_img = create_contour_overlay(display_rgb)
            ax.imshow(lesion_img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r_idx == 0:
                ax.set_title(col_names[c_idx], fontweight='bold', fontsize=8.5, pad=4)

    # Shared horizontal colorbar below the CAM columns
    cam_start_col = 1
    cam_end_col = 1 + len(methods)
    cbar_ax = fig.add_subplot(gs[n_rows, cam_start_col:cam_end_col])

    norm = Normalize(vmin=0.0, vmax=1.0)
    sm = cm.ScalarMappable(norm=norm, cmap='jet')
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Normalised attention (0-1)', fontweight='bold', fontsize=8.0, labelpad=2)
    cbar.ax.tick_params(labelsize=7.5)
    for t in cbar.ax.get_xticklabels():
        t.set_fontweight('bold')

    save_fig(fig, out_stem)
    plt.close(fig)


def compute_xai_quant_metrics(
    models: List[nn.Module],
    test_ds,
    cfg: dict,
    out_csv: str,
    max_images: int = 400,
):
    """Compute quantitative XAI metrics: lesion enrichment and model-randomisation check."""
    detector = LesionDetector(mask_size=512)
    methods = cfg.get('xai_methods', ['gradcampp', 'gradcam', 'layercam', 'eigencam'])
    head_type = cfg.get('head_type', 'softmax')
    device = next(models[0].parameters()).device

    enrichments = {m: [] for m in methods}
    count = 0

    for item in test_ds:
        if count >= max_images:
            break
        raw_bgr = item.get('raw_bgr', None)
        if raw_bgr is None:
            continue
        display_rgb, input_tensor, fundus_mask = load_display_and_input(raw_bgr, cfg)
        input_tensor = input_tensor.to(device)

        y_true = int(item.get('y', item.get('diagnosis', 0)))
        if y_true == 0:
            continue  # Normal class has no DR lesions to enrich on

        # Get lesion mask
        res = detector.detect_all(cv2.cvtColor(display_rgb, cv2.COLOR_RGB2BGR))
        comb_mask = np.any(res['mask'] > 0, axis=-1).astype(np.uint8)

        # Dilate lesion mask by 5x5 ellipse
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated_mask = cv2.morphologyEx(comb_mask, cv2.MORPH_DILATE, kernel) > 0

        fundus_area = float(fundus_mask.sum())
        mask_area = float(dilated_mask.sum())
        if fundus_area == 0 or mask_area == 0:
            continue

        for m in methods:
            # Single fold or average
            cam_map = compute_model_cam(
                models[0],
                input_tensor,
                target_class=y_true,
                method=m,
                head_type=head_type,
                fundus_mask=fundus_mask,
            )
            total_mass = float(cam_map.sum())
            if total_mass > 1e-8:
                mass_in_mask = float(cam_map[dilated_mask].sum())
                enr = (mass_in_mask / total_mass) / (mask_area / fundus_area)
                enrichments[m].append(enr)

        count += 1

    records = []
    for m in methods:
        vals = np.array(enrichments[m])
        if len(vals) > 0:
            mean_val = float(np.mean(vals))
            # Bootstrap 95% CI
            rng = np.random.default_rng(42)
            boot_means = [np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(500)]
            ci_lo = float(np.percentile(boot_means, 2.5))
            ci_hi = float(np.percentile(boot_means, 97.5))
        else:
            mean_val, ci_lo, ci_hi = float('nan'), float('nan'), float('nan')   # nothing evaluated

        records.append({
            'method': m,
            'enrichment_mean': mean_val,
            'ci_lower_95': ci_lo,
            'ci_upper_95': ci_hi,
            'n_eval': len(vals),
        })

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)


def run_xai_experiment(cfg: dict):
    """Main entry point for `python main.py --mode xai`.

    xai_select (absent / 'correct_topk' = the rule below, unchanged): 'boundary_errors' runs the external
    boundary-error figure instead (run_xai_boundary; new output folder, nothing of this rule is touched).
    """
    select = cfg.get('xai_select', None)
    if select == 'boundary_errors':
        return run_xai_boundary(cfg)
    if select not in (None, '', 'correct_topk'):
        raise ValueError(f"xai_select={select!r}: expected 'correct_topk' (default) or 'boundary_errors'")
    phase = cfg.get('phase', 'phase9_final')
    tag = cfg.get('tag', 'winner')
    exp_dir = find_exp(tag)

    xai_dir = os.path.join(exp_dir, 'xai')
    os.makedirs(xai_dir, exist_ok=True)

    # Determine predictions file: 'test' = APTOS test, 'external_test' = Messidor-2 TEST, '<dataset>_<split>'
    split_choice = cfg.get('xai_split', 'test')
    set_name = {'test': 'aptos_test', 'external_test': 'messidor_test'}.get(split_choice, split_choice)
    pred_file = os.path.join(exp_dir, f'predictions_{set_name}.npz')
    legacy = {'aptos_test': 'predictions_test.npz', 'messidor_test': 'predictions_external_test.npz'}
    if not os.path.isfile(pred_file) and set_name in legacy:
        pred_file = os.path.join(exp_dir, legacy[set_name])
    if not os.path.isfile(pred_file):
        raise FileNotFoundError(f'{pred_file} missing: run --mode evaluate --tag {tag} first')

    # Image selection (explicit image paths for the external datasets)
    selection_df = select_xai_images(pred_file, cfg)
    from src.data.external import eval_frame
    frame = eval_frame(cfg, set_name)[0]
    if 'path' in frame.columns:
        path_of = dict(zip(frame['id_code'].astype(str), frame['path'].astype(str)))
        selection_df['path'] = selection_df['id'].astype(str).map(path_of).fillna('')
    selection_csv_path = os.path.join(xai_dir, 'xai_selection.csv')
    selection_df.to_csv(selection_csv_path, index=False)

    methods = cfg.get('xai_methods', ['gradcampp', 'gradcam', 'layercam', 'eigencam'])
    for m in methods:
        os.makedirs(os.path.join(xai_dir, m), exist_ok=True)

    # Resolve checkpoints
    owner = ckpt_owner(cfg)
    ckpt_dir = os.path.join('checkpoints', owner)
    n_folds = int(cfg.get('n_folds', 5))
    head_type = cfg.get('head_type', 'softmax')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load display images and input tensors for selected 5 rows
    selected_data = []
    for _, row in selection_df.iterrows():
        disp_rgb, in_tensor, f_mask = load_display_and_input(row, cfg)
        target_class = int(row['y_pred'] if row['fallback_flag'] else row['class'])
        selected_data.append({
            'row': row,
            'target_class': target_class,
            'display_rgb': disp_rgb,
            'input_tensor': in_tensor.to(device),
            'fundus_mask': f_mask,
            'lesion_img': create_contour_overlay(disp_rgb) if cfg.get('xai_show_lesions', True) else None,
            'fold_maps': {m: [] for m in methods},
        })

    # Load 5 fold models ONE AT A TIME for memory efficiency
    for fold in range(n_folds):
        ckpt_path = os.path.join(ckpt_dir, f'fold{fold}.pth')
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint for fold {fold} not found: {ckpt_path}")

        model = GradeNet(cfg)
        sd = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(sd)
        model.to(device)
        model.eval()
        model.float()

        # Compute CAMs for each selected image with fold model
        with torch.set_grad_enabled(True):
            for item in selected_data:
                for m in methods:
                    c_map = compute_model_cam(
                        model,
                        item['input_tensor'],
                        target_class=item['target_class'],
                        method=m,
                        head_type=head_type,
                        fundus_mask=item['fundus_mask'],
                    )
                    item['fold_maps'][m].append(c_map)

        # Free fold model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Average fold maps per image and save single overlays
    alpha = float(cfg.get('xai_alpha', 0.5))
    images_info = []

    for item in selected_data:
        row = item['row']
        c = int(row['class'])
        c_id = str(row['id'])
        cams = {}

        for m in methods:
            maps = item['fold_maps'][m]
            avg_map = np.mean(maps, axis=0)
            denom = avg_map.max() - avg_map.min()
            if denom > 1e-8:
                avg_map = (avg_map - avg_map.min()) / denom
            avg_map = avg_map * item['fundus_mask'].astype(np.float32)
            cams[m] = avg_map

            # Save single overlay
            overlay = apply_cam_overlay(item['display_rgb'], avg_map, item['fundus_mask'], alpha=alpha)
            single_path = os.path.join(xai_dir, m, f"class{c}_{c_id}.png")
            cv2.imwrite(single_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        images_info.append({
            'class': c,
            'class_name': CLASS_NAMES[c],
            'confidence': float(row['confidence']),
            'fallback_flag': bool(row['fallback_flag']),
            'pred_class': int(row['y_pred']),
            'display_rgb': item['display_rgb'],
            'fundus_mask': item['fundus_mask'],
            'cams': cams,
            'lesion_img': item['lesion_img'],
        })

    # Render and save XAI Grid Figure
    fig_stem = os.path.join(xai_dir, 'fig_xai_grid')
    plot_xai_grid(
        images_info=images_info,
        methods=methods,
        show_lesions=bool(cfg.get('xai_show_lesions', True)),
        alpha=alpha,
        out_stem=fig_stem,
    )

    # Copy to results/figures/xai_grid.{png,pdf} (not touched by --mode report)
    os.makedirs('results/figures', exist_ok=True)
    shutil.copy2(fig_stem + '.png', 'results/figures/xai_grid.png')
    shutil.copy2(fig_stem + '.pdf', 'results/figures/xai_grid.pdf')

    # Write caption notes
    notes_content = (
        "XAI Grid Figure Caption Notes:\n"
        f"1. Selection rule: For each DR grade (0-4), candidate images with correct predictions "
        f"(y_true == c and y_pred == c) are ranked by ensemble confidence y_prob[:, c] descending. "
        f"One image is sampled from the top-k pool (k={cfg.get('xai_top_k', 10)}) using seed={cfg.get('xai_seed', 0)}+c.\n"
        "2. The examples shown are illustrative and not representative of entire class distributions.\n"
        "3. CAM heatmaps show regions where feature activations and output gradients are large; "
        "they do not constitute evidence of causal reliance or diagnostic necessity.\n"
        "4. The detected-lesion mask is produced by a classical heuristic image-processing detector "
        "(morphology, Hough circles, Otsu thresholding), not manual clinical ground truth.\n"
        "5. Target layers in MaxViT-L: stages[-2] (Stage 2) has resolution 32x32 (512 channels); "
        "stages[-1] (Stage 3) has resolution 16x16 (1024 channels). LayerCAM averages normalized maps "
        "from both stages; Grad-CAM, Grad-CAM++, and Eigen-CAM operate on stages[-1].\n"
    )
    with open(os.path.join(xai_dir, 'xai_caption_notes.txt'), 'w') as f_notes:
        f_notes.write(notes_content)

    # Optional quantitative evaluation on the heuristic lesion-detector masks (fold-0 model)
    if cfg.get('xai_quant', False):
        quant_csv = os.path.join(xai_dir, 'xai_metrics.csv')
        model = GradeNet(cfg)
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, 'fold0.pth'), map_location='cpu'))
        model.to(device).eval().float()

        def _items():
            for _, r in frame.iterrows():
                p = r['path'] if 'path' in frame.columns and isinstance(r['path'], str) and r['path'] else \
                    _find_image_file(str(r['id_code']), cfg)
                im = cv2.imread(p) if p else None
                if im is not None:
                    yield {'raw_bgr': im, 'y': int(r['diagnosis'])}

        with torch.set_grad_enabled(True):
            compute_xai_quant_metrics([model], _items(), cfg, quant_csv,
                                      max_images=int(cfg.get('xai_quant_max_images', 400)))
        print(f"Heuristic-mask XAI metrics written to {quant_csv}")


# ---------------------------------------------------------------------------
# C9a: external boundary errors (xai_select = boundary_errors)
# ---------------------------------------------------------------------------
#
# Purpose: show, on external TEST images, that the network attends to the lesions and ranks the image
# correctly (expected grade E) while only the fixed argmax boundary under-calls it by one grade; the
# site's all-DEV cut-points (fitted on DEV labels only, by tools/recalibration_suite.py) grade it right.
#
# Inputs (server paths, relative to the repo root):
#   results/<phase>/<tag>/predictions_<site>_test.npz   ids, y_true, y_prob (temperature-scaled)
#   results/master/recal/recal_fitted.csv               (xai_cuts_csv) rows tag=<tag>, dataset=<site>,
#                                                       method=all_dev_cuts, draw=0, param c1..c4
#   checkpoints/<owner>/fold<k>.pth                     the fold models (GPU job)
# Outputs (new folders only; the default XAI files are never touched):
#   results/<phase>/<tag>/xai/boundary_<split>/xai_selection.csv           selected images + rule, E, grades
#   results/<phase>/<tag>/xai/boundary_<split>/xai_boundary_candidates.csv counts per true grade 0..4
#   results/<phase>/<tag>/xai/boundary_<split>/<method>/grade<c>_<id>.png  single overlays
#   results/<phase>/<tag>/xai/boundary_<split>/xai_boundary_maps.npz       display images + fold-averaged CAMs
#   results/<phase>/<tag>/xai/boundary_<split>/fig_xai_boundary.{png,pdf}  one-site figure
#   results/<phase>/<tag>/xai/boundary_<s1>__<s2>/fig_xai_boundary.{png,pdf} combined figure (> 1 split)
#   results/figures/xai_boundary_<s1>__<s2>.{png,pdf}                     copy of the run's figure
#   xai_caption_notes.txt in every output folder
# Usage (no new config.yaml key needed):
#   python -m src.xai.grid --tag p3b_joint --splits ddr_test,messidor_test            (GPU: CAMs + figure)
#   python -m src.xai.grid --tag p3b_joint --splits ddr_test,messidor_test --redraw   (CPU: figure only)

BOUNDARY_GRADES = (1, 2, 3, 4)
BOUNDARY_CUTS_METHOD = 'all_dev_cuts'
DEFAULT_CUTS_CSV = os.path.join('results', 'master', 'recal', 'recal_fitted.csv')
BOUNDARY_RULE = ('boundary_errors: true grade c in {1,2,3,4}; argmax grade == c-1 (under-called by one grade) '
                 'and all-DEV cut-point grade == c; the candidate whose expected grade E is closest to the '
                 'median E of the candidates is shown (ties: smaller id)')
SITE_LABELS = {'messidor_test': 'Messidor-2 TEST', 'ddr_test': 'DDR TEST', 'deepdrid_test': 'DeepDRiD TEST',
               'idrid_test': 'IDRiD TEST'}
BOUNDARY_FIG = 'fig_xai_boundary'
BOUNDARY_MAPS = 'xai_boundary_maps.npz'


def boundary_splits(cfg: dict) -> List[str]:
    """External TEST splits of a boundary run: xai_split as a list, or a comma-separated string."""
    raw = cfg.get('xai_split', 'test')
    if isinstance(raw, str):
        raw = [x.strip() for x in raw.split(',') if x.strip()]
    out = []
    for s in raw or []:
        s = {'external_test': 'messidor_test'}.get(str(s), str(s))
        if not s.endswith('_test') or s in ('test', 'aptos_test'):
            raise ValueError(f'xai_select=boundary_errors needs external TEST splits (e.g. '
                             f'xai_split=[ddr_test,messidor_test]); got {s!r}')
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError('xai_select=boundary_errors: xai_split names no split')
    return out


def load_boundary_cuts(csv_path: str, tag: str, site: str, method: str = BOUNDARY_CUTS_METHOD,
                       draw: int = 0) -> np.ndarray:
    """Cut-points c1..c4 of (tag, site, method, draw) from the long-format recal_fitted.csv. Fails loudly."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f'{csv_path} missing: run tools/recalibration_suite.py --tags {tag} first '
                                f'(it writes recal_fitted.csv), or point xai_cuts_csv at it')
    df = pd.read_csv(csv_path)
    need = {'tag', 'dataset', 'method', 'param', 'value'}
    if not need.issubset(df.columns):
        raise ValueError(f'{csv_path}: columns {sorted(need - set(df.columns))} missing')
    m = (df['tag'].astype(str) == str(tag)) & (df['dataset'].astype(str) == str(site)) & \
        (df['method'].astype(str) == method)
    if 'draw' in df.columns:
        m &= pd.to_numeric(df['draw'], errors='coerce').fillna(0).astype(int) == int(draw)
    sub = df[m]
    cuts = []
    for j in range(1, 5):
        v = sub.loc[sub['param'].astype(str) == f'c{j}', 'value']
        if len(v) != 1:
            raise ValueError(f'{csv_path}: {len(v)} rows for tag={tag} dataset={site} method={method} '
                             f'draw={draw} param=c{j} (exactly 1 expected)')
        cuts.append(float(v.iloc[0]))
    cuts = np.asarray(cuts, dtype=float)
    if not np.all(np.isfinite(cuts)) or np.any(np.diff(cuts) < 0):
        raise ValueError(f'{csv_path}: cut-points of {tag}/{site} are not finite and ordered: {cuts}')
    return cuts


def select_boundary_images(predictions_path: str, cuts, split: str = '',
                           grades=BOUNDARY_GRADES) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Boundary-error images of one external TEST split (see BOUNDARY_RULE).

    Argmax grade = argmax of y_prob; E = sum_k k * y_prob_k; cut-point grade = digitize(E, cuts), exactly
    as tools/recalibration_suite.py (argmax / all_dev_cuts). The TEST labels are used only to pick the
    illustration; nothing is fitted here. Grade 0 cannot be under-called; grades outside `grades` are only
    counted. A grade without a candidate gets no row (a note is printed).

    Returns (selection, candidates): one row per shown image; counts per true grade 0..4.
    """
    if not os.path.isfile(predictions_path):
        raise FileNotFoundError(f'Predictions file not found: {predictions_path}')
    from src.evaluation.cutpoints import apply_cutpoints, expected_grade
    with np.load(predictions_path, allow_pickle=True) as f:
        ids = np.array([str(i) for i in f['ids']])
        y_true = np.asarray(f['y_true'] if 'y_true' in f.files else f['y'], dtype=int)
        y_prob = np.asarray(f['y_prob'] if 'y_prob' in f.files else f['P'], dtype=float)
        y_file = np.asarray(f['y_pred'], dtype=int) if 'y_pred' in f.files else y_prob.argmax(1)
    cuts = np.asarray(cuts, dtype=float)
    E = expected_grade(y_prob)
    arg = y_prob.argmax(1)
    rec = apply_cutpoints(E, cuts)

    records, counts = [], []
    for c in range(y_prob.shape[1]):
        t = y_true == c
        under = t & (arg == c - 1) if c > 0 else np.zeros_like(t)
        cand = under & (rec == c)
        counts.append({'split': split, 'grade': c, 'n_true': int(t.sum()),
                       'n_argmax_correct': int((t & (arg == c)).sum()),
                       'n_recal_correct': int((t & (rec == c)).sum()),
                       'n_argmax_under_by_one': int(under.sum()), 'n_candidates': int(cand.sum()),
                       'in_figure': bool(c in tuple(grades))})
        if c not in tuple(grades):
            continue
        idx = np.where(cand)[0]
        if len(idx) == 0:
            print(f'xai boundary: {split} grade {c}: no image with argmax {c - 1} and cut-point grade {c} '
                  f'(row skipped)')
            continue
        med = float(np.median(E[idx]))
        k = min(idx, key=lambda i: (round(abs(float(E[i]) - med), 12), ids[i]))
        e_sorted = np.sort(E[idx])
        records.append({
            'split': split, 'class': c, 'id': str(ids[k]), 'y_true': int(y_true[k]), 'y_argmax': int(arg[k]),
            'y_recal': int(rec[k]), 'y_pred_file': int(y_file[k]), 'E': float(E[k]),
            'median_E_candidates': med, 'n_candidates': int(len(idx)),
            'rank_E_in_candidates': int(np.searchsorted(e_sorted, E[k], side='left')) + 1,
            'p_true': float(y_prob[k, c]), 'p_argmax': float(y_prob[k, arg[k]]),
            **{f'c{j + 1}': float(v) for j, v in enumerate(cuts)},
            'selection_rule': BOUNDARY_RULE,
        })
    sel_cols = ['split', 'class', 'id', 'y_true', 'y_argmax', 'y_recal', 'y_pred_file', 'E',
                'median_E_candidates', 'n_candidates', 'rank_E_in_candidates', 'p_true', 'p_argmax',
                'c1', 'c2', 'c3', 'c4', 'selection_rule']
    return pd.DataFrame(records, columns=sel_cols), pd.DataFrame(counts)


def boundary_row_label(y_true: int, y_argmax: int, y_recal: int, E: Optional[float] = None) -> str:
    txt = f'True: {int(y_true)}\nArgmax: {int(y_argmax)}\nRecal.: {int(y_recal)}'
    if E is not None and np.isfinite(E):
        txt += f'\nE = {float(E):.2f}'
    return txt


def plot_xai_boundary_grid(blocks: List[dict], methods: List[str], alpha: float, out_stem: str,
                           fig_w: float = 5.0):
    """Main-text boundary-error figure: per site a header, then one row per image.

    blocks: [{'label': 'DDR TEST', 'rows': [{'display_rgb', 'fundus_mask', 'cams': {m: map},
             'y_true', 'y_argmax', 'y_recal', 'E'}, ...]}, ...]
    Columns: Original | one CAM per method. Drawn at fig_w inches (5.0 in = 0.77 of the 6.48 in CAS text
    width), so 9 pt bold text stays >= 7 pt when the figure is set at 0.64 textwidth. PNG at 300 dpi + PDF.
    """
    from matplotlib.lines import Line2D
    set_bold_style()
    blocks = [b for b in blocks if b.get('rows')]
    if not blocks:
        raise ValueError('plot_xai_boundary_grid: no image to draw')
    col_names = ['Original'] + [METHOD_LABELS.get(m, m.upper()) for m in methods]
    n_cols = len(col_names)
    fs_col, fs_row, fs_site, fs_tick = 9.0, 9.0, 9.5, 8.0
    label_w, right_pad, gap = 0.88, 0.03, 0.035
    cell = (fig_w - label_w - right_pad - gap * (n_cols - 1)) / n_cols
    title_h, header_h, block_gap = 0.26, 0.27, 0.06
    cbar_pad, cbar_h, cbar_lab = 0.10, 0.11, 0.36
    body = sum(header_h + len(b['rows']) * cell + gap * (len(b['rows']) - 1) for b in blocks)
    fig_h = title_h + body + block_gap * (len(blocks) - 1) + cbar_pad + cbar_h + cbar_lab
    fig = plt.figure(figsize=(fig_w, fig_h))

    def fx(x):
        return x / fig_w

    def fy(y):
        return 1.0 - y / fig_h

    def ax_at(x, y_top, w, h):
        return fig.add_axes([fx(x), fy(y_top + h), w / fig_w, h / fig_h])

    xs = [label_w + j * (cell + gap) for j in range(n_cols)]
    x_end = xs[-1] + cell
    for j, name in enumerate(col_names):
        fig.text(fx(xs[j] + cell / 2), fy(title_h * 0.5), name, ha='center', va='center',
                 fontsize=fs_col, fontweight='bold')
    y = title_h
    for bi, b in enumerate(blocks):
        if bi:
            y += block_gap
        fig.text(fx((xs[0] + x_end) / 2), fy(y + header_h * 0.45), b['label'], ha='center', va='center',
                 fontsize=fs_site, fontweight='bold')
        fig.add_artist(Line2D([fx(xs[0]), fx(x_end)], [fy(y + header_h - 0.03)] * 2, color='0.45', lw=0.8))
        y += header_h
        for ri, r in enumerate(b['rows']):
            if ri:
                y += gap
            panels = [r['display_rgb']] + [apply_cam_overlay(r['display_rgb'], r['cams'][m], r['fundus_mask'],
                                                             alpha=alpha) for m in methods]
            for j, img in enumerate(panels):
                ax = ax_at(xs[j], y, cell, cell)
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            lines = boundary_row_label(r['y_true'], r['y_argmax'], r['y_recal'], r.get('E')).split('\n')
            step = fs_row * 1.3 / 72.0                         # uniform line pitch (inches)
            y0 = y + cell / 2 - step * (len(lines) - 1) / 2
            for li, line in enumerate(lines):
                fig.text(fx(xs[0] - 0.84), fy(y0 + li * step), line, ha='left', va='center', fontsize=fs_row,
                         fontweight='bold')
            y += cell
    y += cbar_pad
    cax = ax_at(xs[1], y, x_end - xs[1], cbar_h)
    sm = cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap='jet')
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cbar.set_label('Normalised attention (0-1)', fontweight='bold', fontsize=fs_col, labelpad=2)
    cbar.ax.tick_params(labelsize=fs_tick)
    for t in cbar.ax.get_xticklabels():
        t.set_fontweight('bold')
    save_fig(fig, out_stem)
    plt.close(fig)


def _boundary_pred_file(exp_dir: str, split: str, tag: str) -> str:
    p = os.path.join(exp_dir, f'predictions_{split}.npz')
    legacy = {'messidor_test': 'predictions_external_test.npz'}
    if not os.path.isfile(p) and split in legacy:
        p = os.path.join(exp_dir, legacy[split])
    if not os.path.isfile(p):
        raise FileNotFoundError(f'{p} missing: run --mode evaluate --tag {tag} first')
    return p


def _boundary_notes(splits: List[str], cuts_csv: str, target: str, n_folds: int) -> str:
    return (
        'External boundary-error XAI figure (xai_select=boundary_errors), caption notes:\n'
        f'1. Splits: {", ".join(SITE_LABELS.get(s, s) for s in splits)}. Selection rule: {BOUNDARY_RULE}.\n'
        '2. Argmax grade = argmax of the temperature-scaled ensemble probabilities; E = sum_k k * P_k; '
        f'recalibrated grade = E cut at the site\'s all-DEV cut-points ({BOUNDARY_CUTS_METHOD}, fitted on '
        f'the DEV labels only; read from {cuts_csv}). TEST labels only pick the illustration.\n'
        '3. Grade 0 cannot be under-called by one grade; grades 1-4 are drawn when they have a candidate '
        '(argmax 3 and cut-point grade 4 for grade 4). A grade without a candidate has no row; the counts per '
        'grade are in xai_boundary_candidates.csv.\n'
        f'4. CAM target class: {"the true (= recalibrated) grade" if target == "true" else "the argmax grade"}; '
        f'maps averaged over the {n_folds} fold models, min-max normalised inside the fundus mask.\n'
        '5. Row label: True = reference grade, Argmax = argmax grade, Recal. = all-DEV cut-point grade, '
        'E = expected grade.\n'
        '6. The examples are illustrative; CAMs show where activations and gradients are large and are '
        'not evidence of causal reliance.\n'
    )


def run_xai_boundary(cfg: dict):
    """C9a: CAMs of external TEST images under-called by one grade by argmax and graded right by the
    all-DEV cut-points (see the block comment above for inputs and outputs). With
    xai_boundary_redraw=true only the figures are redrawn from the saved maps (CPU, no checkpoint)."""
    tag = cfg.get('tag', 'winner')
    exp_dir = find_exp(tag)
    splits = boundary_splits(cfg)
    cuts_csv = cfg.get('xai_cuts_csv') or DEFAULT_CUTS_CSV
    methods = list(cfg.get('xai_methods', ['gradcampp', 'gradcam', 'layercam', 'eigencam']))
    target = str(cfg.get('xai_boundary_target', 'true'))
    if target not in ('true', 'argmax'):
        raise ValueError(f"xai_boundary_target={target!r}: expected 'true' or 'argmax'")
    alpha = float(cfg.get('xai_alpha', 0.5))
    n_folds = int(cfg.get('n_folds', 5))
    redraw = bool(cfg.get('xai_boundary_redraw', False))
    xai_root = os.path.join(exp_dir, 'xai')
    out_dirs = {s: os.path.join(xai_root, f'boundary_{s}') for s in splits}

    blocks = []
    if redraw:
        drawn_methods = methods
        for s in splits:
            npz = os.path.join(out_dirs[s], BOUNDARY_MAPS)
            sel_csv = os.path.join(out_dirs[s], 'xai_selection.csv')
            if not os.path.isfile(sel_csv):
                raise FileNotFoundError(f'{sel_csv} missing: run the boundary XAI job (GPU) first')
            sel = pd.read_csv(sel_csv, dtype={'id': str})
            if len(sel) == 0:
                print(f'xai boundary: {s}: no boundary-error image (empty selection); no rows for this site')
                blocks.append({'split': s, 'label': SITE_LABELS.get(s, s), 'rows': []})
                continue
            if not os.path.isfile(npz):
                raise FileNotFoundError(f'{npz} missing although {sel_csv} has {len(sel)} rows: run the boundary '
                                        'XAI job (GPU) again')
            with np.load(npz, allow_pickle=False) as f:
                ids = [str(i) for i in f['ids']]
                saved_methods = [str(m) for m in f['methods']]
                if saved_methods != methods:
                    print(f'xai boundary: {s}: saved maps hold methods {saved_methods}; these are drawn')
                disp, mask, cams = f['display'], f['mask'], f['cams'].astype(np.float32)
            rows = []
            for _, r in sel.iterrows():
                i = ids.index(str(r['id']))
                rows.append({'display_rgb': disp[i], 'fundus_mask': mask[i].astype(bool),
                             'cams': {m: cams[i, j] for j, m in enumerate(saved_methods)},
                             'y_true': int(r['y_true']), 'y_argmax': int(r['y_argmax']),
                             'y_recal': int(r['y_recal']), 'E': float(r['E'])})
            blocks.append({'split': s, 'label': SITE_LABELS.get(s, s), 'rows': rows})
            drawn_methods = saved_methods
        methods = drawn_methods
    else:
        from src.data.external import eval_frame
        items = []
        selections = {}
        for s in splits:
            os.makedirs(out_dirs[s], exist_ok=True)
            site = s[:-len('_test')]
            cuts = load_boundary_cuts(cuts_csv, tag, site)
            sel, counts = select_boundary_images(_boundary_pred_file(exp_dir, s, tag), cuts, split=s)
            frame = eval_frame(cfg, s)[0]
            if 'path' in frame.columns:
                path_of = dict(zip(frame['id_code'].astype(str), frame['path'].astype(str)))
                sel['path'] = sel['id'].astype(str).map(path_of).fillna('')
            sel['cam_target'] = 'true_grade' if target == 'true' else 'argmax_grade'
            sel.to_csv(os.path.join(out_dirs[s], 'xai_selection.csv'), index=False)
            counts.to_csv(os.path.join(out_dirs[s], 'xai_boundary_candidates.csv'), index=False)
            print(f'xai boundary: {s} cut-points {np.round(cuts, 4).tolist()}; candidates per grade '
                  f'{dict(zip(counts["grade"].astype(int).tolist(), counts["n_candidates"].astype(int).tolist()))}; '
                  f'shown {[str(i) for i in sel["id"]]}')
            selections[s] = sel
            for _, r in sel.iterrows():
                disp_rgb, in_tensor, f_mask = load_display_and_input(r, cfg)
                items.append({'split': s, 'row': r, 'display_rgb': disp_rgb, 'input_tensor': in_tensor,
                              'fundus_mask': f_mask, 'fold_maps': {m: [] for m in methods},
                              'target_class': int(r['y_true'] if target == 'true' else r['y_argmax'])})
        if not items:
            raise RuntimeError(f'xai boundary: no boundary-error image at any of {splits}; selection and '
                               'candidate counts are written, no figure is drawn')

        owner = ckpt_owner(cfg)
        ckpt_dir = os.path.join('checkpoints', owner)
        head_type = cfg.get('head_type', 'softmax')
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        for it in items:
            it['input_tensor'] = it['input_tensor'].to(device)
        for fold in range(n_folds):
            ckpt_path = os.path.join(ckpt_dir, f'fold{fold}.pth')
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"Checkpoint for fold {fold} not found: {ckpt_path}")
            model = GradeNet(cfg)
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            model.to(device)
            model.eval()
            model.float()
            with torch.set_grad_enabled(True):
                for it in items:
                    for m in methods:
                        it['fold_maps'][m].append(compute_model_cam(
                            model, it['input_tensor'], target_class=it['target_class'], method=m,
                            head_type=head_type, fundus_mask=it['fundus_mask']))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for s in splits:
            rows, keep = [], [it for it in items if it['split'] == s]
            for it in keep:
                r = it['row']
                cams = {}
                for m in methods:
                    avg = np.mean(it['fold_maps'][m], axis=0)
                    denom = avg.max() - avg.min()
                    if denom > 1e-8:
                        avg = (avg - avg.min()) / denom
                    cams[m] = (avg * it['fundus_mask'].astype(np.float32)).astype(np.float32)
                    os.makedirs(os.path.join(out_dirs[s], m), exist_ok=True)
                    ov = apply_cam_overlay(it['display_rgb'], cams[m], it['fundus_mask'], alpha=alpha)
                    cv2.imwrite(os.path.join(out_dirs[s], m, f"grade{int(r['class'])}_{r['id']}.png"),
                                cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
                rows.append({'display_rgb': it['display_rgb'], 'fundus_mask': it['fundus_mask'], 'cams': cams,
                             'y_true': int(r['y_true']), 'y_argmax': int(r['y_argmax']),
                             'y_recal': int(r['y_recal']), 'E': float(r['E'])})
            if rows:
                np.savez_compressed(
                    os.path.join(out_dirs[s], BOUNDARY_MAPS),
                    ids=np.array([str(it['row']['id']) for it in keep]), methods=np.array(methods),
                    display=np.stack([r['display_rgb'] for r in rows]).astype(np.uint8),
                    mask=np.stack([r['fundus_mask'] for r in rows]).astype(bool),
                    cams=np.stack([np.stack([r['cams'][m] for m in methods]) for r in rows]).astype(np.float16))
            blocks.append({'split': s, 'label': SITE_LABELS.get(s, s), 'rows': rows})

    notes = _boundary_notes(splits, cuts_csv, target, n_folds)
    fig_stem = None
    for b in blocks:
        with open(os.path.join(out_dirs[b['split']], 'xai_caption_notes.txt'), 'w') as fh:
            fh.write(notes)
        if b['rows']:
            fig_stem = os.path.join(out_dirs[b['split']], BOUNDARY_FIG)
            plot_xai_boundary_grid([b], methods, alpha, fig_stem)
        else:
            print(f"xai boundary: {b['split']}: no image, no one-site figure")
    joined = '__'.join(splits)
    if len(splits) > 1:
        comb_dir = os.path.join(xai_root, f'boundary_{joined}')
        os.makedirs(comb_dir, exist_ok=True)
        fig_stem = os.path.join(comb_dir, BOUNDARY_FIG)
        plot_xai_boundary_grid(blocks, methods, alpha, fig_stem)
        with open(os.path.join(comb_dir, 'xai_caption_notes.txt'), 'w') as fh:
            fh.write(notes)
    if fig_stem is None:
        raise RuntimeError(f'xai boundary: nothing to draw for {splits}')
    os.makedirs(os.path.join('results', 'figures'), exist_ok=True)
    dst = os.path.join('results', 'figures', f'xai_boundary_{joined}')
    for ext in ('.png', '.pdf'):
        shutil.copy2(fig_stem + ext, dst + ext)
    print(f'xai boundary: figure {fig_stem}.png/.pdf (copied to {dst}.png/.pdf)')
    return fig_stem


def _main(argv=None):
    """CLI for the boundary-error figure that needs no new config.yaml key (see the block comment)."""
    import argparse
    from types import SimpleNamespace
    ap = argparse.ArgumentParser(
        prog='python -m src.xai.grid',
        description='C9a external boundary-error CAM figure (xai_select=boundary_errors). Selects, per '
                    'external TEST split, one image per true grade 1-4 that argmax under-calls by one grade '
                    'and the all-DEV cut-points grade right; draws Original + the xai_methods CAMs. Writes '
                    'only to results/<phase>/<tag>/xai/boundary_*/ and results/figures/xai_boundary_*.')
    ap.add_argument('--tag', required=True, help='run tag, e.g. p3b_joint')
    ap.add_argument('--splits', default='ddr_test,messidor_test', help='comma-separated external TEST splits')
    ap.add_argument('--cuts_csv', default=DEFAULT_CUTS_CSV, help='recal_fitted.csv of recalibration_suite')
    ap.add_argument('--target', default='true', choices=('true', 'argmax'), help='CAM target class')
    ap.add_argument('--redraw', action='store_true', help='redraw figures from saved maps (CPU, no model)')
    ap.add_argument('--set', nargs='*', default=[], help='further config overrides k=v (as main.py --set)')
    a = ap.parse_args(argv)
    from src.utils.config import build_cfg
    from src.utils.seed import seed_everything
    args = SimpleNamespace(mode='xai', tag=a.tag, phase=None, inherit=None, base=None, set=a.set, fold=None,
                           members=None, kind=None, method=None, reference=None, design=None, csv=None)
    cfg = build_cfg(args)
    seed_everything(cfg['seed'])
    cfg.update({'xai_select': 'boundary_errors', 'xai_split': a.splits, 'xai_cuts_csv': a.cuts_csv,
                'xai_boundary_target': a.target, 'xai_boundary_redraw': bool(a.redraw)})
    return run_xai_boundary(cfg)


if __name__ == '__main__':
    _main()
