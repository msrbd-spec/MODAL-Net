#!/usr/bin/env bash
# collect_review1_outputs.sh - Review 1, run on the SERVER from the repo root after Parts 2 and 3:
#
#     cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
#     bash review1_runs/collect_review1_outputs.sh
#
# Copies every Review-1 output the paper needs, with the same relative paths, into
#     review1_stage/paper_inputs/...            (the server's own paper_inputs/ folder is NOT touched)
# writes review1_stage/paper_inputs/MISSING_REVIEW1.txt (every path that was not found, marked REQUIRED or
# OPTIONAL, plus files skipped because they are too large), and zips it to
#     paper_inputs_review1.zip                  (inside the zip every path starts with paper_inputs/)
# Not copied: recal_draws.csv, head_preds/, features, prediction .npz files, checkpoints (large and not needed).
# Only small files: a file above MAX_MB (default 90 MB, GitHub refuses > 100 MB) is listed, not copied.
# Re-running is safe: the stage folder and the zip are rebuilt from scratch every time.
set -u

ROOT=$(pwd)
STAGE=review1_stage
DEST="$STAGE/paper_inputs"
ZIP=paper_inputs_review1.zip
MISS="$DEST/MISSING_REVIEW1.txt"
MAX_MB=${MAX_MB:-90}
NPZ_MAX_MB=${NPZ_MAX_MB:-25}            # the only .npz taken: the saved CAM maps of the C9a figure (redraw)
PY="$ROOT/env/bin/python"
[ -x "$PY" ] || PY=python3

if [ ! -f main.py ] || [ ! -d results ]; then
  echo "ERROR: run this from the repo root (the folder with main.py and results/):"
  echo "       cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR"
  exit 1
fi

rm -rf "$STAGE" "$ZIP" && mkdir -p "$DEST" && : > "$MISS"
CLASS=REQUIRED                          # set before each block: REQUIRED or "OPTIONAL (<why>)"

_copy() {   # _copy <file> <max MB>: copy with its relative path, unless it is too large
  local f=$1 max=$2 kb
  kb=$(du -k "$f" | cut -f1)
  if [ "$kb" -gt $((max * 1024)) ]; then
    echo "WARNING: too large, not copied: $f ($((kb / 1024)) MB > $max MB)"
    echo "TOO LARGE (not copied, $((kb / 1024)) MB): $f" >> "$MISS"
    return 0
  fi
  cp --parents -p "$f" "$DEST/"
}

take() {    # take <path-or-glob> ... : copy every match (files, or every file below a folder); note if absent
  local p f found g
  for p in "$@"; do
    found=0
    for f in $p; do
      if [ -f "$f" ]; then
        _copy "$f" "$MAX_MB"; found=1
      elif [ -d "$f" ]; then
        while IFS= read -r g; do _copy "$g" "$MAX_MB"; found=1; done < <(find "$f" -type f \
          ! -name 'recal_draws.csv' ! -name '*.npz' ! -name '*.npy' ! -name '*.pth' ! -name '*.pt' \
          ! -path '*/head_preds/*' ! -path '*/features/*' ! -path '*/__pycache__/*' | sort)
      fi
    done
    if [ "$found" = 0 ]; then
      echo "WARNING: not found [$CLASS]: $p"
      echo "MISSING $CLASS: $p" >> "$MISS"
    fi
  done
}

take_npz() {  # take_npz <glob>: small .npz files only (NPZ_MAX_MB); note if absent
  local p=$1 f found=0
  for f in $p; do [ -f "$f" ] && { _copy "$f" "$NPZ_MAX_MB"; found=1; }; done
  if [ "$found" = 0 ]; then echo "WARNING: not found [$CLASS]: $p"; echo "MISSING $CLASS: $p" >> "$MISS"; fi
}

RECAL_FILES="recal_summary.csv recal_compare.csv recal_fitted.csv recal_notes.csv prevalence_estimates.csv
  binary_operating_points.csv ordinal_discrimination.csv indist_control.csv aptos_dup_sensitivity.csv
  fewshot_head_draws.csv fewshot_head_lambda.csv"
take_recal_dir() {   # take_recal_dir <dir> [nohead]: the suite's small CSVs + figures (never recal_draws.csv)
  local d=$1 x
  if [ ! -d "$d" ]; then          # whole folder absent: one line instead of one per file
    echo "WARNING: not found [$CLASS]: folder $d/"; echo "MISSING $CLASS: folder $d/" >> "$MISS"; return 0
  fi
  for x in $RECAL_FILES; do
    case "${2:-}:$x" in nohead:fewshot_head_*) continue ;; esac
    take "$d/$x"
  done
  take "$d/figures/*.png" "$d/figures/*.pdf"
}

# ---------------------------------------------------------------- 0. code check and run logs
CLASS=REQUIRED
take review1_runs/bundle_verify.txt
take "outputs/review1/*.txt"

# ---------------------------------------------------------------- Part 2 (CPU)
# C1a leave-one-site-out selection (+ the WINNER.txt files it compares with)
take results/master/loso_selection/loso_winners.csv results/master/loso_selection/loso_arms.csv \
     results/master/loso_selection/phase_tables \
     results/phase2b_preprocess/WINNER.txt results/phase3b_joint/WINNER.txt
# C7a label-shift diagnostics
take results/master/ls_diag/ls_diagnostics.csv results/master/ls_diag/em_starts.csv \
     results/master/ls_diag/class_conditional.csv results/master/ls_diag/prior_vectors.csv \
     results/master/ls_diag/ls_notes.csv
# C3a C4a C4b C5a C6a C7b recalibration suite (+ few-label head with all-DEV reference)
take_recal_dir results/master/recal_r1
# C2a gap decomposition, C4c confusion-matrix figure
take results/master/gap_decomposition.csv
take results/figures/figS_confusion_recal.png results/figures/figS_confusion_recal.pdf

# ---------------------------------------------------------------- Part 3 (GPU)
# C9a external boundary-error CAMs (R-optional result, but the step is always run)
CLASS="OPTIONAL (C9a XAI job)"
take "results/phase*/p3b_joint/xai/boundary_*/xai_selection.csv" \
     "results/phase*/p3b_joint/xai/boundary_*/xai_boundary_candidates.csv" \
     "results/phase*/p3b_joint/xai/boundary_*/xai_caption_notes.txt" \
     "results/phase*/p3b_joint/xai/boundary_*/fig_xai_boundary.png" \
     "results/phase*/p3b_joint/xai/boundary_*/fig_xai_boundary.pdf" \
     "results/phase*/p3b_joint/xai/boundary_*/*/*.png" \
     "results/figures/xai_boundary_*.png" "results/figures/xai_boundary_*.pdf" \
     outputs/xai/p3b_joint_boundary.txt
take_npz "results/phase*/p3b_joint/xai/boundary_*/xai_boundary_maps.npz"

# C1c SUSTech-SYSU (counts only from splits/, never the per-image split files)
CLASS="OPTIONAL (C1c SUSTech-SYSU)"
take splits/external/summary_sustech.csv splits/external/exclusions_sustech.csv splits/external/manifest.json \
     results/phase0_protocol/audit/duplicates_external_sustech.csv \
     "results/phase*/p3b_joint/target_adapt/bn/summary_sustech.csv" \
     "results/phase*/p3b_joint/target_adapt/bn/adapt_log_sustech.csv" \
     "results/phase*/p3b_joint/features/reproduction_check_sustech.csv" \
     "outputs/sustech/*.txt"
take_recal_dir results/master/recal_unseen

# C1b only if the LOSO result asked for it (stage-3 or stage-5 winner changed)
CLASS="OPTIONAL (C1b, only if loso_winners.csv showed a different winner)"
take_recal_dir results/master/recal_loso nohead
if ls -d results/phase3b_joint_loso/*/ >/dev/null 2>&1; then
  for R in results/phase3b_joint_loso/*/; do
    R=${R%/}; T=$(basename "$R")
    take "$R/summary.csv" "$R/metrics_long.csv" "$R/per_class.csv" "$R/binary.csv" "$R/calibration.csv" \
         "$R/cutpoints.csv" "checkpoints/$T/config_snapshot.yaml"
  done
fi
ls outputs/c1b/*.txt >/dev/null 2>&1 && take "outputs/c1b/*.txt"

# ---------------------------------------------------------------- zip
n=$(find "$DEST" -type f ! -name MISSING_REVIEW1.txt | wc -l | tr -d ' ')
m=$(grep -c . "$MISS" || true)
[ "$m" = 0 ] && echo "none" > "$MISS"
( cd "$STAGE" && "$PY" -m zipfile -c "$ROOT/$ZIP" paper_inputs/ ) || {
  echo "ERROR: zip failed. Plan B: tar czf paper_inputs_review1.tgz -C $STAGE paper_inputs"; exit 1; }
echo
echo "----- MISSING_REVIEW1.txt -----"
cat "$MISS"
echo "-------------------------------"
echo "collected $n files, $m missing/skipped -> $(du -h "$ZIP" | cut -f1)  $ROOT/$ZIP"
