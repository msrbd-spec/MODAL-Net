#!/usr/bin/env bash
# collect_review2_outputs.sh - Review 2, run on the SERVER from the repo root after all R2 steps:
#
#     cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
#     bash review2_runs/collect_review2_outputs.sh
#
# Copies ONLY the files Claude needs into  review2_upload/<subfolder>/<file>.
# The subfolders are exactly the subfolders of review2_outputs/ on GitHub, so you can drag every subfolder of
# review2_upload/ into https://github.com/msrbd-spec/MODAL-Net/tree/main/review2_outputs (Add file -> Upload files).
# No zip. Only .csv, .json, .png and .txt. Nothing on the server is changed except review2_upload/ (rebuilt
# from scratch every run). Writes review2_upload/MISSING.txt (empty = everything found).
set -u

if [ ! -f main.py ] || [ ! -d results ]; then
  echo "ERROR: run this from the repo root (the folder with main.py and results/):"
  echo "       cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR"
  exit 1
fi

R=results/master/review2
UP=review2_upload
rm -rf "$UP" && mkdir -p "$UP" && : > "$UP/MISSING.txt"
n=0

take() {   # take <subfolder> <file> ... : copy each file into $UP/<subfolder>/
  local sub=$1 f; shift
  mkdir -p "$UP/$sub"
  for f in "$@"; do
    if [ -f "$f" ]; then
      cp -p "$f" "$UP/$sub/" && n=$((n + 1))
    else
      echo "MISSING: $f" | tee -a "$UP/MISSING.txt"
    fi
  done
}

take messidor_exams   $R/messidor_exams/messidor_exam_report.json $R/messidor_exams/messidor_files_found.csv \
                      $R/messidor_exams/messidor_exam_groups.csv
take head_ranking     $R/head_ranking/head_ranking_summary.csv $R/head_ranking/head_ranking_draws.csv \
                      $R/head_ranking/head_ranking_notes.csv
take loso_s6_s10      $R/loso_s6_s10/loso_winners.csv $R/loso_s6_s10/loso_arms.csv
take shift_single_fold $R/shift_single_fold/shift_decomposition.csv $R/shift_single_fold/shift_decomposition_contrasts.csv \
                      $R/shift_single_fold/shift_decomposition_notes.csv $R/shift_single_fold/fig_shift_decomposition.png
for d in recal_r1_exam recal_unseen_exam; do
  take $d $R/$d/recal_summary.csv $R/$d/recal_compare.csv $R/$d/recal_notes.csv \
          $R/$d/ordinal_discrimination.csv $R/$d/binary_operating_points.csv
done
take audit_counts     $R/audit_counts/audit_draw_counts.csv $R/audit_counts/audit_count_summary.csv
take grade1_nodr      $R/grade1_nodr/grade1_nodr.csv
take eyepacs_subset   $R/eyepacs_subset/eyepacs_subset_p3b_joint.json $R/eyepacs_subset/eyepacs_subset_counts_p3b_joint.csv \
                      $R/eyepacs_subset/eyepacs_subset_p3b_joint.csv
take logs             review2_runs/bundle_verify.txt
for f in outputs/review2/*.txt; do take logs "$f"; done

# GitHub web upload limit is 25 MB per file
big=$(find "$UP" -type f -size +24M)
[ -n "$big" ] && { echo "TOO LARGE for the web upload (tell Claude):"; echo "$big" | tee -a "$UP/MISSING.txt"; }

echo
echo "collected $n files into $(pwd)/$UP  ($(du -sh "$UP" | cut -f1))"
if [ -s "$UP/MISSING.txt" ]; then
  echo "SOME FILES MISSING (see $UP/MISSING.txt). Upload what is there and tell Claude the MISSING lines."
else
  echo "ALL FILES FOUND. Next: WinSCP the folder $UP to the PC, then upload (RUNBOOK step U)."
fi
