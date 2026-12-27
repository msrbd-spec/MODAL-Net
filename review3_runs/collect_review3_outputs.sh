#!/usr/bin/env bash
# collect_review3_outputs.sh - Review 3, run on the SERVER from the repo root after all R3 steps:
#
#     cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
#     bash review3_runs/collect_review3_outputs.sh
#
# Copies ONLY the files Claude needs into  review3_upload/<subfolder>/<file>.
# The subfolders are exactly the subfolders of review3_outputs/ on GitHub, so you can drag every subfolder of
# review3_upload/ into https://github.com/msrbd-spec/MODAL-Net/tree/main/review3_outputs (Add file -> Upload files).
# No zip. Only .csv, .json, .yaml and .txt. Nothing on the server is changed except review3_upload/ (rebuilt from
# scratch every run). Writes review3_upload/MISSING.txt (empty = everything found).
set -u

if [ ! -f main.py ] || [ ! -d results ]; then
  echo "ERROR: run this from the repo root (the folder with main.py and results/):"
  echo "       cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR"
  exit 1
fi

R=results/master/review3
UP=review3_upload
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

take messidor_clean $R/messidor_clean/messidor_test_clean.csv $R/messidor_clean/messidor_clean_report.json
for d in recal_r1_exam_clean recal_unseen_exam_clean; do
  take $d $R/$d/recal_summary.csv $R/$d/recal_compare.csv $R/$d/recal_notes.csv \
          $R/$d/ordinal_discrimination.csv $R/$d/binary_operating_points.csv
done
take logs review3_runs/bundle_verify.txt
for f in outputs/review3/*.txt; do take logs "$f"; done

# --- reproducibility (for the public repository; no run needed, only copies) ---------------------------
# The splits/ files in git are the small synthetic files of the first commit; the real ones are only here.
# Split CSVs are written WITHOUT the image path and grade columns (id_code and group only), so no server path
# and no dataset label is published.
RP="$UP/reproducibility"
take reproducibility/splits splits/aptos_folds.json splits/messidor_dev_ids.json splits/messidor_test_ids.json
env/bin/python - "$RP" <<'PY'
import glob, os, shutil, sys
import pandas as pd
rp = sys.argv[1]
ext, spl = os.path.join(rp, 'splits_external'), os.path.join(rp, 'splits')
os.makedirs(ext, exist_ok=True); os.makedirs(spl, exist_ok=True)
miss = open(os.path.join(os.path.dirname(rp), 'MISSING.txt'), 'a')
files = sorted(glob.glob('splits/external/*.csv') + glob.glob('splits/external/*.json'))
if not files:
    print('MISSING: splits/external/*.csv'); miss.write('splits/external/*.csv\n')
for f in files:
    b = os.path.basename(f)
    if b.endswith('.json'):
        shutil.copy2(f, ext); print(f'reproducibility: {f} (copied)'); continue
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    if 'path' in d.columns:
        d = d[[c for c in ('id_code', 'group') if c in d.columns]]
    d.to_csv(os.path.join(ext, b), index=False)
    print(f'reproducibility: {f} -> {len(d)} rows, columns {list(d.columns)}')
t = 'datasets/APTOS_19/test.csv'
if os.path.isfile(t):
    d = pd.read_csv(t, dtype=str, keep_default_na=False)
    col = 'id_code' if 'id_code' in d.columns else d.columns[0]
    d[[col]].rename(columns={col: 'id_code'}).to_csv(os.path.join(spl, 'aptos_test_ids.csv'), index=False)
    print(f'reproducibility: {t} -> aptos_test_ids.csv ({len(d)} ids, column {col})')
else:
    print(f'MISSING: {t}'); miss.write(t + '\n')
PY
for f in checkpoints/p3b_joint_on_*/config_snapshot.yaml; do
  if [ -f "$f" ]; then
    t=$(basename "$(dirname "$f")"); mkdir -p "$RP/configs"; cp -p "$f" "$RP/configs/$t.yaml" && n=$((n + 1))
  else
    echo "MISSING: checkpoints/p3b_joint_on_*/config_snapshot.yaml" | tee -a "$UP/MISSING.txt"
  fi
done
if grep -rl "/home/" "$RP" >/dev/null 2>&1; then
  echo "WARNING: a server path (/home/...) is inside these files (tell Claude before uploading):"
  grep -rl "/home/" "$RP" | tee -a "$UP/MISSING.txt"
fi

# GitHub web upload limit is 25 MB per file
big=$(find "$UP" -type f -size +24M)
[ -n "$big" ] && { echo "TOO LARGE for the web upload (tell Claude):"; echo "$big" | tee -a "$UP/MISSING.txt"; }

echo
n=$(find "$UP" -type f ! -name MISSING.txt | wc -l)
echo "collected $n files into $(pwd)/$UP  ($(du -sh "$UP" | cut -f1))"
if [ -s "$UP/MISSING.txt" ]; then
  echo "SOME FILES MISSING (see $UP/MISSING.txt). Upload what is there and tell Claude the MISSING lines."
else
  echo "ALL FILES FOUND. Next: WinSCP the folder $UP to the PC, then upload (RUNBOOK step U)."
fi
