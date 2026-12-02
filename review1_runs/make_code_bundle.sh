#!/usr/bin/env bash
# make_code_bundle.sh - Review 1, run on the MAC from the MODAL-Net folder:
#
#     cd /Users/meheraj/Documents/MODAL-Net
#     bash review1_runs/make_code_bundle.sh
#
# Packs exactly the 27 changed / new code files of Review 1 (Parts 2 and 3) into
#     review1_runs/review1_code.tgz   (paths relative to MODAL-Net/, e.g. tools/loso_selection.py)
#     review1_runs/review1_code.md5   (one line per file: "<md5>  <path>", md5sum format)
# Code only: never results/, splits/, checkpoints/, datasets/ or paper/.
# Each file is also compared with the version Claude tested (list below). A difference is only a WARNING:
# it means the Mac file is not the tested one (tell Claude before you go on).
set -u

# md5 of the tested version + path (2026-11-30). The file list of the bundle is taken from here.
TESTED="
755815cc4d5beee69ecdfd8b38922dc2  configs/config.yaml
6db3a35ee6792243cb0fe4e03d7c1a24  main.py
07142e4be0f232bccf76be8684807520  src/data/external.py
82eabc03343fb4d92fc1fad4cd8a93b6  tests/conftest.py
5aa318895c37f749f5b2a0b92ce2f46b  src/evaluation/cutpoints.py
2beb35633c2552a603040eb1fd06ee0a  src/evaluation/evaluate.py
b4751c4d01ba74f89544cc400deec288  src/evaluation/figures.py
b63aa522ce04e7f88c4199c803c74c9a  src/evaluation/label_shift.py
f93da9ede28f3d5ab0ee652682aa24fc  src/evaluation/tables.py
e0ed4bda962ea79378bb949f84f1631d  src/evaluation/target_adapt.py
64790f46c67fd27662dcee070660251f  src/utils/config.py
c7a166c38d75330a10bbfcce4f25b133  src/xai/grid.py
708fbeb142104af1a4b80243b64a0fda  tests/test_external_sustech.py
a9a918ca8dfa45927dc6bc3b97f72c2a  tests/test_fewshot_head_r1.py
7664e9727c0392c28751c1459fb1815c  tests/test_gap_decomposition.py
a1f0793fd31cd9ea7a5a412f719f6a3b  tests/test_label_shift_diag.py
1aa4b47fce3a4b827541f1b68d42707a  tests/test_loso_selection.py
7292cf2d5528d0df6cfb0994b45b5643  tests/test_paper_fig_confusion_recal.py
4ad048a3e1888c39ab7924e4833d4329  tests/test_recal_r1.py
cae12a830bfcc809ada072808c29c189  tests/test_xai.py
273f6211f2031ea7bf0398253810b984  tools/adaptation_curve.py
fe5aee9dc13d191cecb8ab78c0121345  tools/dedup_audit.py
156446aef91756e2c560cfb5b0fe9321  tools/fewshot_head.py
253f1232f63c086374c53004f8bd6397  tools/gap_decomposition.py
8f3f827e02ec6fe3e45dee3475566a41  tools/label_shift_diagnostics.py
983e403b2484ccc33d3b606a868618f6  tools/loso_selection.py
5c92bb5c079bfad5076bb3a0b68f2697  tools/paper_fig_confusion_recal.py
16e54295af3df664ca609e3e17e96e83  tools/recalibration_suite.py
"
FILES=$(printf '%s\n' "$TESTED" | awk 'NF == 2 {print $2}')
N_EXPECTED=$(printf '%s\n' "$FILES" | grep -c .)

OUT_DIR=review1_runs
TGZ="$OUT_DIR/review1_code.tgz"
MD5="$OUT_DIR/review1_code.md5"

if [ ! -f main.py ] || [ ! -d tools ] || [ ! -d "$OUT_DIR" ]; then
  echo "ERROR: run this from the MODAL-Net folder (it must hold main.py, tools/ and review1_runs/):"
  echo "       cd /Users/meheraj/Documents/MODAL-Net && bash review1_runs/make_code_bundle.sh"
  exit 1
fi

# bare md5 hash of one file: md5sum (Linux, or coreutils on the Mac) or md5 -r (macOS)
if command -v md5sum >/dev/null 2>&1; then
  md5_of() { md5sum "$1" | awk '{print $1}'; }
elif command -v md5 >/dev/null 2>&1; then
  md5_of() { md5 -r "$1" | awk '{print $1}'; }
else
  echo "ERROR: neither md5sum nor md5 found"; exit 1
fi

missing=0
for f in $FILES; do
  [ -f "$f" ] || { echo "ERROR: file not found: $f"; missing=$((missing + 1)); }
done
if [ "$missing" -gt 0 ]; then
  echo "ERROR: $missing file(s) missing. Nothing was written. Copy the Review-1 code to the Mac first."
  exit 1
fi

# 1. md5 list, always in md5sum format (hash, two spaces, path), whatever tool made it
: > "$MD5.tmp"
ndiff=0
for f in $FILES; do
  h=$(md5_of "$f")
  printf '%s  %s\n' "$h" "$f" >> "$MD5.tmp"
  t=$(printf '%s\n' "$TESTED" | awk -v p="$f" 'NF == 2 && $2 == p {print $1}')
  if [ "$h" != "$t" ]; then
    echo "WARNING: $f differs from the version Claude tested (tested $t, this Mac $h)"
    ndiff=$((ndiff + 1))
  fi
done
mv "$MD5.tmp" "$MD5"

# 2. tar without macOS metadata (so GNU tar on the server prints no extended-header warnings)
rm -f "$TGZ"
export COPYFILE_DISABLE=1
# shellcheck disable=SC2086
if ! tar --no-mac-metadata --no-xattrs -czf "$TGZ" $FILES 2>/dev/null; then
  rm -f "$TGZ"
  # shellcheck disable=SC2086
  tar -czf "$TGZ" $FILES || { echo "ERROR: tar failed"; exit 1; }
fi

# 3. checks
n_tar=$(tar -tzf "$TGZ" | grep -v '/$' | grep -c .)
n_md5=$(grep -c . "$MD5")
echo "bundle:   $TGZ ($n_tar files, $(du -h "$TGZ" | cut -f1))"
echo "md5 list: $MD5 ($n_md5 lines)"
if [ "$n_tar" != "$N_EXPECTED" ] || [ "$n_md5" != "$N_EXPECTED" ]; then
  echo "ERROR: expected $N_EXPECTED files in both, found tar=$n_tar md5=$n_md5"
  exit 1
fi
if [ "$ndiff" -gt 0 ]; then
  echo "DONE WITH WARNINGS: $ndiff of $N_EXPECTED files differ from the tested versions (see above). Tell Claude."
  exit 0
fi
echo "OK: $N_EXPECTED files packed; all identical to the versions Claude tested."
