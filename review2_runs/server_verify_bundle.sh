#!/usr/bin/env bash
# server_verify_bundle.sh - Review 2, run on the SERVER from the repo root, AFTER
#     tar xzf review2_runs/review2_code.tgz
#
#     cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
#     bash review2_runs/server_verify_bundle.sh
#
# Checks every file listed in review2_runs/review2_code.md5 against its md5 (like md5sum -c). Accepts the
# md5sum format ("<md5>  <path>" or "<md5> *<path>"), the macOS `md5 -r` format ("<md5> <path>") and the
# macOS `md5` format ("MD5 (<path>) = <md5>"); Windows line endings are ignored. Then byte-compiles every
# listed .py file with the server Python (env/bin/python), which catches code that Python 3.9 cannot read.
# Writes the report to review2_runs/bundle_verify.txt. Exit code 0 = all good, 1 = something failed.
# Usage: bash review2_runs/server_verify_bundle.sh [md5_file]   (default: review2_code.md5 next to this script)
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
LIST=${1:-"$HERE/review2_code.md5"}
REPORT="$HERE/bundle_verify.txt"
PY=env/bin/python
[ -x "$PY" ] || PY=python3

if [ ! -f "$LIST" ]; then
  echo "ERROR: md5 list not found: $LIST (copy the whole review2_runs folder to the repo root)"; exit 1
fi
if ! command -v md5sum >/dev/null 2>&1; then
  echo "ERROR: md5sum not found on this machine"; exit 1
fi

ok=0; bad=0; miss=0; nline=0
: > "$REPORT.tmp"
while IFS= read -r line || [ -n "$line" ]; do
  line=${line%$'\r'}                       # Windows line ending
  [ -z "${line// /}" ] && continue
  case "$line" in
    MD5\ \(*\)\ =\ *)                      # macOS md5:  MD5 (path) = hash
      want=${line##* = }; f=${line#MD5 (}; f=${f% = *}; f=${f%)} ;;
    *)                                     # md5sum / md5 -r:  hash  path | hash *path | hash path
      want=${line%% *}; f=${line#* }; f=${f# }; f=${f#\*} ;;
  esac
  want=$(printf '%s' "$want" | tr 'A-F' 'a-f')
  nline=$((nline + 1))
  if [ ! -f "$f" ]; then
    echo "$f: MISSING" | tee -a "$REPORT.tmp"; miss=$((miss + 1)); continue
  fi
  got=$(md5sum "$f" | awk '{print $1}')
  if [ "$got" = "$want" ]; then
    echo "$f: OK" >> "$REPORT.tmp"; ok=$((ok + 1))
  else
    echo "$f: FAILED (expected $want, found $got)" | tee -a "$REPORT.tmp"; bad=$((bad + 1))
  fi
done < "$LIST"

# byte-compile the listed Python files with the server interpreter (Python 3.9 syntax check)
pyfail=0
pyfiles=$(grep -o '[^ *()]*\.py' "$LIST" | sort -u)
for f in $pyfiles; do
  [ -f "$f" ] || continue
  if ! out=$("$PY" -m py_compile "$f" 2>&1); then
    echo "$f: DOES NOT COMPILE with $("$PY" -V 2>&1): $out" | tee -a "$REPORT.tmp"; pyfail=$((pyfail + 1))
  fi
done

{
  echo "server_verify_bundle: $(date '+%Y-%m-%d %H:%M') in $(pwd)"
  echo "list: $LIST ($nline files); python: $("$PY" -V 2>&1)"
  echo "OK $ok, FAILED $bad, MISSING $miss, not compiling $pyfail"
  cat "$REPORT.tmp"
} > "$REPORT"
rm -f "$REPORT.tmp"

if [ "$nline" -eq 0 ]; then
  echo "ERROR: $LIST holds no file lines"; exit 1
fi
if [ "$bad" -eq 0 ] && [ "$miss" -eq 0 ] && [ "$pyfail" -eq 0 ]; then
  echo "BUNDLE OK: all $ok files match $(basename "$LIST") and compile with $("$PY" -V 2>&1) (report: $REPORT)"
  exit 0
fi
echo "BUNDLE NOT OK: $bad failed, $miss missing, $pyfail not compiling (report: $REPORT). Do not run anything; tell Claude."
exit 1
