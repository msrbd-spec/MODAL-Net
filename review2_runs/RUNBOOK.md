# Review 2 — server runbook (CPU only, no GPU)

Written 2026-12-13 for the owner. Follow it from top to bottom and tick each box.

- Every command is copy-paste. Server paths are relative to the repo root.
- **No GPU job is needed.** Every Review-2 step reads saved predictions or features and runs on the CPU, like the Review-1 CPU steps (`env/bin/python ...` inside tmux).
- Every step writes to a **new** folder `results/master/review2/...`. Nothing of Review 1 or earlier is overwritten.
- After each step there is a check. If a check fails: stop that step, do not improvise, and send Claude the last 30 lines of its log (`tail -30 outputs/review2/<log>.txt`).
- Results go to GitHub as plain files (CSV, JSON, PNG, TXT). **No zip.**

| Where | Folder |
|---|---|
| Mac repo | `/Users/meheraj/Documents/MODAL-Net` |
| Server repo root | `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` |
| This folder | `MODAL-Net/review2_runs/` (Mac) = `DR/review2_runs/` (server) |
| Upload target | GitHub `msrbd-spec/MODAL-Net`, branch `main`, folder `review2_outputs/` |

**Files in this folder**

| File | Run where | What it does |
|---|---|---|
| `RUNBOOK.md` | read | this guide |
| `review2_code.tgz` | server | the 9 new or changed code files (tested by Claude) |
| `review2_code.md5` | server | md5 of those 9 files |
| `review2_base.md5` | server | md5 of the 16 server files the new code was built on (checked **before** unpacking) |
| `server_verify_bundle.sh` | server | checks files against an md5 list and that Python 3.9 compiles them |
| `check_review2.py` | server | quick checks after the runs (reads CSVs only) |
| `collect_review2_outputs.sh` | server | copies only the needed result files into `review2_upload/` |

**What changed in the code** (all old behaviour is unchanged unless the new option is given)

| File | Change |
|---|---|
| `tools/loso_selection.py` | stages 6 and 10 added; a training-source site of the stage reference is dropped from that stage's selection sites |
| `tools/recalibration_suite.py` | new option `--group_override ds=file.csv` (bootstrap clusters from a file) |
| `tools/shift_decomposition.py` | new option `--target_pred single_fold` |
| `tools/review2_messidor_exams.py` | new: Messidor-2 examination groups |
| `tools/review2_head_ranking.py` | new: C-index and referable AUROC after head fine-tuning |
| `tools/review2_audit_counts.py` | new: grade counts of the few-label draws |
| `tools/review2_grade1_nodr.py` | new: P(grade 1) of no-DR images, ensemble vs single model |
| `tools/review2_eyepacs_subset.py` | new: the exact EyePACS training list and counts |
| `tests/test_review2_tools.py` | new: 10 tests for all of the above |

**Progress overview**

- [ ] S1–S5 Preparation (≈ 20–30 min, tests included)
- [ ] R2-1 … R2-4 quick steps (≈ 2 min, one after the other)
- [ ] R2-5 … R2-9 long steps, **in parallel** in four tmux windows (≈ 1 h wall clock)
- [ ] R2-10 check, C1 collect, U1–U3 upload (≈ 15 min)

**What can run in parallel, what must wait**

```
S1 → S2 → S3 → S4 → S5 (tests)
                         └→ R2-1 (Messidor exams, 10 s)   ← must finish first: R2-5, R2-7, R2-8 read its file
                              └→ R2-2, R2-3, R2-4 (seconds, window 0, one after the other)
                              └→ start together:
                                   window 1: R2-5 head ranking      (10–30 min)
                                   window 2: R2-9 LOSO stages 6, 10  (10–30 min) → then R2-6 shift single-fold (5–15 min)
                                   window 3: R2-7 recalibration, exam clusters, 4 models (30–60 min)
                                   window 4: R2-8 recalibration, exam clusters, with SUSTech (30–60 min)
                         all done → R2-10 check → C1 collect → U1–U3 upload
```

---

## S. Preparation

### S1 — Mac → PC → server: copy this folder (≈ 5 min)

- [ ] Copy the whole `MODAL-Net/review2_runs/` folder from the Mac to the PC (as you did for Review 1).
- [ ] WinSCP: right panel `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR`. Drag the folder `review2_runs` into it.
  Result: `DR/review2_runs/review2_code.tgz`, `DR/review2_runs/RUNBOOK.md`, ...
- Copy code only. **Never copy `results/`, `splits/`, `checkpoints/` or `paper_inputs/` from the Mac or PC to the server.**

### S2 — Server: log in, tmux, log folder (≈ 1 min)

- [ ] Log in, then:
  ```bash
  cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  tmux new -s r2          # later: tmux attach -t r2
  mkdir -p outputs/review2 results/master/review2
  ```
  New tmux window: `Ctrl-b c`. Switch: `Ctrl-b n` (next) or `Ctrl-b 0` … `Ctrl-b 4`. Leave tmux running: `Ctrl-b d`.
  **In every new window paste these two lines first:**
  ```bash
  cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  ```

### S3 — Server: are the Review-1 inputs still there? (≈ 10 s)

- [ ] Run:
  ```bash
  ls results/phase3b_joint/p3b_joint/{oof.npz,predictions_aptos_test.npz,config.yaml,features/head.npz}
  ls results/phase3b_joint/p3b_joint/predictions_{messidor,ddr,deepdrid,idrid,sustech}_{dev,test}.npz
  ls results/master/recal_r1/{recal_summary.csv,recal_compare.csv,fewshot_head_draws.csv} results/master/recal_r1/head_preds | head -5
  ls results/master/recal_unseen/{recal_summary.csv,recal_draws.csv,fewshot_head_draws.csv} results/master/recal_unseen/head_preds | head -5
  ls -d results/phase4j_label_loss results/phase10_ms_ddr results/phase10_ms_deepdrid
  ls splits/external/messidor_{dev,test}.csv datasets/EyePACS/trainLabels.csv/trainLabels.csv
  ```
- Expected: every `ls` prints names, no `No such file`.
- Anything missing → stop and tell Claude which line.

### S4 — Server: check, back up, unpack, verify (≈ 2 min)

- [ ] **a. The server code is the version Claude built on** (before unpacking!):
  ```bash
  sed -i 's/\r$//' review2_runs/*.sh review2_runs/*.md5
  bash review2_runs/server_verify_bundle.sh review2_runs/review2_base.md5 2>&1 | tee outputs/review2/s4a_base_check.txt
  ```
  Expected last line: `BUNDLE OK: all 16 files match review2_base.md5 and compile with Python 3.9...`
  `FAILED` for a file → stop, send Claude `outputs/review2/s4a_base_check.txt` (the server has a different version of that file).
- [ ] **b. Back up the three files that will be replaced:**
  ```bash
  tar czf review2_runs/backup_before_review2.tgz tools/loso_selection.py tools/recalibration_suite.py tools/shift_decomposition.py && ls -l review2_runs/backup_before_review2.tgz
  ```
  (To undo later: `tar xzf review2_runs/backup_before_review2.tgz`.)
- [ ] **c. Unpack and verify:**
  ```bash
  tar xzf review2_runs/review2_code.tgz
  bash review2_runs/server_verify_bundle.sh 2>&1 | tee outputs/review2/s4c_bundle_check.txt
  ```
  Expected last line: `BUNDLE OK: all 9 files match review2_code.md5 and compile with Python 3.9...`
  `BUNDLE NOT OK` → do not run anything; send Claude `review2_runs/bundle_verify.txt`.

### S5 — Server: tests (≈ 5–15 min)

- [ ] Run:
  ```bash
  env/bin/python -m pytest -q -p no:warnings tests/test_review2_tools.py tests/test_loso_selection.py tests/test_shift_decomposition.py tests/test_fewshot_head_r1.py tests/test_recal_r1.py tests/test_recalibration.py 2>&1 | tee outputs/review2/s5_tests.txt | tail -5
  ```
- Expected last line: `61 passed in ...` (the count may differ by a few; **no** `failed` / `error`).
- A failure → stop; send `tail -40 outputs/review2/s5_tests.txt`.
- The tests run in temporary folders; they never touch `results/` or `splits/`.

---

## R. Runs

### R2-1 — Messidor-2 examination groups (window 0, ≈ 10 s). **Run this first.**

- [ ] Run:
  ```bash
  env/bin/python tools/review2_messidor_exams.py 2>&1 | tee outputs/review2/r2_1_messidor_exams.txt
  ```
- Expected (numbers will differ):
  ```
  images 1744 (DEV 349, TEST 1395); id formats {...}
  split-file groups: {'dev': ..., 'test': ...} (all singletons: ...)
  MODE exam_file (...) : ... groups ...        or        MODE heuristic: ... groups ...
  written: results/master/review2/messidor_exams/messidor_exam_groups.csv, messidor_exam_report.json, messidor_files_found.csv
  ```
- Both modes are fine; do not change anything. (`exam_file` = an examination list was found next to `messidor_data.csv`; `heuristic` = none was found and images were paired by file name. Claude decides how to report it.)
- **Optional, only if you have the official Messidor-2 examination list** (`messidor-2.csv` or `.xls` from ADCIS, two image names per row): put it in `datasets/Messidor_2/` and run R2-1 again. It is picked up automatically.

### R2-2 — Grade counts of the few-label draws (window 0, ≈ 10 s)

- [ ] Run:
  ```bash
  env/bin/python tools/review2_audit_counts.py --tags p3b_joint --datasets messidor,ddr,deepdrid,idrid,sustech --recal_draws results/master/recal_unseen/recal_draws.csv --head_draws results/master/recal_unseen/fewshot_head_draws.csv --out_dir results/master/review2/audit_counts 2>&1 | tee outputs/review2/r2_2_audit_counts.txt
  ```
- Expected end: `joined methods: ['fewshot_plain', 'fewshot_shrink', 'fewshot_g14', 'fewshot_head_ft']` and `written: results/master/review2/audit_counts/audit_draw_counts.csv (400 rows), audit_count_summary.csv (20 rows)`.

### R2-3 — Grade-1 probability of no-DR images (window 0, ≈ 10 s)

- [ ] Run:
  ```bash
  env/bin/python tools/review2_grade1_nodr.py --tags p3b_joint,p10d_ce,p10q_ce --out results/master/review2/grade1_nodr/grade1_nodr.csv 2>&1 | tee outputs/review2/r2_3_grade1_nodr.txt
  ```
- Expected end: a table with rows `aptos_oof`, `aptos_test`, `messidor_dev`, ..., then `written: results/master/review2/grade1_nodr/grade1_nodr.csv (... rows)`.

### R2-4 — EyePACS training list (window 0, ≈ 30 s)

- [ ] Run:
  ```bash
  env/bin/python tools/review2_eyepacs_subset.py --tags p3b_joint --check_images --out_dir results/master/review2/eyepacs_subset 2>&1 | tee outputs/review2/r2_4_eyepacs_subset.txt
  ```
- Expected: one line `{"tag": "p3b_joint", "joint_eyepacs": true, "seed": ..., "eyepacs_max": 20000, ... "rows_subset": 20000, ..., "images_found_on_disk": 20000}` and `written to results/master/review2/eyepacs_subset`.
- `images_found_on_disk` below 20000 → continue, but tell Claude the number.

### Long steps: open four more tmux windows (`Ctrl-b c` four times; paste the two login lines in each)

### R2-5 — Ranking after head fine-tuning (window 1, ≈ 10–30 min)

- [ ] Run:
  ```bash
  env/bin/python tools/review2_head_ranking.py --tags p3b_joint --ns 10,25,50,100 --all_dev --datasets messidor,ddr,deepdrid,idrid,sustech --check_preds results/master/recal_unseen/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --out_dir results/master/review2/head_ranking 2>&1 | tee outputs/review2/r2_5_head_ranking.txt
  ```
- Expected end: a table (columns `c_index_original`, `c_index_mean`, ..., `max_preds_mismatch`), then `written: results/master/review2/head_ranking/head_ranking_draws.csv (410 rows), head_ranking_summary.csv (30 rows), head_ranking_notes.csv`.
- **Check:** the last column `max_preds_mismatch` is `0.0` in every row (the refits are identical to Review 1). Not 0 → continue, but tell Claude.
- `features do not reproduce the prediction file` → continue, tell Claude.

### R2-9 — Leave-one-site-out selection, stages 6 and 10 (window 2, ≈ 10–30 min)

- [ ] Run:
  ```bash
  env/bin/python tools/loso_selection.py --phases phase4j_label_loss,phase10_ms_ddr,phase10_ms_deepdrid --out_dir results/master/review2/loso_s6_s10 2>&1 | tee outputs/review2/r2_9_loso_s6_s10.txt
  ```
- Expected:
  - `note: ddr = training source(s) of reference p10d_ce: not a selection site here` (and the same for `deepdrid` / `p10q_ce`). This is correct.
  - for each phase: `...: original phase tables, WINNER.txt and summaries unchanged (hash check)`
  - `=== LOSO selection summary ===`, one line per left-out site, a `RESULT:` line, then `Written: results/master/review2/loso_s6_s10/loso_winners.csv, ...`
- A `WARNING ... differs from the recorded winner` line → continue, but send Claude that line.
- New report-only tables also appear in the phase folders (`phase_table_amended_loso_<site>.csv`). This is intended; the old tables are untouched.

### R2-6 — Shift decomposition with matched prediction type (window 2, after R2-9, ≈ 5–15 min)

- [ ] Run:
  ```bash
  env/bin/python tools/shift_decomposition.py --tags p3b_joint,p10d_ce,p10q_ce --target_pred single_fold --out_dir results/master/review2/shift_single_fold --fig_stem results/master/review2/shift_single_fold/fig_shift_decomposition 2>&1 | tee outputs/review2/r2_6_shift_single_fold.txt
  ```
- Expected last line: `written: results/master/review2/shift_single_fold/shift_decomposition.csv, ... fig_shift_decomposition.png/.pdf (R=50, seed=0)`.
- `no per-fold probabilities (y_prob_folds): dataset skipped` for a site → continue, but tell Claude.

### R2-7 — Recalibration with Messidor-2 exam clusters, 4 models (window 3, ≈ 30–60 min)

- [ ] Run (two lines):
  ```bash
  mkdir -p results/master/review2/recal_r1_exam && cp results/master/recal_r1/fewshot_head_draws.csv results/master/review2/recal_r1_exam/
  env/bin/python tools/recalibration_suite.py --tags p3b_joint,p10d_ce,p10q_ce,p4j_coralsrc_shared --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --constrained --bn_prior --per_grade --joint_summary --head_preds results/master/recal_r1/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --out_dir results/master/review2/recal_r1_exam --fig_dir results/master/review2/recal_r1_exam/figures 2>&1 | tee outputs/review2/r2_7_recal_r1_exam.txt
  ```
- Expected lines:
  - `recalibration_suite: bootstrap groups overridden for messidor <- results/master/review2/messidor_exams/messidor_exam_groups.csv`
  - `recalibration_suite: merged 810 rows of results/master/review2/recal_r1_exam/fewshot_head_draws.csv`
  - `recalibration_suite: attached stored head predictions for 50 (tag, dataset, method, n) from results/master/recal_r1/head_preds`
  - last: `timing: ... total ... s`
- This is the Review-1 command (P2-5) with only `--head_preds`, `--group_override` and the output folder added. Same harmless BN note for `p4j_coralsrc_shared` as in Review 1.

### R2-8 — Recalibration with Messidor-2 exam clusters, with SUSTech-SYSU (window 4, ≈ 30–60 min)

- [ ] Run (two lines):
  ```bash
  mkdir -p results/master/review2/recal_unseen_exam && cp results/master/recal_unseen/fewshot_head_draws.csv results/master/review2/recal_unseen_exam/
  env/bin/python tools/recalibration_suite.py --tags p3b_joint --datasets messidor,ddr,deepdrid,idrid,sustech --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --constrained --bn_prior --per_grade --joint_summary --head_preds results/master/recal_unseen/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --out_dir results/master/review2/recal_unseen_exam --fig_dir results/master/review2/recal_unseen_exam/figures 2>&1 | tee outputs/review2/r2_8_recal_unseen_exam.txt
  ```
- Expected lines: `bootstrap groups overridden for messidor ...`, `merged 405 rows of ...`, `attached stored head predictions for 25 ...`, last `timing: ... total ... s`.

### R2-10 — Check (window 0, after R2-5 … R2-9 have all ended, ≈ 10 s)

- [ ] Run:
  ```bash
  env/bin/python review2_runs/check_review2.py 2>&1 | tee outputs/review2/r2_10_check.txt
  ```
- Expected:
  - `review2/recal_r1_exam: rows ... compared ..., max |QWK point change| 0.00e+00 -> OK` and the same for `recal_unseen_exam`
  - two `Messidor-2 QWK interval width ... Review 1 x -> exam-clustered y` lines (y may be equal to or larger than x)
  - every other file `present`, and `head ranking: max grade mismatch vs Review-1 head_preds = 0.0 (expected 0)`
- `CHECK (tell Claude)` or `MISSING` → upload anyway (C1, U1–U3) and tell Claude the line.

---

## C. Collect (server, ≈ 1 min)

- [ ] Run:
  ```bash
  bash review2_runs/collect_review2_outputs.sh
  ```
- Expected end: `collected 37 files into .../DR/review2_upload  (... M)` and `ALL FILES FOUND.`
  (37 = 28 result files + about 9 log files; a few more or fewer logs is fine.)
- `SOME FILES MISSING` → upload what is there; tell Claude the lines of `review2_upload/MISSING.txt`.

**What is collected, and where each file goes on GitHub**

Server root = `DR/`. GitHub root = `https://github.com/msrbd-spec/MODAL-Net/tree/main/`.

| Server file (`DR/...`) | GitHub path |
|---|---|
| `results/master/review2/messidor_exams/messidor_exam_report.json` | `review2_outputs/messidor_exams/messidor_exam_report.json` |
| `results/master/review2/messidor_exams/messidor_files_found.csv` | `review2_outputs/messidor_exams/messidor_files_found.csv` |
| `results/master/review2/messidor_exams/messidor_exam_groups.csv` | `review2_outputs/messidor_exams/messidor_exam_groups.csv` |
| `results/master/review2/head_ranking/head_ranking_summary.csv` | `review2_outputs/head_ranking/head_ranking_summary.csv` |
| `results/master/review2/head_ranking/head_ranking_draws.csv` | `review2_outputs/head_ranking/head_ranking_draws.csv` |
| `results/master/review2/head_ranking/head_ranking_notes.csv` | `review2_outputs/head_ranking/head_ranking_notes.csv` |
| `results/master/review2/loso_s6_s10/loso_winners.csv` | `review2_outputs/loso_s6_s10/loso_winners.csv` |
| `results/master/review2/loso_s6_s10/loso_arms.csv` | `review2_outputs/loso_s6_s10/loso_arms.csv` |
| `results/master/review2/shift_single_fold/shift_decomposition.csv` | `review2_outputs/shift_single_fold/shift_decomposition.csv` |
| `results/master/review2/shift_single_fold/shift_decomposition_contrasts.csv` | `review2_outputs/shift_single_fold/shift_decomposition_contrasts.csv` |
| `results/master/review2/shift_single_fold/shift_decomposition_notes.csv` | `review2_outputs/shift_single_fold/shift_decomposition_notes.csv` |
| `results/master/review2/shift_single_fold/fig_shift_decomposition.png` | `review2_outputs/shift_single_fold/fig_shift_decomposition.png` |
| `results/master/review2/recal_r1_exam/{recal_summary,recal_compare,recal_notes,ordinal_discrimination,binary_operating_points}.csv` | `review2_outputs/recal_r1_exam/` (same 5 names) |
| `results/master/review2/recal_unseen_exam/{recal_summary,recal_compare,recal_notes,ordinal_discrimination,binary_operating_points}.csv` | `review2_outputs/recal_unseen_exam/` (same 5 names) |
| `results/master/review2/audit_counts/audit_draw_counts.csv` | `review2_outputs/audit_counts/audit_draw_counts.csv` |
| `results/master/review2/audit_counts/audit_count_summary.csv` | `review2_outputs/audit_counts/audit_count_summary.csv` |
| `results/master/review2/grade1_nodr/grade1_nodr.csv` | `review2_outputs/grade1_nodr/grade1_nodr.csv` |
| `results/master/review2/eyepacs_subset/eyepacs_subset_p3b_joint.json` | `review2_outputs/eyepacs_subset/eyepacs_subset_p3b_joint.json` |
| `results/master/review2/eyepacs_subset/eyepacs_subset_counts_p3b_joint.csv` | `review2_outputs/eyepacs_subset/eyepacs_subset_counts_p3b_joint.csv` |
| `results/master/review2/eyepacs_subset/eyepacs_subset_p3b_joint.csv` | `review2_outputs/eyepacs_subset/eyepacs_subset_p3b_joint.csv` |
| `review2_runs/bundle_verify.txt` | `review2_outputs/logs/bundle_verify.txt` |
| `outputs/review2/*.txt` (all logs) | `review2_outputs/logs/` (same names) |

Not uploaded on purpose: `recal_draws.csv`, `recal_fitted.csv`, `*_draws.csv` of the shift decomposition, figures as PDF, any `.npz`. Claude does not need them.

## U. Upload to GitHub (PC, ≈ 10 min)

### U1 — Server → PC

- [ ] WinSCP: in `DR/` drag the folder `review2_upload` to the PC (for example to the Desktop).

### U2 — PC → GitHub (web upload, no git needed)

- [ ] Open https://github.com/msrbd-spec/MODAL-Net/tree/main/review2_outputs (sign in as `msrbd-spec`). You see `README.md`.
- [ ] Click **Add file → Upload files**.
- [ ] Open the PC folder `review2_upload`, select **all subfolders inside it** (`audit_counts`, `eyepacs_subset`, `grade1_nodr`, `head_ranking`, `logs`, `loso_s6_s10`, `messidor_exams`, `recal_r1_exam`, `recal_unseen_exam`, `shift_single_fold`) and drag them **together** onto the GitHub page. Do not drag the `review2_upload` folder itself (that would add one extra folder level). Leave `MISSING.txt` out unless it has lines.
- [ ] Wait until every file is listed. Commit message: `review2 outputs`. Choose **Commit directly to the main branch** → **Commit changes**.
- [ ] Check: https://github.com/msrbd-spec/MODAL-Net/tree/main/review2_outputs now shows the 10 subfolders. Example of a correct path:
  `review2_outputs/head_ranking/head_ranking_summary.csv`.
- If the browser does not take folders (only files appear, without their subfolder): use Chrome or Edge, which keep the folders. Still not working → use Plan B below, or tell Claude.

### U2 (Plan B) — server → GitHub with git (only if the server can reach github.com)

```bash
cd /tmp && rm -rf mn_up && git clone --depth 1 --filter=blob:none --sparse https://msrbd-spec:<YOUR_TOKEN>@github.com/msrbd-spec/MODAL-Net.git mn_up
cd mn_up && git sparse-checkout set review2_outputs
cp -r /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR/review2_upload/* review2_outputs/ && rm -f review2_outputs/MISSING.txt
git add review2_outputs && git -c user.name=msrbd -c user.email=mhasan.srbd@gmail.com commit -m "review2 outputs" && git push origin main
cd /tmp && rm -rf mn_up
```
Replace `<YOUR_TOKEN>` with your GitHub token. Never write the token into a file in the repo.

### U3 — Tell Claude

- [ ] On the Mac: `cd /Users/meheraj/Documents/MODAL-Net && git pull`
- [ ] Tell Claude: **"review-2 results pushed"** and paste the output of R2-10 (`cat outputs/review2/r2_10_check.txt` on the server) and of R2-1.

---

## M. Map: supervisor comment → step → output

| Comment | Step | Output (`review2_outputs/...`) | What it answers |
|---|---|---|---|
| 2b LOSO for stages 6 and 10 | R2-9 | `loso_s6_s10/loso_winners.csv`, `loso_arms.csv` | Would stages 6 and 10 have decided the same with one selection site left out? |
| 4a ranking after head fine-tuning | R2-5 | `head_ranking/head_ranking_summary.csv` | C-index and referable AUROC after head fine-tuning; how much of its QWK gain a boundary-only change of the original score already gives |
| 4b grade counts of audit samples | R2-2 | `audit_counts/*.csv` | Images per grade in each of the 20 draws, failures (draws below argmax), link to QWK |
| 5a same prediction type in all scenarios | R2-6 | `shift_single_fold/*` | Decomposition with single-model site predictions (same type as the OOF source) |
| 5b grade-1 probability vs APTOS test ensemble | R2-3 | `grade1_nodr/grade1_nodr.csv` | P(grade 1 \| no DR) for OOF, APTOS test ensemble and every site, ensemble and single model |
| 6b Messidor-2 exam clusters | R2-1, R2-7, R2-8 | `messidor_exams/*`, `recal_r1_exam/*`, `recal_unseen_exam/*` | Examination grouping actually available, and the Messidor-2 intervals clustered by it |
| 9 EyePACS list | R2-4 | `eyepacs_subset/*` | The exact 20,000-image list, its grade counts and checksums (for release) |
| 2a stage-1 decision | none | — | Already answered from local files (MaxViT-L is first on APTOS validation too); writing only |
| 5c, 8b | none | — | Writing only (scenario B resamples each split within itself; ordinal-threshold analysis described as future work) |

## X. If something goes wrong

| Message / symptom | Fix |
|---|---|
| `$'\r': command not found` | `sed -i 's/\r$//' review2_runs/*.sh review2_runs/*.md5`, then run again |
| `BUNDLE NOT OK` in S4a | stop; send `outputs/review2/s4a_base_check.txt` |
| `BUNDLE NOT OK` in S4c | stop; send `review2_runs/bundle_verify.txt` |
| a test `failed` | stop; send `tail -40 outputs/review2/s5_tests.txt` |
| `--group_override messidor: ... not found` | R2-1 did not run or failed; run R2-1, then the step again |
| `--group_override messidor: DEV ids missing` | stop; send the R2-1 log and that line |
| tmux window closed by accident | `tmux attach -t r2`; a step that stopped can simply be run again (it rewrites only its own `review2` folder) |
| anything else | stop that step; send the last 30 lines of its log |

## T. Time

| Block | Time |
|---|---|
| S1–S5 | ≈ 20–30 min |
| R2-1 … R2-4 | ≈ 2 min |
| R2-5 … R2-9 in parallel | ≈ 1 h wall clock (the two recalibration runs are the longest) |
| R2-10, C, U | ≈ 15 min |

Total ≈ 2 h, CPU only.
