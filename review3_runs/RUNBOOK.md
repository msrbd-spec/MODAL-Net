# Review 3 — server runbook (CPU only, no GPU)

Written 2026-12-24 for the owner. Follow it from top to bottom and tick each box.

**What this run is for.** The supervisor's item 2.1: Messidor-2 was split by image, so 337 of the 349 DEV images are the fellow eye of a TEST image. This run scores Messidor-2 again on the **1,058 TEST images (531 examinations) whose fellow eye is not in DEV** (a sensitivity analysis).
- DEV, every fitted rule and every other site stay exactly as in Review 2. The check script verifies this.
- Nothing is trained. All steps run on the CPU and read saved predictions.

**Second purpose: reproducibility files for the public repository.** The `splits/` files now in git are the small synthetic files of the first commit; the real splits exist only on the server. The collect step (C1) also copies, with no run:
- the real APTOS folds and Messidor-2 DEV/TEST id lists
- the APTOS test ids
- the frozen external split lists, which keep only `id_code` and `group` (no image path, no grade)
- the config of the leave-one-site-out model of Review 1

Claude then puts them in their final places on the Mac.

**General rules**
- Every command is copy-paste. Server paths are relative to the repo root.
- **No GPU job.** Every step is `env/bin/python ...` inside tmux, like Review 2.
- Every step writes to a **new** folder `results/master/review3/...`. Nothing of Review 1 or 2 is overwritten.
- After each step there is a check. If a check fails, stop that step, do not improvise, and send Claude the last 30 lines of its log (`tail -30 outputs/review3/<log>.txt`).
- Results go to GitHub as plain files (CSV, JSON, YAML, TXT). **No zip.** You copy the folders and drag them into the browser.

**Total time:** about 1 to 1.5 hours, most of it waiting for two parallel runs.

| Where | Folder |
|---|---|
| Mac repo | `/Users/meheraj/Documents/MODAL-Net` |
| Server repo root | `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` |
| This folder | `MODAL-Net/review3_runs/` (Mac) = `DR/review3_runs/` (server) |
| Upload target | GitHub `msrbd-spec/MODAL-Net`, branch `main`, folder `review3_outputs/` |

**Files in this folder**

| File | Run where | What it does |
|---|---|---|
| `RUNBOOK.md` | read | this guide |
| `review3_code.tgz` | server | the 3 new or changed code files (tested by Claude) |
| `review3_code.md5` | server | md5 of those 3 files |
| `review3_base.md5` | server | md5 of the 12 server files the new code was built on (checked **before** unpacking) |
| `server_verify_bundle.sh` | server | checks files against an md5 list and that the server Python (3.9) compiles them |
| `check_review3.py` | server | quick checks after the runs (reads CSV/JSON only) |
| `collect_review3_outputs.sh` | server | copies only the needed result files into `review3_upload/` |

**What changed in the code.** The old behaviour is unchanged unless the new option is given.

| File | Change |
|---|---|
| `tools/recalibration_suite.py` | New option `--test_subset ds=file.csv` that scores dataset `ds` only on the TEST images listed in the file. The stored head fine-tuning predictions are checked on the full TEST split, then restricted. |
| `tools/review3_messidor_clean_test.py` | New tool that writes the list of Messidor-2 TEST images whose examination has no image in DEV. |
| `tests/test_review3_tools.py` | New: 6 tests for both. |

**Progress overview**

- [ ] S1–S5 Preparation (≈ 20–30 min, tests included)
- [ ] R3-1 clean TEST list (≈ 10 s)
- [ ] R3-2 and R3-3 recalibration runs, **in parallel** in two tmux windows (≈ 30–60 min wall clock)
- [ ] R3-4 check, C1 collect, U1–U3 upload (≈ 15 min)

**What can run in parallel, what must wait**

```
S1 → S2 → S3 → S4 → S5 (tests)
                         └→ R3-1 (clean list, 10 s)   ← must finish first: R3-2 and R3-3 read its file
                              └→ start together:
                                   window 1: R3-2 recalibration, 4 models, clean Messidor-2 TEST   (30–60 min)
                                   window 2: R3-3 recalibration, main model + SUSTech-SYSU, clean   (30–60 min)
                         both done → R3-4 check → C1 collect → U1–U3 upload
```

---

## S. Preparation

### S1 — Mac → PC → server: copy this folder (≈ 5 min)

- [ ] On the Mac, run `git pull` first (section P at the end), so `review3_runs/` is there.
- [ ] Copy the whole `MODAL-Net/review3_runs/` folder from the Mac to the PC, as you did for Review 2.
- [ ] In WinSCP, set the right panel to `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` and drag the folder `review3_runs` into it.
  Result: `DR/review3_runs/review3_code.tgz`, `DR/review3_runs/RUNBOOK.md`, ...
- Copy code only. **Never copy `results/`, `splits/`, `checkpoints/` or `paper_inputs/` from the Mac or PC to the server.**

### S2 — Server: log in, tmux, log folder (≈ 1 min)

- [ ] Log in, then:
  ```bash
  cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  tmux new -s r3          # later: tmux attach -t r3
  mkdir -p outputs/review3 results/master/review3
  ```
  New tmux window: `Ctrl-b c`. Switch: `Ctrl-b n` (next) or `Ctrl-b 0` … `Ctrl-b 2`. Leave tmux running: `Ctrl-b d`.
  **In every new window, paste these two lines first:**
  ```bash
  cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  ```

### S3 — Server: are the inputs still there? (≈ 10 s)

- [ ] Run:
  ```bash
  ls results/master/review2/messidor_exams/messidor_exam_groups.csv
  ls results/master/review2/recal_r1_exam/{recal_summary.csv,recal_compare.csv} results/master/review2/recal_unseen_exam/{recal_summary.csv,recal_compare.csv}
  ls results/master/recal_r1/fewshot_head_draws.csv results/master/recal_unseen/fewshot_head_draws.csv
  ls results/master/recal_r1/head_preds | head -3; ls results/master/recal_unseen/head_preds | head -3
  ls results/phase3b_joint/p3b_joint/predictions_messidor_{dev,test}.npz
  ls -d results/phase4j_label_loss results/phase10_ms_ddr results/phase10_ms_deepdrid
  ```
- Expected: every `ls` prints names, and there is no `No such file`.
- If anything is missing, stop and tell Claude which line.

### S4 — Server: check, back up, unpack, verify (≈ 2 min)

- [ ] **a. Check that the server code is the version Claude built on** (before unpacking!):
  ```bash
  sed -i 's/\r$//' review3_runs/*.sh review3_runs/*.md5
  bash review3_runs/server_verify_bundle.sh review3_runs/review3_base.md5 2>&1 | tee outputs/review3/s4a_base_check.txt
  ```
  Expected last line: `BUNDLE OK: all 12 files match review3_base.md5 and compile with Python 3.9...`
  If a file shows `FAILED`, stop and send Claude `outputs/review3/s4a_base_check.txt`. It means the server has a different version of that file.
- [ ] **b. Back up the one file that will be replaced:**
  ```bash
  tar czf review3_runs/backup_before_review3.tgz tools/recalibration_suite.py && ls -l review3_runs/backup_before_review3.tgz
  ```
  To undo later: `tar xzf review3_runs/backup_before_review3.tgz`.
- [ ] **c. Unpack and verify:**
  ```bash
  tar xzf review3_runs/review3_code.tgz
  bash review3_runs/server_verify_bundle.sh 2>&1 | tee outputs/review3/s4c_bundle_check.txt
  ```
  Expected last line: `BUNDLE OK: all 3 files match review3_code.md5 and compile with Python 3.9...`
  If it says `BUNDLE NOT OK`, do not run anything and send Claude `review3_runs/bundle_verify.txt`.

### S5 — Server: tests (≈ 5–15 min)

- [ ] Run:
  ```bash
  env/bin/python -m pytest -q -p no:warnings tests/test_review3_tools.py tests/test_review2_tools.py tests/test_recal_r1.py tests/test_recalibration.py tests/test_fewshot_head_r1.py 2>&1 | tee outputs/review3/s5_tests.txt | tail -5
  ```
- Expected last line: `... passed in ...`. The count may vary a little, but there must be **no** `failed` and no `error`. On Claude's machine it was `53 passed`.
- If a test fails, stop and send `tail -40 outputs/review3/s5_tests.txt`.
- The tests run in temporary folders and never touch `results/` or `splits/`.

---

## R. Runs

### R3-1 — Clean Messidor-2 TEST list (window 0, ≈ 10 s). **Run this first.**

- [ ] Run:
  ```bash
  env/bin/python tools/review3_messidor_clean_test.py 2>&1 | tee outputs/review3/r3_1_messidor_clean.txt
  ```
- Expected, with exactly these numbers:
  ```
  images 1744 (DEV 349, TEST 1395); examinations 874 (sizes {'1': 4, '2': 870}); grouped from the exam file: 0.998
  examinations with images in DEV and TEST: 337; DEV images whose fellow eye is in TEST: 337 of 349
  clean TEST (no image of the examination in DEV): 1058 images, 531 examinations
  written: results/master/review3/messidor_clean/messidor_test_clean.csv, messidor_clean_report.json
  ```
- If the numbers differ, continue, but tell Claude the three lines.

### Long steps: open two more tmux windows

Press `Ctrl-b c` twice, then paste the two login lines from S2 in each window.

### R3-2 — Recalibration, 4 models, clean Messidor-2 TEST (window 1, ≈ 30–60 min)

- [ ] Run these two lines:
  ```bash
  mkdir -p results/master/review3/recal_r1_exam_clean && cp results/master/recal_r1/fewshot_head_draws.csv results/master/review3/recal_r1_exam_clean/
  env/bin/python tools/recalibration_suite.py --tags p3b_joint,p10d_ce,p10q_ce,p4j_coralsrc_shared --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --extra_aggregate MEAN_NO_MESSIDOR=ddr,deepdrid,idrid --constrained --bn_prior --per_grade --joint_summary --head_preds results/master/recal_r1/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --test_subset messidor=results/master/review3/messidor_clean/messidor_test_clean.csv --out_dir results/master/review3/recal_r1_exam_clean --fig_dir results/master/review3/recal_r1_exam_clean/figures 2>&1 | tee outputs/review3/r3_2_recal_r1_exam_clean.txt
  ```
- These lines should appear:
  - `recalibration_suite: bootstrap groups overridden for messidor <- results/master/review2/messidor_exams/messidor_exam_groups.csv`
  - `recalibration_suite: TEST restricted for messidor <- results/master/review3/messidor_clean/messidor_test_clean.csv`
  - `TEST restricted to 1058 of 1395 images ...` (once per model)
  - `recalibration_suite: merged 810 rows of results/master/review3/recal_r1_exam_clean/fewshot_head_draws.csv`
  - `recalibration_suite: attached stored head predictions for 50 (tag, dataset, method, n) from results/master/recal_r1/head_preds`
  - last: `timing: ... total ... s`
- This is the Review-2 command R2-7 with three additions: `--test_subset`, the extra mean without Messidor-2, and the new output folder. The same harmless BN note for `p4j_coralsrc_shared` as before may appear.
- A line containing `head rows without stored TEST predictions ... set to NaN` should **not** appear. If it does, continue, but tell Claude.

### R3-3 — Recalibration, main model with SUSTech-SYSU, clean Messidor-2 TEST (window 2, ≈ 30–60 min)

- [ ] Start this at the same time as R3-2. Run these two lines:
  ```bash
  mkdir -p results/master/review3/recal_unseen_exam_clean && cp results/master/recal_unseen/fewshot_head_draws.csv results/master/review3/recal_unseen_exam_clean/
  env/bin/python tools/recalibration_suite.py --tags p3b_joint --datasets messidor,ddr,deepdrid,idrid,sustech --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --extra_aggregate MEAN_NO_MESSIDOR=ddr,deepdrid,idrid --constrained --bn_prior --per_grade --joint_summary --head_preds results/master/recal_unseen/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --test_subset messidor=results/master/review3/messidor_clean/messidor_test_clean.csv --out_dir results/master/review3/recal_unseen_exam_clean --fig_dir results/master/review3/recal_unseen_exam_clean/figures 2>&1 | tee outputs/review3/r3_3_recal_unseen_exam_clean.txt
  ```
- These lines should appear:
  - `bootstrap groups overridden for messidor ...`
  - `TEST restricted for messidor ...`
  - `TEST restricted to 1058 of 1395 images ...`
  - `merged 405 rows of ...`
  - `attached stored head predictions for 25 ...`
  - last: `timing: ... total ... s`
- This is the Review-2 command R2-8 with the same three additions.

### R3-4 — Check (window 0, after R3-2 and R3-3 have both ended, ≈ 10 s)

- [ ] Run:
  ```bash
  env/bin/python review3_runs/check_review3.py 2>&1 | tee outputs/review3/r3_4_check.txt
  ```
- Expected:
  - `clean TEST list: 1058 images, 531 examinations; DEV images with fellow eye in TEST 337 of 349 -> OK`
  - for each of the two runs:
    - `other sites, summary rows ... max |change| 0.0e+00; compare rows ... max |change| 0.0e+00 -> OK`
    - `Messidor-2 n_test [1058] -> OK`
    - `Messidor-2 head fine-tuning rows ..., with a QWK ... -> OK`
    - one or four lines `... Messidor-2 QWK all TEST -> clean TEST: ...` (information only)
    - `note "TEST restricted to 1058 of 1395" present -> OK`
  - last line: `ALL CHECKS OK`
- If you see `CHECK (tell Claude)` or `NOT FOUND`, still upload (C1, U1–U3), and tell Claude the line.

---

## C. Collect (server, ≈ 1 min)

- [ ] Run:
  ```bash
  bash review3_runs/collect_review3_outputs.sh
  ```
- Expected end: `collected ... files into .../DR/review3_upload  (... M)` and `ALL FILES FOUND.` That is about 40 files: 12 result files, about 7 logs, and about 20 small reproducibility files.
- The script prints one line `reproducibility: ...` per split file. Every split CSV must show `columns ['id_code', 'group']`; only `exclusions.csv` keeps its own columns.
- If it prints `WARNING: a server path (/home/...) is inside these files`, do not upload `reproducibility/`. Upload the rest and tell Claude.
- If you see `SOME FILES MISSING`, upload what is there and tell Claude the lines of `review3_upload/MISSING.txt`.

**What is collected, and where each file goes on GitHub**

Server root = `DR/` = `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR`.
GitHub root = `https://github.com/msrbd-spec/MODAL-Net/tree/main/`.

| Server file (`DR/...`) | Copied by C1 to (`DR/...`) | GitHub path |
|---|---|---|
| `results/master/review3/messidor_clean/messidor_test_clean.csv` | `review3_upload/messidor_clean/messidor_test_clean.csv` | `review3_outputs/messidor_clean/messidor_test_clean.csv` |
| `results/master/review3/messidor_clean/messidor_clean_report.json` | `review3_upload/messidor_clean/messidor_clean_report.json` | `review3_outputs/messidor_clean/messidor_clean_report.json` |
| `results/master/review3/recal_r1_exam_clean/recal_summary.csv` | `review3_upload/recal_r1_exam_clean/recal_summary.csv` | `review3_outputs/recal_r1_exam_clean/recal_summary.csv` |
| `results/master/review3/recal_r1_exam_clean/recal_compare.csv` | `review3_upload/recal_r1_exam_clean/recal_compare.csv` | `review3_outputs/recal_r1_exam_clean/recal_compare.csv` |
| `results/master/review3/recal_r1_exam_clean/recal_notes.csv` | `review3_upload/recal_r1_exam_clean/recal_notes.csv` | `review3_outputs/recal_r1_exam_clean/recal_notes.csv` |
| `results/master/review3/recal_r1_exam_clean/ordinal_discrimination.csv` | `review3_upload/recal_r1_exam_clean/ordinal_discrimination.csv` | `review3_outputs/recal_r1_exam_clean/ordinal_discrimination.csv` |
| `results/master/review3/recal_r1_exam_clean/binary_operating_points.csv` | `review3_upload/recal_r1_exam_clean/binary_operating_points.csv` | `review3_outputs/recal_r1_exam_clean/binary_operating_points.csv` |
| `results/master/review3/recal_unseen_exam_clean/recal_summary.csv` | `review3_upload/recal_unseen_exam_clean/recal_summary.csv` | `review3_outputs/recal_unseen_exam_clean/recal_summary.csv` |
| `results/master/review3/recal_unseen_exam_clean/recal_compare.csv` | `review3_upload/recal_unseen_exam_clean/recal_compare.csv` | `review3_outputs/recal_unseen_exam_clean/recal_compare.csv` |
| `results/master/review3/recal_unseen_exam_clean/recal_notes.csv` | `review3_upload/recal_unseen_exam_clean/recal_notes.csv` | `review3_outputs/recal_unseen_exam_clean/recal_notes.csv` |
| `results/master/review3/recal_unseen_exam_clean/ordinal_discrimination.csv` | `review3_upload/recal_unseen_exam_clean/ordinal_discrimination.csv` | `review3_outputs/recal_unseen_exam_clean/ordinal_discrimination.csv` |
| `results/master/review3/recal_unseen_exam_clean/binary_operating_points.csv` | `review3_upload/recal_unseen_exam_clean/binary_operating_points.csv` | `review3_outputs/recal_unseen_exam_clean/binary_operating_points.csv` |
| `review3_runs/bundle_verify.txt` | `review3_upload/logs/bundle_verify.txt` | `review3_outputs/logs/bundle_verify.txt` |
| `outputs/review3/*.txt` (all logs: `s4a_base_check.txt`, `s4c_bundle_check.txt`, `s5_tests.txt`, `r3_1_messidor_clean.txt`, `r3_2_recal_r1_exam_clean.txt`, `r3_3_recal_unseen_exam_clean.txt`, `r3_4_check.txt`) | `review3_upload/logs/` (same names) | `review3_outputs/logs/` (same names) |
| `splits/aptos_folds.json` | `review3_upload/reproducibility/splits/aptos_folds.json` | `review3_outputs/reproducibility/splits/aptos_folds.json` |
| `splits/messidor_dev_ids.json` | `review3_upload/reproducibility/splits/messidor_dev_ids.json` | `review3_outputs/reproducibility/splits/messidor_dev_ids.json` |
| `splits/messidor_test_ids.json` | `review3_upload/reproducibility/splits/messidor_test_ids.json` | `review3_outputs/reproducibility/splits/messidor_test_ids.json` |
| `datasets/APTOS_19/test.csv` (only its id column is written) | `review3_upload/reproducibility/splits/aptos_test_ids.csv` | `review3_outputs/reproducibility/splits/aptos_test_ids.csv` |
| `splits/external/*.csv` (for example `messidor_dev.csv`, `ddr_train.csv`, `ddr_dev.csv`, `ddr_test.csv`, `deepdrid_*.csv`, `idrid_*.csv`, `sustech_*.csv`, `exclusions.csv`; split files keep only `id_code`, `group`) | `review3_upload/reproducibility/splits_external/` (same names) | `review3_outputs/reproducibility/splits_external/` (same names) |
| `splits/external/*.json` (for example `manifest.json`) | `review3_upload/reproducibility/splits_external/` (same names) | `review3_outputs/reproducibility/splits_external/` (same names) |
| `checkpoints/p3b_joint_on_*/config_snapshot.yaml` (one file per model) | `review3_upload/reproducibility/configs/p3b_joint_on_<name>.yaml` | `review3_outputs/reproducibility/configs/p3b_joint_on_<name>.yaml` |

The following are **not uploaded, on purpose**: `recal_draws.csv`, `recal_fitted.csv`, `prevalence_estimates.csv`, the `figures/` folders, the copied `fewshot_head_draws.csv`, and any `.npz`. Claude does not need them.

If C1 cannot be used for some reason, you can copy the same files by hand. Use the table above: the left column is where each file is on the server, the right column is where it goes on GitHub. The one exception is `splits/external/*.csv`: never copy these by hand, because the server copies hold image paths. Only C1 writes the safe version.

---

## U. Upload to GitHub (PC, ≈ 10 min). No zip, plain copy.

### U1 — Server → PC

- [ ] In WinSCP, in `DR/`, drag the folder `review3_upload` to the PC (for example to the Desktop). This is a plain copy of the folder.

### U2 — PC → GitHub (web upload, no git needed)

- [ ] Open https://github.com/msrbd-spec/MODAL-Net/tree/main/review3_outputs, signed in as `msrbd-spec`. You will see `README.md`. This folder exists after your push in section P.
- [ ] Click **Add file → Upload files**.
- [ ] Open the PC folder `review3_upload`. Select the **five subfolders inside it** (`messidor_clean`, `recal_r1_exam_clean`, `recal_unseen_exam_clean`, `logs`, `reproducibility`) and drag them **together** onto the GitHub page.
  - Do not drag the `review3_upload` folder itself, because that would add one extra folder level.
  - Leave `MISSING.txt` out unless it has lines.
- [ ] Wait until every file is listed. Commit message: `review3 outputs`. Choose **Commit directly to the main branch**, then click **Commit changes**.
- [ ] Check https://github.com/msrbd-spec/MODAL-Net/tree/main/review3_outputs. It must now show the 5 subfolders next to `README.md`. Examples of correct paths are `review3_outputs/recal_r1_exam_clean/recal_summary.csv` and `review3_outputs/reproducibility/splits_external/ddr_test.csv`.
- If the browser does not keep the folders (only files appear, without their subfolder), use Chrome or Edge. If it still does not work, upload each subfolder's files into a folder created by typing its name in the GitHub file-name box (e.g. type `recal_r1_exam_clean/` first), or tell Claude.

### U3 — Tell Claude

- [ ] On the Mac, run:
  ```bash
  cd /Users/meheraj/Documents/MODAL-Net && git pull --no-rebase --no-edit https://github.com/msrbd-spec/MODAL-Net.git main
  ```
- [ ] Tell Claude **"review-3 results pushed"** and paste the output of R3-4 (`cat outputs/review3/r3_4_check.txt` on the server).

---

## P. Before S1: push the new code from the Mac (owner, once)

Claude has already put the code and this folder on the Mac. Push them to GitHub first. The section "Commands" in Claude's chat reply has the exact lines.

---

## M. Map: supervisor comment → step → output

| Comment | Step | Output (`review3_outputs/...`) | What it answers |
|---|---|---|---|
| 2.1 Messidor-2 fellow eyes in DEV and TEST | R3-1 | `messidor_clean/*` | How many DEV images are fellow eyes of TEST images; which TEST images have no fellow eye in DEV |
| 2.1 | R3-2 | `recal_r1_exam_clean/*` | Every recalibration rule of the 4 models, with Messidor-2 scored only on the clean TEST images; mean with and without Messidor-2 |
| 2.1 | R3-3 | `recal_unseen_exam_clean/*` | The same for the main model with SUSTech-SYSU (tables of the main text) |
| 2.2 Stage-1 backbone on DEV | none | — | Answered from existing files (no stored stage-1 predictions exist) |
| 2.3 Boumeshed Table 9 | none | — | Writing only (checked against the paper) |
| Minor: margin, AI declaration | none | — | Writing only |
| Public code release (reproducibility) | C1 | `reproducibility/*` | Real splits (ids only), APTOS test ids, frozen external split lists, LOSO model config |

## X. If something goes wrong

| Message / symptom | Fix |
|---|---|
| `$'\r': command not found` | `sed -i 's/\r$//' review3_runs/*.sh review3_runs/*.md5`, then run again |
| `BUNDLE NOT OK` in S4a | stop; send `outputs/review3/s4a_base_check.txt` |
| `BUNDLE NOT OK` in S4c | stop; send `review3_runs/bundle_verify.txt` |
| a test `failed` | stop; send `tail -40 outputs/review3/s5_tests.txt` |
| `--test_subset messidor: ... not found` | R3-1 did not run or failed; run R3-1, then the step again |
| `--test_subset messidor: ... listed ids are not TEST ids` | stop; send the line to Claude (the split files differ from the examination file) |
| `--group_override messidor: ... not found` | the Review-2 file is gone; tell Claude |
| a run stopped (disconnect) | `tmux attach -t r3`; if the run died, run the same two lines again (it overwrites only its own new folder) |
