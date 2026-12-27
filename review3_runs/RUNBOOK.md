# Review 3 — server runbook (CPU only, no GPU, no .sh file)

Written 2026-12-24, rewritten 2026-12-27 so that **no `.sh` file is run** and **every upload is a plain copy by hand**. Follow it from top to bottom and tick each box.

**What this run is for**

1. **Supervisor item 2.1.** Messidor-2 was split by image, so 337 of the 349 DEV images are the fellow eye of a TEST image. The recalibration is scored again on Messidor-2 using only the **1,058 TEST images (531 examinations) whose fellow eye is not in DEV**. This is a sensitivity analysis.
   - DEV, every fitted rule and every other site stay exactly as in Review 2. A check verifies this.
2. **Reproducibility for the public repository.** The `splits/` files now on GitHub are small synthetic files from the first commit. The real splits exist only on the server. One short Python step (R3-5) writes the missing files into a single folder that you copy by hand.
   - The split lists keep only `id_code` and `group`. The server copies also hold image paths and grades, which must not be published.

**General rules**
- Every command is copy-paste. Server paths are relative to the repo root.
- **No GPU job.** Every step is `env/bin/python ...` or a plain shell command.
- **One terminal only. No tmux, no second window.** Short steps run in the normal way and you wait for them. The two long runs (R3-2, R3-3) are started in the background of the same terminal with `nohup ... &`. They keep running even if the connection drops, and you check them with one status command.
- Every step writes to a **new** folder `results/master/review3/...`. Nothing of Review 1 or 2 is overwritten.
- If a check fails, stop that step, do not improvise, and send Claude the last 30 lines of its log (`tail -30 outputs/review3/<log>.txt`).
- Uploads are **plain copies by hand** (WinSCP → PC → GitHub web page). No zip. Upload **only the files listed in section U**; everything else stays on the server.

**Total time:** about 1 to 1.5 hours, most of it waiting for two parallel runs.

| Where | Folder |
|---|---|
| Mac repo | `/Users/meheraj/Documents/MODAL-Net` |
| Server repo root (`DR/`) | `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` |
| This folder | `MODAL-Net/review3_runs/` (Mac) = `DR/review3_runs/` (server) |
| Upload target | GitHub `msrbd-spec/MODAL-Net`, branch `main`, folder `review3_outputs/` |

**Files in this folder**

| File | Use | What it does |
|---|---|---|
| `RUNBOOK.md` | read | this guide |
| `review3_code.tgz` | server | the 3 new or changed code files (tested by Claude) |
| `review3_code.md5` | server | md5 of those 3 files |
| `review3_base.md5` | server | md5 of the 12 server files the new code was built on (checked **before** unpacking) |
| `check_review3.py` | server | quick checks after the runs (reads CSV/JSON only) |
| `export_repro.py` | server | writes the reproducibility files into one folder (reads splits and configs only) |

**What changed in the code.** The old behaviour is unchanged unless the new option is given.

| File | Change |
|---|---|
| `tools/recalibration_suite.py` | New option `--test_subset ds=file.csv` that scores dataset `ds` only on the listed TEST images. The stored head fine-tuning predictions are checked on the full TEST split, then restricted. |
| `tools/review3_messidor_clean_test.py` | New tool that lists the Messidor-2 TEST images whose examination has no image in DEV. |
| `tests/test_review3_tools.py` | New: 6 tests for both. |

**Progress overview**

- [ ] S1–S5 Preparation (≈ 20–30 min, tests included)
- [ ] R3-1 clean TEST list (≈ 10 s)
- [ ] R3-2 and R3-3 recalibration runs, started together in the background of the same terminal (≈ 30–60 min)
- [ ] R3-4 check, R3-5 reproducibility export (≈ 1 min)
- [ ] U1–U4 copy by hand and upload (≈ 15 min)

**What can run in parallel, what must wait**

```
S1 → S2 → S3 → S4 → S5 (tests)
                         └→ R3-1 (clean list, 10 s)   ← must finish first: R3-2 and R3-3 read its file
                              └→ R3-2 and R3-3: start both in the background (same terminal)   (30–60 min)
                                   └→ while they run: R3-5 reproducibility export (seconds)
                                   └→ status command until both are finished
                         R3-2 and R3-3 done → R3-4 check → U1–U4 upload
```

---

## S. Preparation

### S1 — Mac → PC → server: copy this folder (≈ 5 min)

- [ ] Copy the whole `MODAL-Net/review3_runs/` folder from the Mac to the PC, as you did for Review 2.
- [ ] In WinSCP, set the right panel to `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` and drag the folder `review3_runs` into it.
  Result: `DR/review3_runs/review3_code.tgz`, `DR/review3_runs/RUNBOOK.md`, ...
- Copy code only. **Never copy `results/`, `splits/`, `checkpoints/` or `paper_inputs/` from the Mac or PC to the server.**

### S2 — Server: log in, log folder (≈ 1 min)

- [ ] Log in, then:
  ```bash
  cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  mkdir -p outputs/review3 results/master/review3
  ```
- **If the connection drops or you log in again later, paste the first two lines again** (`cd ...` and `export ...`) before any other command.

### S3 — Server: are the inputs still there? (≈ 10 s)

- [ ] Run:
  ```bash
  ls results/master/review2/messidor_exams/messidor_exam_groups.csv
  ls results/master/review2/recal_r1_exam/{recal_summary.csv,recal_compare.csv} results/master/review2/recal_unseen_exam/{recal_summary.csv,recal_compare.csv}
  ls results/master/recal_r1/fewshot_head_draws.csv results/master/recal_unseen/fewshot_head_draws.csv
  ls results/master/recal_r1/head_preds | head -3; ls results/master/recal_unseen/head_preds | head -3
  ls results/phase3b_joint/p3b_joint/predictions_messidor_{dev,test}.npz
  ls -d results/phase4j_label_loss results/phase10_ms_ddr results/phase10_ms_deepdrid
  ls splits/aptos_folds.json splits/messidor_dev_ids.json splits/messidor_test_ids.json splits/external/ datasets/APTOS_19/test.csv
  ls -d checkpoints/p3b_joint_on_*
  ```
- Expected: every `ls` prints names, and there is no `No such file`.
- If anything is missing, stop and tell Claude which line.

### S4 — Server: check, back up, unpack, verify (≈ 2 min; plain commands, no .sh)

- [ ] **a. Check that the server code is the version Claude built on** (before unpacking!):
  ```bash
  sed -i 's/\r$//' review3_runs/*.md5
  md5sum -c review3_runs/review3_base.md5 2>&1 | tee outputs/review3/s4a_base_check.txt
  ```
  Expected: 12 lines, each ending in `: OK`.
  If any line says `FAILED`, stop and send Claude `outputs/review3/s4a_base_check.txt`. It means the server has a different version of that file.
- [ ] **b. Back up the one file that will be replaced:**
  ```bash
  tar czf review3_runs/backup_before_review3.tgz tools/recalibration_suite.py && ls -l review3_runs/backup_before_review3.tgz
  ```
  To undo later: `tar xzf review3_runs/backup_before_review3.tgz`.
- [ ] **c. Unpack and verify:**
  ```bash
  tar xzf review3_runs/review3_code.tgz
  md5sum -c review3_runs/review3_code.md5 2>&1 | tee outputs/review3/s4c_bundle_check.txt
  env/bin/python -m py_compile tools/recalibration_suite.py tools/review3_messidor_clean_test.py tests/test_review3_tools.py review3_runs/check_review3.py review3_runs/export_repro.py && echo "COMPILE OK" | tee -a outputs/review3/s4c_bundle_check.txt
  ```
  Expected: 3 lines ending in `: OK`, then `COMPILE OK`.
  If you see `FAILED` or any Python error, do not run anything and send Claude `outputs/review3/s4c_bundle_check.txt`.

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

### R3-1 — Clean Messidor-2 TEST list (≈ 10 s). **Run this first.**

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

### R3-2 and R3-3 — the two long runs, in the background of the same terminal

You paste R3-2, then immediately R3-3. Each command returns at once and prints a job number (for example `[1] 12345`); the run continues in the background and writes only to its log file. Nothing appears on the screen while they run.

### R3-2 — Recalibration, 4 models, clean Messidor-2 TEST (background, ≈ 30–60 min)

- [ ] Run these two lines:
  ```bash
  mkdir -p results/master/review3/recal_r1_exam_clean && cp results/master/recal_r1/fewshot_head_draws.csv results/master/review3/recal_r1_exam_clean/
  nohup env/bin/python tools/recalibration_suite.py --tags p3b_joint,p10d_ce,p10q_ce,p4j_coralsrc_shared --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --extra_aggregate MEAN_NO_MESSIDOR=ddr,deepdrid,idrid --constrained --bn_prior --per_grade --joint_summary --head_preds results/master/recal_r1/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --test_subset messidor=results/master/review3/messidor_clean/messidor_test_clean.csv --out_dir results/master/review3/recal_r1_exam_clean --fig_dir results/master/review3/recal_r1_exam_clean/figures > outputs/review3/r3_2_recal_r1_exam_clean.txt 2>&1 &
  ```
- When it has finished, its log `outputs/review3/r3_2_recal_r1_exam_clean.txt` should contain these lines:
  - `recalibration_suite: bootstrap groups overridden for messidor <- results/master/review2/messidor_exams/messidor_exam_groups.csv`
  - `recalibration_suite: TEST restricted for messidor <- results/master/review3/messidor_clean/messidor_test_clean.csv`
  - `TEST restricted to 1058 of 1395 images ...` (once per model)
  - `recalibration_suite: merged 810 rows of results/master/review3/recal_r1_exam_clean/fewshot_head_draws.csv`
  - `recalibration_suite: attached stored head predictions for 50 (tag, dataset, method, n) from results/master/recal_r1/head_preds`
  - last: `timing: ... total ... s`
- This is the Review-2 command R2-7 with three additions: `--test_subset`, the extra mean without Messidor-2, and the new output folder. The same harmless BN note for `p4j_coralsrc_shared` as before may appear.
- A line containing `head rows without stored TEST predictions ... set to NaN` should **not** appear. If it does, continue, but tell Claude.

### R3-3 — Recalibration, main model with SUSTech-SYSU, clean Messidor-2 TEST (background, ≈ 30–60 min)

- [ ] Right after R3-2, in the same terminal, run these two lines:
  ```bash
  mkdir -p results/master/review3/recal_unseen_exam_clean && cp results/master/recal_unseen/fewshot_head_draws.csv results/master/review3/recal_unseen_exam_clean/
  nohup env/bin/python tools/recalibration_suite.py --tags p3b_joint --datasets messidor,ddr,deepdrid,idrid,sustech --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --extra_aggregate MEAN_NO_MESSIDOR=ddr,deepdrid,idrid --constrained --bn_prior --per_grade --joint_summary --head_preds results/master/recal_unseen/head_preds --group_override messidor=results/master/review2/messidor_exams/messidor_exam_groups.csv --test_subset messidor=results/master/review3/messidor_clean/messidor_test_clean.csv --out_dir results/master/review3/recal_unseen_exam_clean --fig_dir results/master/review3/recal_unseen_exam_clean/figures > outputs/review3/r3_3_recal_unseen_exam_clean.txt 2>&1 &
  ```
- When it has finished, its log `outputs/review3/r3_3_recal_unseen_exam_clean.txt` should contain these lines:
  - `bootstrap groups overridden for messidor ...`
  - `TEST restricted for messidor ...`
  - `TEST restricted to 1058 of 1395 images ...`
  - `merged 405 rows of ...`
  - `attached stored head predictions for 25 ...`
  - last: `timing: ... total ... s`

### Status — are R3-2 and R3-3 still running? (repeat every 10–15 min)

- [ ] Run:
  ```bash
  pgrep -f "recalibration_suite.py" | wc -l; tail -n 2 outputs/review3/r3_2_recal_r1_exam_clean.txt outputs/review3/r3_3_recal_unseen_exam_clean.txt
  ```
- The first number is how many of the two runs are still going: `2`, `1` or `0`.
- **Both are finished when the number is `0` and the last line of both logs starts with `timing:`.** Then go on to R3-4.
- If the number is `0` but a log does not end with `timing:` (for example it ends with `Traceback` or `Error`), that run failed. Send Claude `tail -30` of that log.
- If the connection drops, nothing is lost. Log in again, paste the two lines of S2, and run the status command.
- Meanwhile you can do R3-5 (seconds).

### R3-4 — Check (after R3-2 and R3-3 have both finished, ≈ 10 s)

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
- If you see `CHECK (tell Claude)` or `NOT FOUND`, still upload (section U), and tell Claude the line.

### R3-5 — Reproducibility export (any time after S5, also while R3-2 and R3-3 run; ≈ 5 s)

- [ ] Run:
  ```bash
  env/bin/python review3_runs/export_repro.py 2>&1 | tee outputs/review3/r3_5_export_repro.txt
  ```
- Expected:
  - a `written:` list with:
    - `splits/aptos_folds.json` (about 3,296 ids over 5 folds)
    - `splits/messidor_dev_ids.json` (`ids: 349`)
    - `splits/messidor_test_ids.json` (`ids: 1395`)
    - `splits/aptos_test_ids.csv` (`366 ids ...`)
    - one `splits_external/<site>_<split>.csv` per split, each `columns ['id_code', 'group']`
    - one `configs/p3b_joint_on_<arm>.yaml` per leave-one-site-out model
  - `skipped: ... identical to the copy already on GitHub` for `exclusions.csv` and `manifest.json` (if they differ, they are written instead; that is fine)
  - last line: `... files in results/master/review3/reproducibility/  ->  OK`
- If a line starts with `WARNING`, that file was **not** written. Upload the rest and tell Claude the line.

---

## U. Upload by hand (≈ 15 min). Plain copy, no zip, only these files.

### U1 — What to upload (complete list; nothing else)

Server root `DR/` = `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR`.
GitHub root = `https://github.com/msrbd-spec/MODAL-Net/tree/main/`.

| # | Server file (`DR/...`) | GitHub path |
|---|---|---|
| 1 | `results/master/review3/messidor_clean/messidor_clean_report.json` | `review3_outputs/messidor_clean/messidor_clean_report.json` |
| 2 | `results/master/review3/recal_r1_exam_clean/recal_summary.csv` | `review3_outputs/recal_r1_exam_clean/recal_summary.csv` |
| 3 | `results/master/review3/recal_r1_exam_clean/recal_compare.csv` | `review3_outputs/recal_r1_exam_clean/recal_compare.csv` |
| 4 | `results/master/review3/recal_unseen_exam_clean/recal_summary.csv` | `review3_outputs/recal_unseen_exam_clean/recal_summary.csv` |
| 5 | `results/master/review3/recal_unseen_exam_clean/recal_compare.csv` | `review3_outputs/recal_unseen_exam_clean/recal_compare.csv` |
| 6 | the folder `outputs/review3/`: its `.txt` logs `s4a_base_check.txt`, `s4c_bundle_check.txt`, `s5_tests.txt`, `r3_1_messidor_clean.txt`, `r3_2_recal_r1_exam_clean.txt`, `r3_3_recal_unseen_exam_clean.txt`, `r3_4_check.txt`, `r3_5_export_repro.txt` | `review3_outputs/logs/` (same names) |
| 7 | the **whole folder** `results/master/review3/reproducibility/`, i.e. everything R3-5 wrote: subfolders `splits/`, `splits_external/`, `configs/` | `review3_outputs/reproducibility/` (same subfolders and names) |

The largest file is `recal_r1_exam_clean/recal_compare.csv`, about 12 MB, which is under GitHub's 25 MB limit.

**Do NOT upload.** These are either already on GitHub or not needed:
- `messidor_test_clean.csv`: it can be rebuilt from the Review-2 examination file already on GitHub.
- `recal_notes.csv`, `ordinal_discrimination.csv`, `binary_operating_points.csv`, `recal_draws.csv`, `recal_fitted.csv`, `prevalence_estimates.csv`.
- the `figures/` folders and the copied `fewshot_head_draws.csv`.
- any `.npz`, and `review3_runs/backup_before_review3.tgz`.
- **anything from `splits/` or `checkpoints/` directly.** The server copies of `splits/external/*.csv` contain image paths and grades. Only the cleaned copies that R3-5 writes in item 7 may be uploaded.
- `splits/external/exclusions.csv` and `manifest.json`: already on GitHub, unless R3-5 wrote new copies into item 7.

### U2 — Server → PC (WinSCP)

- [ ] On the PC, make an empty folder `review3_outputs` (for example on the Desktop). Inside it, make four empty folders: `messidor_clean`, `recal_r1_exam_clean`, `recal_unseen_exam_clean` and `logs`.
- [ ] In WinSCP, copy items 1 to 5 of the table into the matching PC folders:
  - item 1 into `messidor_clean`
  - items 2–3 into `recal_r1_exam_clean`
  - items 4–5 into `recal_unseen_exam_clean`
- [ ] Copy the `.txt` files of item 6 (`DR/outputs/review3/`) into `logs`.
- [ ] Drag the whole folder of item 7 (`DR/results/master/review3/reproducibility`) into the PC folder `review3_outputs`. The result is `review3_outputs/reproducibility/splits/...`, `.../splits_external/...` and `.../configs/...`.
- [ ] The PC folder `review3_outputs` now holds exactly 5 subfolders: `messidor_clean`, `recal_r1_exam_clean`, `recal_unseen_exam_clean`, `logs` and `reproducibility`.

### U3 — PC → GitHub (web upload, no git needed)

- [ ] Open https://github.com/msrbd-spec/MODAL-Net/tree/main/review3_outputs, signed in as `msrbd-spec`. You will see `README.md`.
- [ ] Click **Add file → Upload files**.
- [ ] Open the PC folder `review3_outputs`. Select its **five subfolders** and drag them **together** onto the GitHub page. Do not drag the `review3_outputs` folder itself, because that would add one extra folder level.
- [ ] Wait until every file is listed. Commit message: `review3 outputs`. Choose **Commit directly to the main branch**, then click **Commit changes**.
- [ ] Check https://github.com/msrbd-spec/MODAL-Net/tree/main/review3_outputs. It must show the 5 subfolders next to `README.md`. Examples of correct paths are `review3_outputs/recal_r1_exam_clean/recal_summary.csv` and `review3_outputs/reproducibility/splits_external/ddr_test.csv`.
- If the browser does not keep the folders (only files appear, without their subfolder), use Chrome or Edge. If it still does not work, tell Claude.

### U4 — Tell Claude

- [ ] On the Mac, run:
  ```bash
  cd /Users/meheraj/Documents/MODAL-Net && git pull --no-rebase --no-edit https://github.com/msrbd-spec/MODAL-Net.git main
  ```
- [ ] Tell Claude **"review-3 results pushed"**. Claude then:
  - checks the logs
  - moves the reproducibility files to their final places (the real `splits/` replaces the synthetic one)
  - gives you one push command

---

## M. Map: supervisor comment → step → output

| Comment | Step | Output (`review3_outputs/...`) | What it answers |
|---|---|---|---|
| 2.1 Messidor-2 fellow eyes in DEV and TEST | R3-1 | `messidor_clean/messidor_clean_report.json` | How many DEV images are fellow eyes of TEST images; size of the clean TEST set |
| 2.1 | R3-2 | `recal_r1_exam_clean/*` | Every recalibration rule of the 4 models, with Messidor-2 scored only on the clean TEST images; mean with and without Messidor-2 |
| 2.1 | R3-3 | `recal_unseen_exam_clean/*` | The same for the main model with SUSTech-SYSU (tables of the main text) |
| Public code release | R3-5 | `reproducibility/*` | Real splits (ids only), APTOS test ids, frozen external split lists, LOSO model configs |
| 2.2 Stage-1 backbone on DEV | none | — | Answered from existing files (no stored stage-1 predictions exist) |
| 2.3 Boumeshed Table 9 | none | — | Writing only (checked against the paper) |
| Minor: margin, AI declaration | none | — | Writing only |

## X. If something goes wrong

| Message / symptom | Fix |
|---|---|
| `md5sum: WARNING: ... improperly formatted` | `sed -i 's/\r$//' review3_runs/*.md5`, then run the md5 line again |
| `FAILED` in S4a | stop; send `outputs/review3/s4a_base_check.txt` |
| `FAILED` or a Python error in S4c | stop; send `outputs/review3/s4c_bundle_check.txt` |
| a test `failed` | stop; send `tail -40 outputs/review3/s5_tests.txt` |
| `--test_subset messidor: ... not found` | R3-1 did not run or failed; run R3-1, then the step again |
| `--test_subset messidor: ... listed ids are not TEST ids` | stop; send the line to Claude |
| `--group_override messidor: ... not found` | the Review-2 file is gone; tell Claude |
| `WARNING` in R3-5 | upload the rest; send the WARNING line |
| the connection dropped | log in, paste the two lines of S2, run the status command; the background runs continue |
| a background run failed (status `0`, log without `timing:`) | send `tail -30` of its log; after Claude's answer run the same two lines again (it overwrites only its own new folder) |
