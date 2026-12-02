# Review 1 — server runbook (Part 2 CPU, Part 3 GPU)

Written 2026-11-30 for the owner. Follow it from top to bottom. Tick each box when done.

- Every command is copy-paste. Server paths are relative to the repo root.
- Every tool writes to **new** folders. Nothing of R3 or earlier is overwritten.
- After each step there is a check. If a check fails: stop that step, do not improvise, and send Claude the last 30 lines of its log (`tail -30 <log file>`).
- The plan behind it: `REVIEW1_TODO.md` (Parts 2 and 3) and `REVIEW1_CODE_PLAN.md`.

| Where | Folder |
|---|---|
| Mac repo | `/Users/meheraj/Documents/MODAL-Net` |
| Server repo root | `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` |
| This folder | `MODAL-Net/review1_runs/` (Mac) = `DR/review1_runs/` (server) |

**Files in this folder**

| File | Run where | What it does |
|---|---|---|
| `RUNBOOK.md` | read | this guide |
| `make_code_bundle.sh` | Mac | packs the 28 changed/new code files into `review1_code.tgz` + `review1_code.md5` |
| `server_verify_bundle.sh` | server | checks the unpacked files against `review1_code.md5` and that Python 3.9 can compile them |
| `collect_review1_outputs.sh` | server | collects every result the paper needs into `paper_inputs_review1.zip` |

**Progress overview**

- [ ] S0–S7 Preparation (Mac, PC, server; ≈ 45 min + SUSTech download)
- [ ] P2-2 … P2-8 Part 2, CPU (≈ 1.5–3 h)
- [ ] P3-1 XAI boundary errors, GPU (≈ 30 min)
- [ ] P3-2 SUSTech-SYSU, CPU + GPU (≈ 2–3 h wall clock)
- [ ] P3-3 C1b, only if P2-8 says so (≈ 5 GPU h per model)
- [ ] F1–F3 Collect, transfer, push, tell Claude (≈ 20 min)

---

## S. Preparation

> **Update 2026-12-02:** the bundle now has 28 files. It includes the two server-test fixes: `src/data/external.py` (SUSTech split uses StratifiedKFold, md5 07142e4b…) and `tests/conftest.py` (guard accepts bytes paths, md5 82eabc03…). Both were already applied on the server by hand.

### S0 — Already done by Claude (no action)

- Claude has already copied every changed code file into the Mac repo (`MODAL-Net/`).
- Claude has also put the tested bundle there: `review1_runs/review1_code.tgz` and `review1_runs/review1_code.md5`.
- So you can **skip S1** and go to S2, unless you edited code yourself after that. Then run S1 (fallback).
- The rule still holds: **never copy `results/` or `splits/` from the Mac to the server.**

### S1 — Mac: make the code bundle (≈ 1 min; only if you edited code yourself, otherwise skip)

- [ ] Run:
  ```bash
  cd /Users/meheraj/Documents/MODAL-Net
  bash review1_runs/make_code_bundle.sh
  ```
- **Expected last lines:**
  ```
  bundle:   review1_runs/review1_code.tgz (28 files, ...K)
  md5 list: review1_runs/review1_code.md5 (28 lines)
  OK: 28 files packed; all identical to the versions Claude tested.
  ```
- `DONE WITH WARNINGS: ... differ from the tested versions` → a Mac file is not the version Claude tested. Stop and send Claude the WARNING lines.
- `ERROR: file not found` → the Review-1 code is not on the Mac yet. Copy it first.

### S2 — PC: download SUSTech-SYSU (≈ 15–30 min, can run while you do S3–S7)

- The dataset is open access (CC0-1.0). Cite Lin et al., Sci Data 2020, doi 10.1038/s41597-020-00755-0.
- [ ] Download from either link:
  - figshare: https://figshare.com/s/792d1b02f65be0c08214
  - Google Drive: https://drive.google.com/file/d/1QKM05fYr_S5lh4v0r-jL7HLrxqphNpoe/view?usp=sharing
  - figshare public article page (the same zip): https://figshare.com/articles/dataset/The_SUSTech-SYSU_dataset_for_automated_exudate_detection_and_diabetic_retinopathy_grading/12570770
- [ ] Unzip it on the PC. Do not rename or edit anything inside.
- Expected content: a folder `originalImages` with `0001.jpg` … `1219.jpg` and `drLabels.csv`.
  An extra top-level folder (for example `SUSTech-SYSU/originalImages/...`) is fine: the loader finds `drLabels.csv` and prints a `NOTE`.

### S3 — Copy to the server with WinSCP (≈ 5–20 min)

Mac → PC: copy the whole `MODAL-Net/review1_runs/` folder to the PC (any way you normally use).

- [ ] WinSCP: connect as usual. Right panel: open `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR`.
- [ ] Drag the folder `review1_runs` from the PC into that folder. Result: `DR/review1_runs/review1_code.tgz` etc.
- [ ] Right panel: open `DR/datasets/`. Create the folder `SUSTech_SYSU`. Drag the **content** of the unzipped download into it.
  Result: `DR/datasets/SUSTech_SYSU/originalImages/0001.jpg` and `.../drLabels.csv`.
- Copy code and the dataset only. **Never copy `results/`, `splits/`, `checkpoints/` or `paper_inputs/` from the Mac or PC to the server.**

### S4 — Server: log in, open tmux (every terminal)

- [ ] Log in. Then paste once per terminal:
  ```bash
  cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  ```
- [ ] Work inside tmux, so that long steps survive a disconnect:
  ```bash
  tmux new -s r1          # first time;  later: tmux attach -t r1
  ```
  New window: `Ctrl-b c`. Next window: `Ctrl-b n`. Leave tmux running: `Ctrl-b d`.
  Use window 0 for the CPU steps, windows 1–3 for `phd run` GPU jobs.
  In every new window paste the two login lines again.
- [ ] Make the log folders:
  ```bash
  mkdir -p outputs/review1 outputs/xai outputs/sustech outputs/c1b
  ```

### S5 — Server: check that the inputs are still there (≈ 10 s)

- [ ] Run:
  ```bash
  ls results/phase3b_joint/p3b_joint/{oof.npz,predictions_aptos_test.npz} results/phase3b_joint/p3b_joint/predictions_*_{dev,test}.npz
  ls results/phase3b_joint/p3b_joint/features/ results/phase3b_joint/p3b_joint/target_adapt/bn/
  ls results/phase2b_preprocess/*/predictions_*_dev.npz results/phase3b_joint/*/predictions_*_dev.npz results/phase2a_recipe/p2a_reg/oof.npz
  ls results/phase*/p10d_ce/features/head.npz results/phase*/p10q_ce/features/head.npz
  ls results/master/recal/recal_summary.csv results/master/recal/recal_fitted.csv results/master/recal/prevalence_estimates.csv
  head -n 1 results/phase2b_preprocess/WINNER.txt results/phase3b_joint/WINNER.txt
  ```
- Expected: every `ls` prints files, no `No such file`. The two WINNER.txt lines say `p2b_none` and `p3b_joint`.
- Anything missing or different → stop and tell Claude.

### S6 — Server: back up, unpack, verify (≈ 5 min)

- [ ] Back up the results (SERVER_TODO 0.2):
  ```bash
  mkdir -p backups && tar czf backups/results_$(date +%Y%m%d_%H%M).tgz results/ splits/ softlabels/ \
      checkpoints/*/config_snapshot.yaml checkpoints/*/thresholds.json
  ```
- [ ] Back up the current versions of the code files that the bundle replaces (for a rollback):
  ```bash
  tar czf backups/code_before_review1_$(date +%Y%m%d_%H%M).tgz $(tar tzf review1_runs/review1_code.tgz | while read -r f; do [ -f "$f" ] && echo "$f"; done)
  ls -lh backups/ | tail -3
  ```
- [ ] Unpack and verify:
  ```bash
  sed -i 's/\r$//' review1_runs/*.sh review1_runs/review1_code.md5    # harmless; removes Windows line ends if WinSCP added any
  tar xzf review1_runs/review1_code.tgz
  bash review1_runs/server_verify_bundle.sh
  ```
- **Expected:** `BUNDLE OK: all 28 files match review1_code.md5 and compile with Python 3.9.16 (report: .../review1_runs/bundle_verify.txt)`
- `BUNDLE NOT OK` → do not run anything. Send Claude the lines above it.
- Rollback, if ever needed: `tar xzf backups/code_before_review1_<stamp>.tgz` (puts the old code back).

### S7 — Server: tests (P2-1, CPU, ≈ 15–40 min)

- [ ] Run (tmux window 0):
  ```bash
  env/bin/python -m pytest -q -p no:warnings tests/ 2>&1 | tee outputs/review1/p2_1_tests.txt
  ```
- **Expected last line:** `233 passed` (plus a time). No `failed`, no `error`.
- A different number but no failure → probably extra server-only test files. Fine; tell Claude the number.
- Any `failed` / `error` → stop. Send Claude `tail -40 outputs/review1/p2_1_tests.txt`.

When S7 passes you may submit **P3-1** (GPU) at once in another window; it does not depend on Part 2.

---

## P2. Part 2 — CPU runs (run in tmux window 0, one after the other, in this order)

### P2-2 — C1a leave-one-site-out selection (≈ 10–20 min)

- [ ] Run:
  ```bash
  env/bin/python tools/loso_selection.py --phases phase2b_preprocess,phase3b_joint --out_dir results/master/loso_selection 2>&1 | tee outputs/review1/p2_2_loso.txt
  ```
- **Expected near the end:**
  - `phase2b_preprocess: original phase tables, WINNER.txt and summaries unchanged (hash check)` (and the same for `phase3b_joint`)
  - `=== LOSO selection summary ===`, then one line per left-out site
  - a `RESULT:` line, e.g. `RESULT: main model unchanged for every left-out site.`
- **Check:** `ls results/master/loso_selection/` shows `loso_winners.csv loso_arms.csv phase_tables`.
- New report-only tables also appear in the phase folders (`phase_table_amended_loso_<site>.csv`). This is intended; the old tables are untouched.
- A `WARNING ... differs from the recorded winner` line → continue, but send Claude that line.
- How to read the result: **P2-8** (after the other CPU steps).

### P2-3 — C7a label-shift diagnostics (≈ 5–15 min)

- [ ] Run:
  ```bash
  env/bin/python tools/label_shift_diagnostics.py --tags p3b_joint --out_dir results/master/ls_diag 2>&1 | tee outputs/review1/p2_3_lsdiag.txt
  ```
- **Expected:** a block `label_shift_diagnostics: summary (DEV split of each held-out site)`, then
  `written: results/master/ls_diag/ls_diagnostics.csv, em_starts.csv, class_conditional.csv, prior_vectors.csv, ls_notes.csv` (order may differ).
- **Check:** `ls results/master/ls_diag/` → those 5 files.

### P2-4 — C3a/C4a few-label head fine-tuning with the all-DEV reference (≈ 10–30 min)

- [ ] Run:
  ```bash
  mkdir -p results/master/recal_r1
  env/bin/python tools/fewshot_head.py --tags p3b_joint,p10d_ce,p10q_ce --ns 10,25,50,100 --all_dev --per_grade --save_preds results/master/recal_r1/head_preds --out results/master/recal_r1/fewshot_head_draws.csv 2>&1 | tee outputs/review1/p2_4_fewshot_head.txt
  ```
- **Expected last line:** `written: results/master/recal_r1/fewshot_head_draws.csv (810 rows), results/master/recal_r1/fewshot_head_lambda.csv; 50 prediction files in results/master/recal_r1/head_preds`
  (810 rows = 10 run-site pairs × 4 label sizes × 20 draws + 10 all-DEV fits).
- **Check:** `ls results/master/recal_r1/head_preds | wc -l` → `50`.
- `no features/head.npz -> skipped` for a tag → stop; tell Claude (the R1 `extract_features` output of that tag is missing).

### P2-5 — C3a C4a C4b C5a C6a C7b recalibration suite (≈ 30–60 min)

Needs P2-4 (it reads `recal_r1/fewshot_head_draws.csv` and `recal_r1/head_preds/`).

- [ ] Run:
  ```bash
  env/bin/python tools/recalibration_suite.py --tags p3b_joint,p10d_ce,p10q_ce,p4j_coralsrc_shared --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --constrained --bn_prior --per_grade --joint_summary --out_dir results/master/recal_r1 --fig_dir results/master/recal_r1/figures 2>&1 | tee outputs/review1/p2_5_recal_r1.txt
  ```
- **Expected lines:**
  - `recalibration_suite: merged 810 rows of results/master/recal_r1/fewshot_head_draws.csv`
  - `recalibration_suite: attached stored head predictions for 50 (tag, dataset, method, n) ...`
  - last: `written: results/master/recal_r1/recal_draws.csv, recal_summary.csv, recal_compare.csv, prevalence_estimates.csv, ...`
- Normal and harmless: a note that `p4j_coralsrc_shared` has no BN-adapted predictions (`--bn_prior: no BN-adapted DEV/TEST predictions for ...`). BN adaptation was run only for the three CE models.
- `--extra_refs [...] are not deterministic methods` (exit) → P2-4 did not finish; re-run P2-4, then P2-5.
- [ ] **Reproduction check (≈ 10 s):** the new run must reproduce R3 exactly and only add rows.
  ```bash
  env/bin/python - <<'EOF' 2>&1 | tee outputs/review1/p2_5_repro_check.txt
  import pandas as pd
  k = ['tag', 'dataset', 'method', 'info', 'n']
  a = pd.read_csv('results/master/recal/recal_summary.csv')
  b = pd.read_csv('results/master/recal_r1/recal_summary.csv')
  m = a.merge(b, on=k, suffixes=('_old', '_new'))
  print('rows compared:', len(m), '| new rows:', len(b) - len(m), '| max |QWK change| vs R3:', float((m.qwk_mean_old - m.qwk_mean_new).abs().max()))
  EOF
  ```
  Expected: `max |QWK change| vs R3: 0.0` (or below 1e-6). Larger → continue, but send Claude the line.

### P2-6 — C2a gap decomposition (≈ 5–10 min)

Needs P2-5 (it reads the head fine-tuning rows of `recal_r1`).

- [ ] Run:
  ```bash
  env/bin/python tools/gap_decomposition.py --tags p3b_joint --out results/master/gap_decomposition.csv 2>&1 | tee outputs/review1/p2_6_gap.txt
  ```
- **Expected:** `gap_decomposition: head fine-tuning rows read from results/master/recal_r1/recal_summary.csv (when present)`, last line `written: results/master/gap_decomposition.csv`.
- `... absent -> head fine-tuning shares skipped` → P2-5 did not finish. Re-run P2-6 after P2-5 with `--overwrite` added.
- A `WARNING ... QWK ... != recal_summary` line → continue, but send Claude that line.

### P2-7 — C4c confusion matrices after recalibration (≈ 1 min)

- [ ] Run:
  ```bash
  env/bin/python tools/paper_fig_confusion_recal.py --tag p3b_joint --summary results/master/recal_r1/recal_summary.csv --out results/figures/figS_confusion_recal 2>&1 | tee outputs/review1/p2_7_figS_confusion.txt
  ```
- **Expected:** `paper_fig_confusion_recal: rules drawn: argmax, all_dev_cuts, head; sites: messidor, ddr, deepdrid, idrid` and `written results/figures/figS_confusion_recal.png/.pdf (300 dpi)`.
- Only `argmax, all_dev_cuts` drawn → the head rows had no confusion counts. Continue; tell Claude.
- To re-draw later, add `--overwrite` (an existing figure is never replaced otherwise).

### P2-8 — Read the LOSO result and decide on C1b (≈ 5 min, no run)

- [ ] Show the decision columns:
  ```bash
  env/bin/python -c "import pandas as pd; t=pd.read_csv('results/master/loso_selection/loso_winners.csv'); print(t[['stage','rule','left_out','winner_full','winner_loso','same','winner_txt','same_as_lineage','runner_up_any','margin_any','margin_any_ci_lo','margin_any_ci_hi']].to_string(index=False))" | tee outputs/review1/p2_8_loso_decision.txt
  ```
- **What the columns mean**
  - `stage` 3 = preprocessing (`phase2b_preprocess`), 5 = joint training (`phase3b_joint`). `rule` = `amended` (mean DEV QWK) or `original_stage3` (the original Messidor-2 rule, only for `left_out = messidor`).
  - `winner_loso` = the model chosen without the left-out site. `winner_txt` = the model the paper actually built on (WINNER.txt).
  - `same_as_lineage` = `True` if `winner_loso == winner_txt`. **This is the decision column.**
  - `same` = `winner_loso == winner_full` (the same rule with all four sites).
  - `margin_any` = the winner's lead over the best other arm in mean DEV QWK, with its 95 % interval (`margin_any_ci_lo`, `margin_any_ci_hi`). Lower bound > 0 = a clear choice. Interval containing 0 = a close call. The margin is for the paper text only; it never triggers a run.
- **Decision (fixed before results):**

  | What you see | What to do |
  |---|---|
  | `same_as_lineage` is `True` in every row (RESULT line: `main model unchanged for every left-out site`) | Nothing. **Skip P3-3.** |
  | a **stage-5** row is `False` (e.g. `winner_loso = p3b_joint_w25`, an existing model) | P3-3, case A (CPU only) |
  | a **stage-3** row is `False` and `same` is `False` | P3-3, case B (GPU training) with X = that `winner_loso` |
  | a **stage-3** row is `False` but `same` is `True` (LOSO did not change that rule's winner) | Do not train. Tell Claude. |
  | `winner_loso = p2a_reg` (no preprocessing arm adopted), or `winner_txt` empty | Do not train. Tell Claude. |

---

## P3. Part 3 — GPU runs

GPU jobs use `phd run` (one line = one job; its log goes to the `-l` file). If `phd run` keeps your terminal busy, give each job its own tmux window. Never run two `--mode experiment` (training) jobs with the same `--tag` at once. Evaluate, BN, feature and XAI jobs of `p3b_joint` may run side by side.

### P3-1 — C9a CAMs of external boundary errors (GPU, ≈ 20–30 min)

Needs only S7 (and `results/master/recal/recal_fitted.csv` from R3, checked in S5).

- [ ] Submit:
  ```bash
  phd run -p shr_gpu -ng 1 -GR H100 -l outputs/xai/p3b_joint_boundary.txt -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python -m src.xai.grid --tag p3b_joint --splits ddr_test,messidor_test
  ```
- **Expected in the log** (`tail -5 outputs/xai/p3b_joint_boundary.txt`): `xai boundary: ddr_test cut-points [...]; candidates per grade ...`, then
  `xai boundary: figure results/phase3b_joint/p3b_joint/xai/boundary_ddr_test__messidor_test/fig_xai_boundary.png/.pdf (copied to results/figures/xai_boundary_ddr_test__messidor_test.png/.pdf)`.
- **Check:**
  ```bash
  ls results/figures/xai_boundary_ddr_test__messidor_test.png results/phase3b_joint/p3b_joint/xai/boundary_*/xai_selection.csv
  ```
- `no boundary-error image at any of ...` → nothing to draw. Not a bug. Tell Claude (C9a is R-optional).
- Any other error (e.g. out of memory) → tell Claude; do not change the line yourself.

### P3-2 — C1c SUSTech-SYSU, a site that played no part in any decision

Rules fixed before any prediction (do not change them): grade = **ICDR column**; ICDR 5 ("laser spots or scars") **excluded**; no patient ids, so one group per image; DEV 20 % / TEST 80 % stratified by grade, seed as for the other sites. SUSTech is **never** in `select_dev_sets` or in MEAN.

- [ ] **a. Dataset check (≈ 10 s):**
  ```bash
  find datasets/SUSTech_SYSU -name drLabels.csv
  find datasets/SUSTech_SYSU -iname '*.jpg' | wc -l
  d=$(dirname "$(find datasets/SUSTech_SYSU -name drLabels.csv)"); echo "$d"; ls "$d" | grep -ci '\.jpg$'
  ```
  Expected: one `drLabels.csv` path; `1219`; then the folder of `drLabels.csv` and again `1219` (the images sit next to the label file).
  Any other number, or several `drLabels.csv` paths → stop and tell Claude.
- [ ] **b. Duplicate audit against all training images (CPU, ≈ 10–60 min; longer only if old hash caches must be rebuilt):**
  ```bash
  env/bin/python main.py --mode dedup_external --set 'only_sets=[sustech]' 2>&1 | tee outputs/sustech/dedup.txt
  ```
  Expected: several `pHash ...: loaded ... hashes from cache` lines, a `pHash SUSTech...` hashing line, and last
  `dedup_external (only_sets): N candidate pairs (Hamming <= 4) -> results/phase0_protocol/audit/duplicates_external_sustech.csv`.
  - `sustech: NOTE ... not found; using the only drlabels.csv under datasets/SUSTech_SYSU: ...` → fine (extra folder).
  - `SUSTech-SYSU label file not found` or `image files missing` → the S3 copy is wrong; fix the folder, re-run.
- [ ] **c. Freeze the SUSTech splits (CPU, ≈ 1 min).** Existing split files are not changed; `manifest.json` only gets new entries (backed up in S6).
  ```bash
  env/bin/python main.py --mode make_external_splits --set 'only_sets=[sustech]' 2>&1 | tee outputs/sustech/splits.txt
  cat splits/external/summary_sustech.csv
  ```
  Expected first: `sustech: datasets/SUSTech_SYSU/.../drLabels.csv (...): 1219 rows, ... columns, ...` and
  `sustech: using column 2 (...) as the grade; grade counts {0: 631, 1: 24, 2: 365, 3: 73, 4: 58, 5: 68}; ...`.
  A line `sustech: WARNING 1219 rows / grade counts ... differ from the published ...` → continue, but send Claude the line.
  Then: `make_external_splits (only_sets): sustech_dev: ≈230 images (removed as duplicates of training images: k), grades [...]`, the same for `sustech_test` (≈ 920), and `written [...]`. The two splits together hold about 1,151 images (1,219 minus 68 laser/scar images) minus duplicates.
  `summary_sustech.csv` lists `split,class,count` for `sustech_dev` and `sustech_test`, classes 0–4.
  - `manifest.json already has a different entry` → stop; tell Claude. Never delete split files by hand.
- [ ] **d. GPU: predictions of the main model (≈ 15 min):**
  ```bash
  phd run -p shr_gpu -ng 1 -GR H100 -l outputs/sustech/eval.txt -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python main.py --mode evaluate --tag p3b_joint --set 'only_sets=[sustech]'
  ```
  Check when it has ended:
  ```bash
  ls results/phase3b_joint/p3b_joint/predictions_sustech_{dev,test}.npz && tail -3 outputs/sustech/eval.txt
  ```
  Expected log line: `evaluate p3b_joint only_sets: written [...predictions_sustech_dev.npz, ...predictions_sustech_test.npz]`. Nothing else of p3b_joint is rewritten.
- [ ] **e. GPU: BN adaptation and features (PARALLEL, 2 jobs, ≈ 15 min each).** Start only after d has ended (the feature job checks itself against the d predictions).
  ```bash
  phd run -p shr_gpu -ng 1 -GR H100 -l outputs/sustech/bn.txt -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python main.py --mode target_adapt --tag p3b_joint --set target_adapt_method=bn 'only_sets=[sustech]'
  phd run -p shr_gpu -ng 1 -GR H100 -l outputs/sustech/feat.txt -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python main.py --mode extract_features --tag p3b_joint --set 'only_sets=[sustech]'
  ```
  Check when both have ended:
  ```bash
  ls results/phase3b_joint/p3b_joint/target_adapt/bn/predictions_sustech_{dev,test}.npz results/phase3b_joint/p3b_joint/target_adapt/bn/summary_sustech.csv
  ls results/phase3b_joint/p3b_joint/features/sustech_{dev,test}.npz results/phase3b_joint/p3b_joint/features/reproduction_check_sustech.csv
  ```
  - `features + head do not reproduce the saved predictions` → stop; tell Claude (safety check).
- [ ] **f. CPU: few-label head and recalibration with SUSTech added (≈ 30–60 min).** Needs P2-5 finished (reads `recal_r1/recal_summary.csv`). The four original sites and MEAN stay exactly as in `recal_r1`; SUSTech gets its own rows.
  ```bash
  mkdir -p results/master/recal_unseen
  env/bin/python tools/fewshot_head.py --tags p3b_joint --ns 10,25,50,100 --all_dev --per_grade --datasets messidor,ddr,deepdrid,idrid,sustech --save_preds results/master/recal_unseen/head_preds --out results/master/recal_unseen/fewshot_head_draws.csv 2>&1 | tee outputs/sustech/fewshot_head.txt
  env/bin/python tools/recalibration_suite.py --tags p3b_joint --datasets messidor,ddr,deepdrid,idrid,sustech --extra_refs oracle_bayes,all_dev_cuts,all_dev_head_ft --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --constrained --bn_prior --per_grade --joint_summary --out_dir results/master/recal_unseen --fig_dir results/master/recal_unseen/figures 2>&1 | tee outputs/sustech/recal_unseen.txt
  ```
  Expected: fewshot_head `written: ... (405 rows) ...; 25 prediction files ...`; the suite `written: results/master/recal_unseen/recal_draws.csv, ...`.
  Check that the original sites are unchanged:
  ```bash
  env/bin/python - <<'EOF' 2>&1 | tee outputs/sustech/repro_check.txt
  import pandas as pd
  k = ['tag', 'dataset', 'method', 'info', 'n']
  a = pd.read_csv('results/master/recal_r1/recal_summary.csv'); a = a[(a.tag == 'p3b_joint') & (a.dataset != 'MEAN_COMMON')]
  b = pd.read_csv('results/master/recal_unseen/recal_summary.csv'); b = b[(b.tag == 'p3b_joint') & (b.dataset != 'MEAN_COMMON')]
  m = a.merge(b, on=k, suffixes=('_old', '_new'))
  print('rows compared:', len(m), '| sustech rows:', int((b.dataset == 'sustech').sum()), '| max |QWK change| vs recal_r1:', float((m.qwk_mean_old - m.qwk_mean_new).abs().max()))
  EOF
  ```
  Expected: `sustech rows:` > 0 and `max |QWK change| vs recal_r1: 0.0` (or below 1e-6). Otherwise send Claude the line.

### P3-3 — C1b (only if P2-8 says so)

**Case A — a stage-5 row changed to a model that exists (e.g. `p3b_joint_w25`). CPU, ≈ 15–30 min.**

- [ ] Replace `p3b_joint_w25` by the `winner_loso` you saw (several: comma-separated):
  ```bash
  env/bin/python tools/recalibration_suite.py --tags p3b_joint_w25 --extra_refs oracle_bayes,all_dev_cuts --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --constrained --per_grade --joint_summary --out_dir results/master/recal_loso --fig_dir results/master/recal_loso/figures 2>&1 | tee outputs/c1b/recal_loso.txt
  ```
  (No `all_dev_head_ft` and no `--bn_prior`: these models have no features or BN runs.) Expected last line `written: results/master/recal_loso/recal_draws.csv, ...`.

**Case B — a stage-3 row changed to preprocessing arm X (`p2b_scaled` or `p2b_clahe_only`). GPU training, ≈ 5 GPU h per model.**

How `p3b_joint` was made (`commands.md`, phase 3b; `checkpoints/p3b_joint/config_snapshot.yaml`):
`--phase phase3b_joint --tag p3b_joint --inherit @phase3a_pretrain --set joint_eyepacs=true joint_w=0.5`, where `@phase3a_pretrain` = `p2b_none`.
So the missing model is the same joint training on top of X instead of `p2b_none`.

- [ ] Check that X can be inherited (replace `p2b_scaled` by your X; one block per distinct X, the jobs can run in parallel).
  In every new tmux window, type `X=<your X>` again before these lines.
  ```bash
  X=p2b_scaled
  ls checkpoints/${X}/config_snapshot.yaml
  ```
- [ ] Train (one job, 5 folds; it evaluates itself on every set at the end):
  ```bash
  phd run -p shr_gpu -ng 1 -GR H100 -l outputs/c1b/p3b_joint_on_${X}.txt -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python main.py --mode experiment --phase phase3b_joint_loso --tag p3b_joint_on_${X} --inherit ${X} --set joint_eyepacs=true joint_w=0.5
  ```
- [ ] About 5 minutes after the start, check that only the intended settings differ from `p3b_joint`:
  ```bash
  env/bin/python -c "import yaml,sys; a=yaml.safe_load(open('checkpoints/p3b_joint/config_snapshot.yaml')); b=yaml.safe_load(open('checkpoints/p3b_joint_on_'+sys.argv[1]+'/config_snapshot.yaml')); print('CHANGED:', sorted(k for k in a if k!='paths' and a[k]!=b.get(k)))" ${X}
  ```
  Expected: `CHANGED: ['inherit', 'phase', 'preproc', 'tag']` (plus `grad_checkpointing` if you used the out-of-memory fix below). Anything else → cancel the job and tell Claude.
  (Do not use a plain `diff` of the two files: `config.yaml` gained new keys after `p3b_joint` was trained, so `diff` shows many harmless lines.)
- [ ] When the log has ended (`ls results/phase3b_joint_loso/p3b_joint_on_${X}/summary.csv`), make sure every prediction file exists (fast; re-uses saved predictions):
  ```bash
  phd run -p shr_gpu -ng 1 -GR H100 -l outputs/c1b/eval_p3b_joint_on_${X}.txt -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python main.py --mode evaluate --tag p3b_joint_on_${X}
  ls results/phase3b_joint_loso/p3b_joint_on_${X}/predictions_*_{dev,test}.npz
  ```
- [ ] CPU recalibration (all new tags in one call, comma-separated; add the case-A tag too if both cases happened):
  ```bash
  env/bin/python tools/recalibration_suite.py --tags p3b_joint_on_${X} --extra_refs oracle_bayes,all_dev_cuts --noninf_margin 0.02 --ref_prevalences 0.0617,0.2227 --extra_aggregate MEAN_NO_IDRID=messidor,ddr,deepdrid --constrained --per_grade --joint_summary --out_dir results/master/recal_loso --fig_dir results/master/recal_loso/figures 2>&1 | tee outputs/c1b/recal_loso.txt
  ```
- A job died (time limit, node) → submit exactly the same line again; it resumes from the last finished fold.
- Out of memory → add `batch_size=8 grad_accum=2 grad_checkpointing=true` after `joint_w=0.5` and re-submit.

---

## F. Collect, transfer, push

### F1 — Server: collect (≈ 1 min)

- [ ] Run (repo root):
  ```bash
  bash review1_runs/collect_review1_outputs.sh
  ```
- **Expected end:** the content of `MISSING_REVIEW1.txt`, then `collected N files, M missing/skipped -> X.XM  .../DR/paper_inputs_review1.zip`.
- `MISSING REQUIRED: ...` → a Part-2 output is absent: run that step (see the map in section M), then F1 again.
- `MISSING OPTIONAL (...)` is expected for steps you did not run (e.g. C1b when P2-8 said skip).
- The script stages into `review1_stage/paper_inputs/` and never touches the server's own `paper_inputs/`. It leaves out `recal_draws.csv`, `head_preds/`, features and prediction `.npz` files. Files above 90 MB are listed as `TOO LARGE`.
- Zip failed → Plan B: `tar czf paper_inputs_review1.tgz -C review1_stage paper_inputs`, and on the Mac use `tar xzf` instead of `unzip -o`.

### F2 — Server → PC → Mac (≈ 5 min)

- [ ] WinSCP: in `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR` drag `paper_inputs_review1.zip` to the PC.
- [ ] Move it to the Mac, into `/Users/meheraj/Documents/MODAL-Net/` (the repo root).

### F3 — Mac: unzip, commit, push (≈ 2 min)

- [ ] Run:
  ```bash
  cd /Users/meheraj/Documents/MODAL-Net
  unzip -o paper_inputs_review1.zip && rm paper_inputs_review1.zip
  cat paper_inputs/MISSING_REVIEW1.txt
  git add paper_inputs && git commit -m "review1 outputs" && git push
  ```
- Only `paper_inputs/` goes to git. **Never `git add results/` or `paper/`** (and not `review1_runs/review1_code.tgz`).
- If `git push` asks for credentials, use the line you used before:
  `git -c credential.helper= push https://msrbd-spec@github.com/msrbd-spec/MODAL-Net.git main`
- [ ] Tell Claude: **"review-1 results pushed"** and paste the content of `MISSING_REVIEW1.txt` (or "none").

---

## M. Map: review comment → step → output → what it answers in the paper

Short names: `recal_r1/` = `results/master/recal_r1/`, `recal_unseen/` = `results/master/recal_unseen/`.

| Comment | Step | Output file(s) (under `paper_inputs/`) | What it answers |
|---|---|---|---|
| C1 selection used the same sites | C1a = P2-2 | `results/master/loso_selection/loso_winners.csv`, `loso_arms.csv`, `phase_tables/` | Is the main model the same when each site is left out of selection? (Implementation 4.5, Suppl. LOSO table) |
| C1 | C1b = P3-3 | `results/master/recal_loso/recal_summary.csv`, `recal_compare.csv`; `results/phase3b_joint_loso/*/summary.csv` | Results of the LOSO-chosen model at the left-out site |
| C1 truly unseen site | C1c = P3-2 | `splits/external/summary_sustech.csv`, `exclusions_sustech.csv`, `results/master/recal_unseen/*` | Does the finding hold at a site that played no part in any decision? (Table 1, 3.1, Results) |
| C2 "mainly misplaced boundaries" | C2a = P2-6 | `results/master/gap_decomposition.csv` | Share of the internal–external gap recovered at each site's grade mix (abstract, 5.2, 6.1, conclusion) |
| C3 like-for-like reference | C3a = P2-4, P2-5 | `recal_r1/recal_compare.csv` (reference `all_dev_head_ft`, `noninf_margin`, `noninf_pass`), `recal_r1/fewshot_head_draws.csv`, `fewshot_head_lambda.csv` | Is head fine-tuning with 100 labels non-inferior (δ = 0.02) to head fine-tuning on all DEV labels? (abstract, 5.5, `tab:fewlabel`) |
| C4 clinical trade-off per grade | C4a = P2-5 | `recal_r1/recal_summary.csv` columns `recall_0..4`, `cm_i_j` | Per-grade recall of every rule, few-label rules included (`tab:clinical`, Suppl. S8) |
| C4 | C4b = P2-5 | `recal_r1/recal_summary.csv` methods `all_dev_cuts_g14`, `all_dev_cuts_sens80`, `fewshot_g14`, `fewshot_sens80` (`feasible_share`) | Can constrained cut-points keep grade-1/4 recall or 80 % referable sensitivity and still gain QWK? |
| C4 | C4c = P2-7 | `results/figures/figS_confusion_recal.png/.pdf` | Confusion matrices after recalibration (new Suppl. figure) |
| C5 realistic prevalence | C5a = P2-5 | `recal_r1/recal_summary.csv` columns `referrals_per_1000_p0.0617`, `missed_per_1000_p0.0617`, `..._p0.2227` | Referrals and missed eyes per 1,000 at 6.17 % and 22.27 % (`tab:clinical`, 6.4) |
| C6 per-site few-label, IDRiD effect | C6a = P2-5 | `recal_r1/recal_summary.csv` / `recal_compare.csv` rows `MEAN_NO_IDRID`, columns `qwk_lo_joint`, `qwk_hi_joint` | Does the ordering hold without IDRiD, with joint intervals? (5.5, Suppl. S7) |
| C7 label-free claim | C7a = P2-3 | `results/master/ls_diag/ls_diagnostics.csv`, `em_starts.csv`, `class_conditional.csv`, `prior_vectors.csv` | Is the zero grade-0 prior a true MLE under a violated label-shift assumption, not an EM artefact? (5.4, Suppl. S6) |
| C7 | C7b = P2-5 | `recal_r1/recal_summary.csv` methods `bn_mlls_bcts_quantile`, `bn_mlls_bcts_bayes`, `bn_bbse_quantile` | Does BN adaptation before prior estimation rescue the label-free route? (6.2) |
| C8 literature table | — | none (writing only) | — |
| C9 focus, XAI | C9a = P3-1 | `results/phase3b_joint/p3b_joint/xai/boundary_*/` (`xai_selection.csv`, `fig_xai_boundary.*`), `results/figures/xai_boundary_ddr_test__messidor_test.*` | CAMs of external images where only the fixed boundary misplaces the grade (new main-text figure, 5.7) |
| all | S6, S7 | `review1_runs/bundle_verify.txt`, `outputs/review1/*.txt` | The exact code version and the console output of every run |

## T. Time estimates

| Block | Steps | Time |
|---|---|---|
| Preparation | S1–S7 | ≈ 45–70 min (tests 15–40 min; + SUSTech download on the PC) |
| Part 2, CPU | P2-2 … P2-7 | ≈ 1.5–3 h in total (P2-5 is the longest, 30–60 min) |
| Part 3, GPU | P3-1 XAI | ≈ 20–30 min (can run during Part 2) |
| Part 3, GPU + CPU | P3-2 SUSTech | ≈ 2–3 h wall clock: dedup 10–60 min, splits 1 min, evaluate 15 min, BN + features 15 min (parallel), CPU recal 30–60 min |
| Part 3, optional | P3-3 C1b | case A: 15–30 min CPU; case B: ≈ 5 GPU h per model (`p3b_joint` took 4.7 GPU h) + 15 min evaluate + 15–30 min CPU |
| Collect + push | F1–F3 | ≈ 20 min |

Total GPU: under 1 day (about 1 GPU hour without C1b). Everything fits the 2–3 day budget.

## X. If something goes wrong

| Message / symptom | Fix |
|---|---|
| `$'\r': command not found` when running a `.sh` | `sed -i 's/\r$//' review1_runs/*.sh`, then run it again |
| `BUNDLE NOT OK` | do not run anything; send Claude `review1_runs/bundle_verify.txt` |
| a test `failed` | stop; send `tail -40 outputs/review1/p2_1_tests.txt` |
| `Existing output files are never overwritten` / figure exists (P2-6, P2-7) | add `--overwrite` to that line |
| `--set key ... does not exist` | typo in a `--set` key; copy the line again from this file |
| `--set only_sets=... is supported only with --mode ...` | only `dedup_external`, `make_external_splits`, `evaluate`, `target_adapt`, `extract_features` take `only_sets` |
| `make_external_splits` asks for `dedup_external --set only_sets=[sustech] first` | run P3-2 b, then c again |
| a `phd run` job died | submit exactly the same line again (it resumes) |
| out of memory (GPU) | see the hint at that step |
| anything else | stop that step; send Claude the last 30 lines of its log |

## R. Reporting rule (fixed before any result was seen)

- **R-always** — reported whatever the outcome; an unfavourable result softens the claim, it is never hidden: C2a recovered share, C3a (all-DEV head fine-tuning and the 0.02 margin test), C4a, C5a, C6a, C7a.
- **R-optional** — extra experiments. If the result weakens the paper, it is left out entirely (no table, no mention, no limitation sentence), and the claim it would support is not made: C1a, C1b, C1c, the oracle part of C2a, C4b, C7b, C9a.
- Run every step anyway. The decision is Claude's, after reading the CSVs, by this rule. Never choose or drop a run because of a TEST number.
