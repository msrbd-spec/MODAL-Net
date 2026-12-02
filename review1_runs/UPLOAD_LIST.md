# Review 1: upload list (server → GitHub → Mac)

Same content as the UPLOAD LIST section at the end of paper/Reviews/Review-1/REVIEW1_TODO.md (kept here because paper/ is not in git).

All paths are relative to the server repo root `/home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR`. On the Mac, every file goes under `MODAL-Net/paper_inputs/` with the **same relative path**. For example, the server file `results/master/gap_decomposition.csv` goes to `MODAL-Net/paper_inputs/results/master/gap_decomposition.csv`.

### Recommended way: one zip (yes, zip it)

The files are about 70–150 small files: CSVs, PNG/PDF figures and logs. Together they come to roughly 10–60 MB before zipping and a few MB to about 20 MB after. That is small, so **zip it**. One file is easier to move through WinSCP, and every path stays correct.

```bash
cd /home/sr5/imam.bokhary/project/LTA/Prepare_Data/envs/DR
bash review1_runs/collect_review1_outputs.sh          # builds paper_inputs_review1.zip in the repo root
cat review1_stage/paper_inputs/MISSING_REVIEW1.txt    # what was not found (REQUIRED / OPTIONAL)
ls -lh paper_inputs_review1.zip
```

- If the zip is bigger than about 90 MB, tell Claude first. GitHub refuses single files over 100 MB.
- If zipping fails, use `tar czf paper_inputs_review1.tgz -C review1_stage paper_inputs`.
- WinSCP `paper_inputs_review1.zip` → PC → Mac repo root (`MODAL-Net/`). Then on the Mac:
  ```bash
  cd /Users/meheraj/Documents/MODAL-Net
  unzip -o paper_inputs_review1.zip && rm paper_inputs_review1.zip
  git add paper_inputs && git -c user.name=msrbd -c user.email=mhasan.srbd@gmail.com commit -m "review1 outputs" -- paper_inputs && git push
  ```
- Then tell Claude "review-1 results pushed" and paste the content of `MISSING_REVIEW1.txt`.

### Where to put it on GitHub (direct upload from the server PC, without the Mac)

- **GitHub folder:** `review1_outputs/` in the repo `msrbd-spec/MODAL-Net`, branch `main`. Its README already exists:
  https://github.com/msrbd-spec/MODAL-Net/tree/main/review1_outputs
- **Upload:** open that folder → *Add file* → *Upload files* → drop `paper_inputs_review1.zip` → *Commit changes* to `main`.
- **Browser limit:** 25 MB per file. If the zip is bigger, split it on the server first:
  ```bash
  split -b 20m paper_inputs_review1.zip paper_inputs_review1.zip.part_
  ```
  Then upload every `paper_inputs_review1.zip.part_*` file to the same folder.
- **Do not upload the unzipped folders one by one.** The zip keeps every path correct.
- **Claude unpacks it later on the Mac:**
  1. `git pull`
  2. `cat review1_outputs/paper_inputs_review1.zip.part_* > review1_outputs/paper_inputs_review1.zip`, only if the zip was split
  3. `unzip -o review1_outputs/paper_inputs_review1.zip`, which puts every file under `MODAL-Net/paper_inputs/<same server path>`
- **Alternative (old way, through the Mac):** WinSCP the zip to the Mac repo root, `unzip -o`, then `git add paper_inputs`, commit and push. Use one way, not both.

### What the zip contains (also the manual list if you copy files by hand)

**0. Checks and logs (REQUIRED)**

| Server path | What it is |
|---|---|
| `review1_runs/bundle_verify.txt` | proof that the code on the server matches the tested bundle |
| `outputs/review1/*.txt` | console logs of every Part-2 step; Claude reads the printed RESULT and verdict lines |

**Part 2: CPU (REQUIRED)**

| Server path | Review | What it is |
|---|---|---|
| `results/master/loso_selection/loso_winners.csv` | C1a | winner per stage and left-out site; `same_as_lineage`, `margin_any` with CI |
| `results/master/loso_selection/loso_arms.csv` | C1a | every arm under every selection |
| `results/master/loso_selection/phase_tables/` (whole folder) | C1a | copies of the report-only phase tables |
| `results/phase2b_preprocess/WINNER.txt`, `results/phase3b_joint/WINNER.txt` | C1a | the winners LOSO is compared with |
| `results/master/ls_diag/ls_diagnostics.csv` | C7a | EM multi-start, `starts_agree`, `mle_confirmed`, LL(MLE) vs LL(true), BCTS |
| `results/master/ls_diag/em_starts.csv` | C7a | the solution from each start |
| `results/master/ls_diag/class_conditional.csv` | C7a | P(grade k \| true grade j) on DEV vs APTOS OOF, with CI (key cell P(1\|0)) |
| `results/master/ls_diag/prior_vectors.csv` | C7a | full estimated prior vectors per site (Supplementary Table S6) |
| `results/master/ls_diag/ls_notes.csv` | C7a | notes and warnings |
| `results/master/recal_r1/recal_summary.csv` | C3a C4a C4b C5a C6a C7b | every rule per site and MEAN / MEAN_NO_IDRID: QWK + joint CI, recall_0..4, cm_i_j, feasible_share, referrals/missed per 1,000 at 0.0617 and 0.2227 |
| `results/master/recal_r1/recal_compare.csv` | C3a C6a | paired differences; `noninf_pass` (head FT n=100 vs all-DEV head FT and vs all-DEV cut-points) |
| `results/master/recal_r1/recal_fitted.csv` | C4b | fitted cut-points, priors, `feasible` flags |
| `results/master/recal_r1/recal_notes.csv` | all | what was skipped and why |
| `results/master/recal_r1/prevalence_estimates.csv` | C7a/C7b | prior estimates including the BN-then-estimate variants |
| `results/master/recal_r1/binary_operating_points.csv`, `ordinal_discrimination.csv`, `indist_control.csv`, `aptos_dup_sensitivity.csv` | context | same tables as R3, recomputed |
| `results/master/recal_r1/fewshot_head_draws.csv` | C3a C4a | head fine-tuning per draw, including the all-DEV row (n = −1) and per-grade columns |
| `results/master/recal_r1/fewshot_head_lambda.csv` | C3a | the λ chosen per site and n |
| `results/master/recal_r1/figures/*.png`, `*.pdf` | figures | updated recalibration figures |
| `results/master/gap_decomposition.csv` | C2a | gap share recovered (MEAN ratio of means; `share_defined` per site) |
| `results/figures/figS_confusion_recal.png`, `.pdf` | C4c | confusion matrices after recalibration (new supplementary figure) |

**Part 3: GPU (OPTIONAL, only if the step was run; R-optional results)**

| Server path | Review | What it is |
|---|---|---|
| `results/phase3b_joint/p3b_joint/xai/boundary_*/xai_selection.csv` | C9a | which external images were chosen, and why |
| `results/phase3b_joint/p3b_joint/xai/boundary_*/xai_boundary_candidates.csv` | C9a | number of candidates per grade |
| `results/phase3b_joint/p3b_joint/xai/boundary_*/xai_caption_notes.txt` | C9a | caption notes |
| `results/phase3b_joint/p3b_joint/xai/boundary_*/fig_xai_boundary.png`, `.pdf` | C9a | the CAM figure, per site and combined |
| `results/phase3b_joint/p3b_joint/xai/boundary_*/*/*.png` | C9a | the single CAM panels |
| `results/phase3b_joint/p3b_joint/xai/boundary_*/xai_boundary_maps.npz` | C9a | the maps, for a redraw (small, capped at 25 MB) |
| `results/figures/xai_boundary_*.png`, `.pdf` | C9a | copy of the combined figure |
| `outputs/xai/p3b_joint_boundary.txt` | C9a | GPU log |
| `splits/external/summary_sustech.csv` | C1c | SUSTech DEV/TEST grade counts |
| `splits/external/exclusions_sustech.csv` | C1c | images removed as duplicates of training images |
| `splits/external/manifest.json` | C1c | split manifest with the new `added_sets.sustech` entry |
| `results/phase0_protocol/audit/duplicates_external_sustech.csv` | C1c | duplicate audit |
| `results/phase3b_joint/p3b_joint/target_adapt/bn/summary_sustech.csv`, `adapt_log_sustech.csv` | C1c / C7b | BN adaptation on SUSTech |
| `results/phase3b_joint/p3b_joint/features/reproduction_check_sustech.csv` | C1c | feature extraction reproduces the predictions |
| `outputs/sustech/*.txt` | C1c | logs of the SUSTech jobs |
| `results/master/recal_unseen/` (the same CSVs as `recal_r1`, plus figures) | C1c | all recalibration rules on SUSTech; read only the `sustech` rows |
| `results/master/recal_loso/` (the same CSVs as `recal_r1`, without the head files) | C1b | only if LOSO asked for it |
| `results/phase3b_joint_loso/<tag>/summary.csv`, `metrics_long.csv`, `per_class.csv`, `binary.csv`, `calibration.csv`, `cutpoints.csv` + `checkpoints/<tag>/config_snapshot.yaml` | C1b | only if the extra model was trained |
| `outputs/c1b/*.txt` | C1b | logs |

### Do NOT upload

These are too big and are not needed for the paper:
- `results/master/recal_r1/recal_draws.csv`, `recal_unseen/recal_draws.csv`
- `results/master/*/head_preds/*.npz`
- `results/**/features/*.npz`
- `results/**/predictions_*.npz`
- `checkpoints/**/*.pt`
- the per-image split files `splits/external/sustech_{dev,test}.csv`

The collect script already leaves all of these out. Never bring the Mac's `results/` or `splits/` back to the server.
