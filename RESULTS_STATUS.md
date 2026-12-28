

Explored everything — **stop; you cannot run the P2 steps yet.** Not your mistake: the review-3 RUNBOOK assumes the **Mac repo's layout**, and this server genuinely lacks several files its run commands execute.

## Status (verified by md5)
- `review3_code.tgz` — already unpacked on the server, **all 3 files match `review3_code.md5`** ✓
- `review3_base.md5` — 10/10 review-2 base files confirmed (the 1 "fail" is the intentionally-replaced `recalibration_suite.py`) ✓
- messidor-2 pairing CSV ✓, exam groups ✓, `ls_diag/class_conditional.csv` ✓, splits ✓

## Missing on the server — and needed by the run steps
| Missing file | Needed by |
|---|---|
| `tools/fit_thresholds.py` | **P2-1 (6 runs) + P2-2 (4 runs) — core of review 3** |
| `tools/make_paper_tables.py` (+ its `src/paper/tables.py` chain — server has only old `src/evaluation/tables.py` w/o new option) | **P2-3** |
| `results/master/review1_out/` + `review2_out/` (176 files each — these live on Mac/GitHub, never on the server) | **P2-4** |
| `tests/test_thresholds.py`, `tests/test_audit_thresholds.py` | **S6** (`176 passed`) |
| `configs/phase2b_preprocess.yaml` w/ `calib` keys; server WINNER.txt has no `calib ` line | S3b + intended P2-1 (without it, every arm silently falls back to the DEV cutpoint = not the experiment) |
| `splits/external/messidor-2.csv` (ours is in `datasets/Messidor_2/` — trivial) + no `server_verify_bundle.sh` in the folder (md5 done manually) | minor |

S1 ("copy the whole Mac repo over the server") was not done — and merging Mac's `results/` over the server's would be risky anyway; the previous reviews worked the other direction (code tgz → server).

## Run this now (the only safe thing), then send Claude the message
```bash
env/bin/python -m pytest -q -p no:warnings tests/test_review3_tools.py tests/test_recalibration.py tests/test_recal_r1.py tests/test_fewshot_head_r1.py 2>&1 | tee outputs/review3_s6_partial.txt | tail -3
```
mkdir -p outputs first if needed. This at least confirms the new `--messidor_clean_test`/`--messidor_exam_groups` code compiles and review-1/2 behaviour is intact.

## Message to Claude (paste-ready):
> Review-3 prep on the server: review3_code.tgz unpacked, all 3 md5 match; 10/10 base files confirmed. But the RUNBOOK's run commands need files that are not on the server and not in review3_code.tgz: `tools/fit_thresholds.py` (P2-1/P2-2), `tools/make_paper_tables.py` + the `src/paper/tables.py` chain (P2-3), `configs/phase2b_preprocess.yaml` with the calib keys (server WINNER.txt has no `calib ` line), `tests/test_thresholds.py` + `tests/test_audit_thresholds.py` (S6 expects 176 passed), and `results/master/review1_out/` + `review2_out/` (176 each — only on Mac/GitHub, needed by P2-4). The server repo is the review-2 server layout, not the restructured Mac repo (no `src/models/registry.py`, no `src/paper/`). Please send a review3 code.tgz (+md5) with those files (or tell me to merge the whole Mac repo into the server repo as one tree, and how to handle configs/datasets paths). Also: our pairing CSV is at `datasets/Messidor_2/messidor-2.csv` (not `splits/external/`), and the interpreter is `env/bin/python` (no `.venv`).

Once Claude ships the missing files (or redirects paths), I'll give you the exact sequential command list for P2-1 → P2-4 → P2-5 → F1/F2 with `env/bin/python` substitutions — nothing else is runnable meaningfully until then.

