# review3_outputs

Server results of the Review-3 runs (see `review3_runs/RUNBOOK.md`, sections C and U).
Upload the subfolders of the server folder `review3_upload/` here, keeping their names:

| Subfolder | Step | Files |
|---|---|---|
| `messidor_clean/` | R3-1 | `messidor_test_clean.csv`, `messidor_clean_report.json` |
| `recal_r1_exam_clean/` | R3-2 | `recal_summary.csv`, `recal_compare.csv`, `recal_notes.csv`, `ordinal_discrimination.csv`, `binary_operating_points.csv` |
| `recal_unseen_exam_clean/` | R3-3 | the same 5 files |
| `logs/` | all | `bundle_verify.txt`, `outputs/review3/*.txt` |
| `reproducibility/` | C1 | `splits/` (real APTOS folds, Messidor-2 DEV/TEST ids, APTOS test ids), `splits_external/` (frozen external split lists with `id_code` and `group` only, `exclusions.csv`, `manifest.json`), `configs/` (leave-one-site-out model configs) |

Only CSV, JSON, YAML and TXT files. No zip, no `.npz`, no image paths, no grades in the split lists.
