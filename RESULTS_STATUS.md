review-2 results pushed (review2_outputs/, 10 subfolders). R2-10: everything present; head-ranking grade mismatch 0.0; __BUT__ recal_r1_exam max |QWK point change| vs Review-1 = 1.11e-02 (expected 0) and recal_unseen_exam = 1.39e-03 — full lines pasted above; median Messidor-2 interval widths widen 0.0777→0.0836 / 0.0734→0.0801 under exam clusters. R2-1 ran in heuristic mode (889 groups, {1:34, 2:855}, 329 exams split DEV/TEST). R2-6b repro check: 4420/4420 rows matched, max |diff| 0.0.
review2/recal_r1_exam: rows 1740 (Review 1: 1740), compared 1740, max |QWK point change| 1.11e-02 -> CHECK (tell Claude)
review2/recal_unseen_exam: rows 606 (Review 1: 606), compared 606, max |QWK point change| 1.39e-03 -> CHECK (tell Claude)
Messidor-2 QWK interval width, median: r1_exam 0.0777 -> 0.0836; unseen_exam 0.0734 -> 0.0801
messidor exams: mode heuristic, groups 889, sizes {1:34, 2:855}, exams split across DEV/TEST 329
head ranking: max grade mismatch vs Review-1 head_preds = 0.0 (expected 0)
