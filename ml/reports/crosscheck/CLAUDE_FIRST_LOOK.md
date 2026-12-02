# First look at the 19 unflagged change candidates

Reviewer: Claude (an AI assistant), one reviewer, looking at the figures in this folder. This is NOT a human-verified result and not an accuracy figure.
Imagery is Sentinel-2 at 10 m, so roads, tracks, canals and field edges are hard to tell apart. Verdicts are in the claude_verdict columns of crosscheck_sheet.csv; the verdict and notes columns are left blank for the project owner.

| Verdict | Count | Candidates |
| --- | --- | --- |
| real_likely (no linear feature in 2019, clear one in 2024) | 2 | 0076, 0110 |
| already_there (a linear feature is visible in 2019; the model missed it) | 10 | 0023, 0029, 0045, 0052, 0087, 0088, 0132, 0138, 0199, 0233 |
| unsure | 7 | 0041, 0048, 0053, 0057, 0079, 0082, 0084 |

Reading: between 2 of 19 (about 11%) and 9 of 19 (about 47%, if every unsure one were real) of these unflagged candidates could be real new roads. These are the candidates with no warning flag, so the other 277 are expected to be worse. This supports the year-bias finding: most "new roads" are roads the 2019 map missed.
Caveats: one reviewer, not independent, no ground truth, 19 candidates only, not a random sample.
