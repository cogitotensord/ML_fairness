---
title: Demo numbers for script
type: reference
term: Fall 2026
course: SCI 1105
tags:
  - area/school
  - course/sci-1105
  - project/algorithmic-fairness
related:
  - "[[Script draft]]"
source: "[[algorithmic_fairness_demo.py]]"
---

> [!info] Source
> Numbers from running `algorithmic_fairness_demo.py` unchanged (SEED 1105), measured on the 700 held-out test applicants (350 per group). Run 2 uses the demo's own "Approx. equal opportunity" preset, chosen on validation data.

## Visuals
- Run 1: ![[demo_run1_single_threshold.png]]
- Run 2: ![[demo_run2_equal_errors.png]]
- Calibration: ![[demo_calibration.png]]

## Base rates (share who would repay)
| | Group A | Group B |
| :--- | :--- | :--- |
| Repay rate | 80% | 37% |

## Run 1: one threshold (0.50 for both)
| Metric | Group A | Group B | Gap |
| :--- | :--- | :--- | :--- |
| Creditworthy denied (FNR) | 2.1% | 48.1% | 46 pts |
| Defaulters approved (FPR) | 63.8% | 17.2% | 47 pts |
| Approved who repay (PPV) | 86.2% | 63.8% | 22 pts |
| Approval rate | 91.1% | 30.0% | |

Overall accuracy 78.6%. The score is calibrated within each group (see the calibration chart).

## Run 2: separate thresholds (A 0.66, B 0.26)
| Metric | Group A | Group B | Gap |
| :--- | :--- | :--- | :--- |
| Creditworthy denied (FNR) | 11.0% | 19.4% | 8 pts |
| Defaulters approved (FPR) | 49.3% | 48.0% | 1 pt |
| Approved who repay (PPV) | 88.0% | 49.5% | 38 pts |
| Approval rate | 81.1% | 60.0% | |

Overall accuracy 72.0%.

> [!caution] Not in the script yet
> - In Run 1, PPV is **not** equal (86% vs 64%). What holds in Run 1 is calibration of the score, not predictive parity after thresholding.
> - The demo's "Approx. equalized odds" preset (0.93 / 0.65) approves only 22% / 15% of applicants at 55% accuracy. Avoid it for the video.
