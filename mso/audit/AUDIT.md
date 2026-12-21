# Audit of the full candidate (branch exp/full-candidate)

Public score of `submission_full_candidate.csv` was 0.4620, the same as `submission_generator_blend.csv`.

## Verdict

No bug explains the flat public score. Rows are aligned and nothing leaks. The same-batter code matches the
independent `samebatter.py`. Two real problems were found:

1. **Overstated validation gain (method, the main finding).** `exp_variants.py` cross-fitted the strengths
   (same-batter lambda, five-trend vector) on the other folds of the *same* validation season. That never
   uses a fold's own labels, but it breaks the "fit on earlier seasons" rule: the 2025 five-trend vector
   (six-hit coefficient 1.39) differs a lot from the 2024 one (0.36). With strengths learned on the
   previous season, the gain drops from +0.0014 to +0.0005 (2025 blend macro-F1 0.45480 -> 0.45529), and
   the **five-fielder trend fails the keep rule**: it lowers 2025 blend macro-F1 (0.45549 -> 0.45529) and
   2024 macro-F1 (0.44960 -> 0.44932), even though log loss improves.
2. **Bug in the rebuilt earlier balls of the test path (small effect).** Inherited from `samebatter.py`:
   - `prev_ball` of every delivery-1 earlier ball is set to the first test row's `prev_ball` ('2'). The real
     value is unknown. This is wrong in 71% of delivery-1 earlier balls (31% of all earlier balls).
   - `fielders_out` is copied from the later row, but it differs from the real earlier value in 29% of cases.

   Effect, measured by running the exact test path on validation rows: earlier-ball probabilities are off by
   a mean of 0.014; generator log loss is worse by 0.00004 (2025); blend macro-F1 by about 0.0001-0.0002.
   This is too small to matter.

**Fix:** `full_candidate_fixed.py` marginalises the two unknowns the way `posterior.conditional_evidence`
does, and drops the five-fielder trend (`--five` re-enables it). It writes
`submission_full_candidate_fixed.csv`.

## Checks

| # | Check | Result |
|---|---|---|
| 1 | Same-batter-only vs `samebatter.py` (2024 strengths) | Same lambda gives probabilities within 2.9e-14 and 0 label differences. Same 67,244 earlier balls, striker mask and residual (1.7e-13). My 2024 lambda (rebuilt striker instead of the true striker) gives 3 label differences. |
| 2 | Where the 779 changed labels sit | 85.5% have earlier same-batter balls; 89.2% have a non-zero five-trend; 1.0% (8 rows) have neither. Those 8 move only because `macro_rule` is a global soft-count rule. |
| 3 | Row alignment | sample_submission == test.csv == submission order. Written labels == recomputed. The test generator equals the cached one (1.8e-14). |
| 4 | Test vs validation features | Same functions. Five-trend: mean -0.0016 / -0.0014, sd 0.066 / 0.083, non-zero 0.86 / 0.89. The larger test sd is explained by 2.2x more current-season support (21,973 vs 9,948 non-forced states) and therefore less shrinkage. Same-batter residual: L1 mean 1.25 / 1.21, non-zero 0.637 / 0.631, per-class means within 0.012. |
| 5 | Leakage | All 92,473 validation pairs point to an earlier delivery of the same match, innings and over; test offsets are > 0. Five-trend support has no fold-f matches and no labels. Crossfit fits on ff != f. |
| 6 | Test path on validation rows | Its target logits equal `exp_validate` (asserted). With 2024 strengths, 2025 blend F1 is 0.45511 (test path) vs 0.45529 (validation path), not 0.4562. The 0.4562 needs in-season strengths. |

Note: the same-batter residual has non-zero class means (dot +0.11, single -0.16, wicket -0.09). This comes
from strike rotation: if the same batter is on strike again, the earlier ball was rarely a single and never a
wicket. It is legitimate visible-history information, and validation and test match.

## Validation table (strengths from the other season; for 2026 both seasons are earlier)

| Variant | 2024 gen ll / F1 (folds) | 2025 gen ll / F1 | 2025 blend ll / F1 (folds) |
|---|---|---|---|
| Baseline (0.4620 upload) | 1.23595 / 0.44876 (0.44755 / 0.44889 / 0.44971) | 1.23659 / 0.45360 | 1.23556 / 0.45480 (0.44765 / 0.45902 / 0.45765) |
| Full candidate, as submitted (test path) | — | 1.23511 / 0.45414 | 1.23461 / 0.45511 (0.44861 / 0.45875 / 0.45787) |
| Same-batter + five-trend (validation path) | 1.23454 / 0.44932 (0.44791 / 0.44917 / 0.45077) | 1.23507 / 0.45432 | 1.23457 / 0.45529 (0.44855 / 0.45921 / 0.45801) |
| Same-batter only (validation path) | 1.23466 / 0.44960 (0.44787 / 0.44980 / 0.45101) | 1.23543 / 0.45422 | 1.23487 / 0.45549 (0.44872 / 0.45964 / 0.45801) |
| **Fixed candidate** (same-batter only, fixed test path) | 1.23466 / 0.44955 (0.44780 / 0.44955 / 0.45117) | 1.23544 / 0.45423 | 1.23488 / 0.45528 (0.44891 / 0.45939 / 0.45744) |

2024 rows use strengths from 2025, which is a later season; use them only as a second look. The expected
honest gain is about +0.0005 macro-F1, well inside public-board noise (about ±0.001). A flat public score is
what these numbers predict.

`submission_full_candidate_fixed.csv` changes 700 labels vs the 0.4620 upload, 258 vs the full candidate and
125 vs `samebatter.py`.

## Scripts (run from mso/)

- `audit/samebatter_dump.py`: copy of `samebatter.py` that also saves its arrays.
- `audit/audit_checks.py`: checks 1-5.
- `audit/test_path_2025.py YEAR [fix] [nofive]`: check 6, the test path on validation rows.
- `audit/honest_table.py`: variant table with strengths from the other season.
