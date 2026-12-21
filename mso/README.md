# ML Super Over | generator blend

The candidate is `submission_generator_blend.csv`. The preserved 0.4545 submission is `baseline/submission_pp.csv`. Use the candidate CSV directly. It already includes sampling correction. No command in this project needs access to the competition site.

Read `Validation_Audit.md` for the six weights, both decision rules, uncertainty and the original reference discrepancy. The public score of the new candidate is unknown.

## Recreate the candidate from caches

Use Python 3.12 from the extracted `mso` directory. The commands assume the extracted competition tables are in a sibling directory called `data`. You can also pass the path to the original dataset ZIP to the individual scripts. Keep the working directory at the package root. Use a fresh copy of this package to reproduce experiments. The scripts never need write access to the original solution directory.

```bash
python -m pip install -r requirements.txt
python finalize.py ../data --cached
python checks.py ../data
python replay.py ../data --grid
```

The first Python script checks row IDs and class order, recreates the baseline bytes, scores the raw and adjusted 2025 reference and the selected blend, and writes the CSV if absent. If a candidate already exists, it verifies byte equality. A mismatch fails the run. The third script verifies both weight sweeps and simulates 1,000 sets of one draw per match. The fast path needs no training.

The expected candidate SHA-256 is `82d123d878cfe61cb147ad92dcdd388257345bfc5e4e262baf331863890a01c8`. Its 30,000 labels differ from the preserved CSV in 2,989 places. The corrected 2025 baseline scores 0.449693 and the final candidate scores 0.454798.

## Recompute the generator from the provided data

```bash
python rebuild_test.py ../data
```

This path performs inference from the fitted 2022–25 player coefficients, frozen per-row selection offsets, competition inputs and original raw V2 probabilities. It recomputes auxiliary historical fits and the 2026 player updates. The candidate probabilities are used only to check the result. Using the original array as an independent input is also supported.

```bash
python reproduce.py ../data ../probs.zip
python rebuild_test.py ../data --raw ../probs.zip
```

The original raw array can also be provided as `test_probabilities.npy`. The second command was tested against the supplied dataset ZIP and raw archive with zero difference from the stored blend. To additionally refit the generator coefficients and selection model, append `--refit-generator` to that command. This slower numerical refit can depend on installed libraries and CPU. The frozen path is the verified reproduction.

## Audit against the supplied 2025 cache

Place the original `oof_2025_cache.zip` and `probs.zip` next to the extracted `mso` folder for these commands.

```bash
python replay.py ../data --oof ../oof_2025_cache.zip --grid --restore
python aligned.py ../data ../oof_2025_cache.zip
python components.py ../data ../oof_2025_cache.zip
python signals.py ../data ../oof_2025_cache.zip
python finalize.py ../data ../probs.zip ../oof_2025_cache.zip
```

The first command verifies every supplied validation ID, label, match, fold, innings and delivery, checks the sampling factors and component mixture, and restores compact copies of the intermediate arrays from the packaged caches. The remaining scripts use these copies. The supplied evaluator is archived unchanged under `baseline/eval_2025.py`. Its output on the selected probability blend is in `results/supplied_evaluator.txt`. Its multiplier decoder yields 0.4534. The selected soft-count decoder is implemented in `model.macro_rule`.

## Probability files

All arrays are in original competition order. Load each NPZ with `allow_pickle=False`. Each probability archive includes string arrays `id` and `classes`. Class order is dot, single, double, four, six, wicket, extra.

| File | Contents |
|---|---|
| `probabilities/2024.npz` | Supplementary 2024 generator predictions and evidence variants |
| `probabilities/2025.npz` | 64,328 validation rows with `reference_raw`, `reference_adjusted`, `generator`, `candidate`, the earlier sparse V2 probabilities and alternative generator evidence |
| `probabilities/2026.npz` | 30,000 rows with the original raw probabilities, corrected reference, generator before and after its conditional adjustment, and the exact final mixture |
| `probabilities/holdout_design.npz` | Validation IDs, fold, evaluation weight and sparse sample positions. Never use as model inputs |
| `cache/sampling_*.npz` | Centered log selection offsets for each year, keyed by ID |
| `cache/sparse_components.npz` | Individual earlier V2 components for folds 1 and 2 |
| `fitfiles/*.json` | Fitted multinomial coefficients and historical field profiles |

```python
import numpy as np
import pandas as pd

with np.load("probabilities/2026.npz", allow_pickle=False) as z:
    p = 0.75 * z["generator"] + 0.25 * z["reference_adjusted"]
    assert np.array_equal(p, z["candidate"])
    view = pd.DataFrame(p, columns=z["classes"], index=z["id"])
    print(view.head())
```

The 2025 reference is stored at the supplied six-decimal precision and rows can sum to one within three parts per million. The 2026 mixture is normalized to floating-point precision. Do not multiply either adjusted matrix or the final mixture by another correction.

## Source map and optional refits

- `history.py`, `protocol.py` and `checks.py` implement prefix reversal, match-disjoint validation, evaluation weights and invariants.
- `model.py`, `variants.py`, `posterior.py`, `prefix.py`, `selection.py`, `totals.py` and `additional.py` implement the fitted model and the evidence updates.
- `results/aligned.json`, `results/signals.json`, `results/sampling_check.json` and `results/run.json` contain the decision metrics. The JSON key `official` refers to the supplied evaluator. The competition itself scores submitted class labels.
- `results/conditional.json`, `results/matched.json` and `results/protocol_comparison.json` document the earlier sparse comparisons. Use `aligned.json` for the current recommendation.
- `rebuild.py` can regenerate the slower research experiments using the two reference archives and an extracted dataset folder. Run `python rebuild.py ../data ../probs.zip ../oof_2025_cache.zip` from a fresh package copy. It reuses fitted coefficients, the historical field control, sampling offsets and the earlier sparse V2 cache.
- The original V2 solution, postprocessor, reference CSV and supplied evaluator in `baseline/` are preserved. For optional refitting of the original V2 or its correction, install `requirements-reference.txt`. The packaged raw array and correction factors keep these expensive steps off the normal path.

The original solution reads the DATA environment variable and writes its outputs to the current directory. To run the original V2 separately, work in a fresh empty directory with the extracted data alongside the package. The following example uses a POSIX shell from the package root.

```bash
python -m pip install -r requirements-reference.txt
export DATA="$(cd ../data && pwd)"
mkdir original_run
cd original_run
python ../baseline/solution.py
python ../baseline/postprocess.py
```

The raw V2 cache is the exact submitted-run input. A completely new neural training run may vary. The slow optional refits were excluded from the final cache verification. Keep the code and predictions private to the team and competition reviewers.
