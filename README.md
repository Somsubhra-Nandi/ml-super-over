# ML Super Over

## Final selected submission

The leaderboard selected `mso/submission_generator_blend.csv` (public 0.4620) as our final entry.

Reproduce it quickly, from the stored arrays:

```powershell
cd mso; python rebuild_test.py ..\ml-super-over-dataset
```

Reproduce it from scratch:

```powershell
$env:DATA = "ml-super-over-dataset"; python solution.py      # repo root, ~50 min, writes test_probabilities.npy
cd mso; python reproduce_fresh.py ..\ml-super-over-dataset ..\test_probabilities.npy   # ~99.7% label agreement
```

My solution for the Hack4Hack "ML Super Over" challenge. For each ball bowled in overs 16 to 20 of a T20 match, it predicts the outcome: `dot`, `single`, `double`, `four`, `six`, `wicket` or `extra`. Submissions are scored by macro-F1 over these 7 classes.

## Uploads

| File | Public score | Status | What it is | Exact reproduction (PowerShell) |
|---|---|---|---|---|
| `submission_pp.csv` (stored copy: `mso/baseline/submission_pp.csv`) | 0.4545 | uploaded | `solution.py` blend + test-sampling correction (`postprocess.py`) | From the repo root: `$env:DATA = "ml-super-over-dataset"; python solution.py; python postprocess.py` writes `submission_pp.csv` (about 50 min). |
| `mso/submission_generator_blend.csv` | 0.4620 | **final selected entry** | 75% generator + 25% corrected `solution.py` probabilities, soft-count macro-F1 rule | Exact: `cd mso; python rebuild_test.py ..\ml-super-over-dataset` (about 1 min). It checks the SHA-256 and byte equality with the stored file.<br>From scratch: `$env:DATA = "ml-super-over-dataset"; python solution.py` from the repo root (writes `test_probabilities.npy`, about 50 min), then `cd mso; python reproduce_fresh.py ..\ml-super-over-dataset ..\test_probabilities.npy` (writes `submission_repro.csv`). A fresh run gives about 99.7% label agreement with the uploaded file, because neural-network training varies slightly by machine. |
| `mso/submission_full_candidate.csv` | 0.4620 | uploaded, not selected | The 0.4620 blend + same-batter update + five-fielder trend | `cd mso; python full_candidate.py ..\ml-super-over-dataset` (about 2 min on the first run, which builds `mso/exp_cache/`). It writes the file in place. |
| Astra's upload | 0.4605 | uploaded, not selected (code not included) | Upload by Astra | Not reproducible from this repo: the code is not included. |

Notes:
- Tested on a clean clone: the second and third commands reproduce the uploaded files byte for byte. `postprocess.py` reproduces `submission_pp.csv` byte for byte when it is given the original probabilities (`$env:PROBS = "<path to original test_probabilities.npy>"`). A fresh `solution.py` run gives slightly different probabilities, because neural-network training differs between machines.
- The two 0.4620 commands use the original `solution.py` test probabilities stored in `mso/probabilities/2026.npz`. `full_candidate.py` optionally takes a fresh `test_probabilities.npy` as a second argument.
- `.gitattributes` keeps CSV line endings unchanged on checkout, so the byte checks also work on Windows.
- The full candidate's experiments are `mso/exp_validate.py`, `mso/exp_variants.py` and `mso/exp_lmo.py`. Its audit is `mso/audit/AUDIT.md`: the validation gain was overstated, and the honest gain is about +0.0005. `mso/full_candidate_fixed.py` writes `mso/submission_full_candidate_fixed.csv`, which has not been uploaded.

## Final upload

Final upload = 75% generator (`mso/`) + 25% `solution.py` probabilities with the test-sampling correction, decoded with a soft-count macro-F1 rule. The uploaded file is `mso/submission_generator_blend.csv`. `mso/submission_full_candidate.csv` scored the same (0.4620).

### Reproduce from scratch (Windows PowerShell)

```powershell
python -m pip install -r requirements.txt
$env:DATA = "ml-super-over-dataset"
python solution.py                      # about 45-50 min, writes test_probabilities.npy
cd mso
python reproduce_fresh.py ..\ml-super-over-dataset ..\test_probabilities.npy   # about 1 min, writes submission_repro.csv
```

Tested: 99.97% label agreement with the uploaded file on the original probabilities, and 99.67% with a completely fresh `solution.py` run on another machine. See `mso/README.md` and `mso/Validation_Audit.md` for details of the generator.

## Earlier pipeline (0.4545)

The notes below describe the earlier `solution.py` + `postprocess.py` pipeline that scored 0.4545. `solution.py` is still the first step of the final upload.

### How to run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DATA = "ml-super-over-dataset"   # folder containing train.csv, test.csv, players.csv, venues.csv
python solution.py                    # writes test_probabilities.npy and submission.csv (about 45-50 min)
python postprocess.py                 # writes submission_pp.csv, the 0.4545 upload (about 3-5 min)
python solution.py --validate         # honest check on the 2025 season (about 1.5-2 hours)
```

`postprocess.py`: the test file samples one ball per innings with every innings equally likely, which over-represents wickets, so `postprocess.py` learns a per-class correction from the training data (each row weighted by 1 / balls in its innings) and applies it before the macro-F1 class weights are tuned.

Notes:
- If the folder path contains a space, use `python -m pip` instead of `pip`.
- If Windows says "An Application Control policy has blocked this file" when importing torch, use torch==2.6.0, which avoids this and is already pinned in `requirements.txt`. Google Colab also works.

### Approach

1. **Match situation:** each ball becomes numbers such as the required run rate, how well set the batter is, the over so far and the boundary size.
2. **Rebuilding earlier balls:** `this_over` lists the earlier balls of the over. Walking backwards through it rebuilds who faced each one and what happened. This recovers about 77,000 known balls from 2026, including players new that season. Each test row comes from a different match, so this never reveals a test answer.
3. **Player skill:** for each player, how often each outcome happened compared with how often it was expected, pulled towards the average when the player has faced or bowled few balls.
4. **Model blend:**
   - small neural network with the skill features and a learned vector per player: 60%
   - LightGBM: 20%
   - the same network without the skill features: 10%
   - CatBoost: 10%
5. **Class weights for macro-F1:** rare outcomes need a push. The weights are chosen to maximise the macro-F1 the model itself expects on the test set, so no test labels are needed.

Validation macro-F1 on the 2025 season: **0.442** (the starter notebook scores 0.328).

## Data

The dataset is not included in this repository. It comes from the competition workspace.
