# ML Super Over

My solution for the Hack4Hack "ML Super Over" challenge. For each ball bowled in overs 16 to 20 of a T20 match, it predicts the outcome: `dot`, `single`, `double`, `four`, `six`, `wicket` or `extra`. Submissions are scored by macro-F1 over these 7 classes.

## How to run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DATA = "ml-super-over-dataset"   # folder containing train.csv, test.csv, players.csv, venues.csv
python solution.py                    # writes test_probabilities.npy and submission.csv (about 45-50 min)
python postprocess.py                 # writes submission_pp.csv, the final upload (about 3-5 min)
python solution.py --validate         # honest check on the 2025 season (about 1.5-2 hours)
```

`postprocess.py`: the test file samples one ball per innings with every innings equally likely, which over-represents wickets, so `postprocess.py` learns a per-class correction from the training data (each row weighted by 1 / balls in its innings) and applies it before the macro-F1 class weights are tuned.

Notes:
- If the folder path contains a space, use `python -m pip` instead of `pip`.
- If Windows says "An Application Control policy has blocked this file" when importing torch, use torch==2.6.0, which avoids this and is already pinned in `requirements.txt`. Google Colab also works.

## Approach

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
