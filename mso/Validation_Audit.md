# ML Super Over | 2025 validation audit

**Recommendation — use one attempt on the 75% generator blend with the soft-count macro-F1 decoder.** Keep the working 0.4545 submission as a fallback and save the two other attempts. The new CSV has no leaderboard score. No upload was made.

The original evaluation script reproduced 0.4485 before correction and 0.4497 after it. It independently scored the new probabilities at 0.4534. Switching to the selected decoder produced **0.454798** on the same weighted 2025 rows. The matched probability blend explains +0.003680 of the +0.005105 gain. The decoder accounts for another +0.001425 on this blend.

## What changed in the comparison

I initially used one random snapshot per source match for both reconstruction and season form. This closely imitates how a single 2026 match is sampled, but a validation split can lend only 766 or 767 matches. The actual test has 30,000 independent matches. My earlier estimate of +0.00567 used that sparse reference, a provisional conditional sampling adjustment and a single decision rule fitted across the probability pool.

| 2025 comparison | Adjusted reference | 75% blend | Change |
|---|---:|---:|---:|
| Earlier sparse run, provisional correction, pooled soft counts | 0.440076 | 0.445750 | +0.005674 |
| Sparse run, original class factors, pooled soft counts | 0.440227 | 0.445421 | +0.005194 |
| Supplied reference, denser generator, supplied fold decoder | 0.449693 | 0.453373 | +0.003680 |
| Supplied reference, denser generator, fold-local soft counts | 0.449750 | 0.454798 | +0.005048 |

For a direct reference-only check, applying the supplied decoder and correction to my sparse reconstruction gave 0.438682, versus 0.449693 with the supplied probabilities. Their log losses were 1.270914 and 1.245591. The discrepancy survives identical decisions, folds and scoring. The supplied validation cache supersedes the earlier reference estimate.

### Sampling and history supply

I matched every ID, label, match, innings, over and delivery in the cache to the competition data in the same order. All 64,328 rows and 1,150 matches agreed on fold assignment. The folds contain 21,578, 21,366 and 21,384 deliveries. Each match belongs to one fold. Scoring weights and 2022–24 correction factors agreed to within 4.5 × 10⁻¹⁶.

The competition specifies one random ball per test match. Equal innings followed by a uniform recorded delivery is the inferred sampling law. The observed test distribution across the ten innings-by-over cells had total variation distance 0.0091 from the weighted 2025 distribution, compared with 0.0509 from uniform training rows. Each recorded validation ball therefore gets weight 1 divided by its match-innings length, scaled to mean one. Uniform rows give wickets 7.72% versus 10.04% with these weights. The same reference predictions scored 0.44180 with uniform row scoring and 0.44969 with the intended weights.

| Other-fold histories | Fold 0 | Fold 1 | Fold 2 |
|---|---:|---:|---:|
| Source matches | 766 | 767 | 767 |
| Earlier sparse prior deliveries | 2,009 | 2,003 | 1,984 |
| Two seeded draws per over, distinct snapshots | 12,841 | 12,911 | 12,894 |
| Prior deliveries after deduplication | 24,739 | 24,919 | 24,888 |
| Identifiable batters in the denser histories | 611 | 610 | 611 |

Changing only the evidence supplied to the fitted generator increased pooled weighted F1 from 0.443671 to 0.453423 in 2025 and from 0.442113 to 0.448437 in 2024. The 2025 gain of 0.009752 is similar in scale to the original reference discrepancy. This is the strongest explanation I found. It cannot isolate the exact effect on Claude’s ensemble without its training code and complete sampling configuration.

The archived V2 validation code samples one state from each other-fold over twice, with seeds 1 and 2. It also builds season form from all other matches in that season. The supplied evaluator documents other-fold histories and form, but omits the precise snapshot counts, training seeds and hyperparameters. I used the V2 two-draw recipe as a proxy for the generator. I restricted every source of current-season validation evidence to the other two folds, preferred known striker identities when deduplicating, and permitted one opening scorecard per over for cumulative evidence. Repeated overs in a match can still share information.

### Model and training checks

The supplied blend equals 60% skill nets, 20% LightGBM, 10% plain nets and 10% CatBoost within 0.0000009 per probability. The separately cached TabM predictions have zero weight. My sparse V2 rebuild uses those same components and weights. The archived V2 has four networks per family, a 300-round four-fold first stage, 320-round LightGBM with one seed for validation and two for test, and a 430-iteration CatBoost. Both validation setups train on 2022–24. The 2026 generator uses 2022–25. I used the actual cached V2 test predictions for the final blend.

Individual sparse model outputs survived for folds 1 and 2. On these same 42,750 rows, with the supplied decoder and no class adjustment, all four components were weaker in my sparse reconstruction.

| Component | Sparse V2 | Supplied cache |
|---|---:|---:|
| Skill networks | 0.440285 | 0.448376 |
| LightGBM | 0.433415 | 0.445100 |
| Plain networks | 0.433912 | 0.447332 |
| CatBoost | 0.430654 | 0.443210 |
| Raw ensemble | 0.440789 | 0.450098 |

## Requested 2025 blend sweep

Every number below uses the same out-of-fold rows and weights. The overall score comes from one combined weighted confusion matrix. Log loss uses the same probabilities for both decoders.

### Supplied evaluator

Per fold, the evaluator searches class multipliers that maximize expected weighted macro-F1 using the predictions. It starts from the inverse square root of the unweighted class means.

| Generator | Overall | Fold 0 | Fold 1 | Fold 2 | Log loss |
|---:|---:|---:|---:|---:|---:|
| 0% | 0.449693 | 0.446283 | 0.453057 | 0.449524 | 1.245591 |
| 10% | 0.450512 | 0.446999 | 0.453120 | 0.451206 | 1.243099 |
| 25% | 0.451719 | 0.446363 | 0.455144 | 0.453355 | 1.240064 |
| 50% | 0.452921 | 0.449212 | 0.455195 | 0.454090 | 1.236749 |
| **75%** | **0.453373** | **0.449246** | 0.455886 | 0.454580 | **1.235557** |
| 100% | 0.452617 | 0.446905 | **0.455889** | **0.454655** | 1.236589 |

### Selected soft-count decoder

For class k, let T be its total estimated probability mass, N its assigned mass, and H its expected true-positive mass. Assign each row to the class maximizing (p − H / (T + N)) / (T + N). Update N and H using 35% of the new estimate for 25 iterations. All masses are computed from predictions and the sampling design. Labels enter only when computing the realized score.

| Generator | Overall | Fold 0 | Fold 1 | Fold 2 |
|---:|---:|---:|---:|---:|
| 0% | 0.449750 | 0.446734 | 0.452543 | 0.449774 |
| 10% | 0.450899 | 0.445958 | 0.454182 | 0.452457 |
| 25% | 0.452936 | 0.447447 | 0.456623 | 0.454606 |
| 50% | 0.454182 | 0.448358 | 0.457819 | 0.456271 |
| **75%** | **0.454798** | 0.447652 | **0.459019** | **0.457654** |
| 100% | 0.453602 | **0.449052** | 0.455275 | 0.456237 |

**The exact F1 optimum varies.** The supplied decoder chose 75%, 100% and 100% by fold. The soft-count decoder chose 100%, 75% and 75%. Both peaked at 75% overall, and 75% achieved the lowest log loss in each fold. Selecting a weight on two folds and evaluating on the third yielded 0.452636 with multipliers and 0.453571 with soft counts. These folds share training history and are all from 2025.

The 75% weight beat 50% by 0.000616 using soft counts. A paired 95% match-bootstrap interval of −0.000745 to +0.001939 includes zero. With one snapshot per other-fold over, 50% edged 75% by 0.000161. With only one snapshot per other-fold match and the supplied reference held fixed, 50% scored 0.452434 while 75% scored 0.449664. The latter test deliberately restricts the generator to about 2,000 prior deliveries. The actual test supplies 77,492, including 67,244 with known batters. The higher weight is a judgment about the richer test evidence.

### How much confidence to place in the gain

| 2025 comparison | Gain | Paired 95% interval |
|---|---:|---:|
| Blend with supplied decoder vs corrected baseline | +0.003680 | +0.001246 to +0.006283 |
| Selected blend vs corrected baseline | +0.005105 | +0.002718 to +0.007634 |
| Soft counts vs multipliers on the same 75% probabilities | +0.001425 | −0.000153 to +0.003008 |

The intervals resample 1,150 matches 4,000 times with predictions held fixed. They omit retraining, model selection, shared history and season shift. In 1,000 separate checks drawing a single ball from each of the 1,150 matches, the chosen candidate won 72.3% of draws with an average gain of 0.00467. These smaller samples illustrate sampling noise. They cannot estimate the probability of winning a leaderboard attempt.

Giving every row equal weight when making soft-count decisions and using lengths only to score still favored the candidate, 0.454271 versus 0.450179. With both players previously observed in their roles, the selected candidate improved F1 from 0.447969 to 0.452867. With at least one new to the role, it improved from 0.450644 to 0.456418.

The 2025 season informed threshold exploration and blend selection. The 2024 checks used coefficients fit through 2023, with prior structure informed by exploratory data through 2024. Both are retrospective. There is no untouched additional season for an independent estimate of the selected blend.

## Recovered structure and smaller signals

The independent model is a probabilistic approximation to the simulator. It fits penalized seven-class logits, correlated player effects, batting against spin, role, career, venue, pitch, field and match-state terms. It updates latent ability using only past events visible in the over and pre-delivery statistics. Posterior uncertainty is included when converting logits to predictions.

- **Thresholds and saturation.** On the same sparse draw, near-linear pressure and experience terms scored 0.429362 in 2025. Capping them reached 0.438896. Adding steps reached 0.443065. Both seasons favored a chase needing strictly fewer runs than legal balls remaining, fewer than three balls faced, and a change at two prior extras. Sensitivity scans preferred an upper required-rate cap near 18.75 and an experience cap near 26 balls. The selected smooth model uses caps of 18.65 and 26.5 with a lower chase-rate floor of 4.5. These are estimates.
- **Field-setting frequency.** All 57,444 training and 8,027 test states requiring more than 40 runs showed five fielders out. I excluded these forced cases from a batter-level probit estimate, shrunk toward career strike rate. With other terms fixed, updating that profile reduced dense generator log loss by 0.00049 in 2024 and 0.00059 in 2025. The F1 changes were −0.00008 and +0.00035. This is a small signal.
- **Cumulative evidence.** I reversed each visible over to isolate the opening batter, non-striker and bowler totals. I modeled residual scoring and wicket rates after controlling for exposure, match state and prior ability. I also recovered 3,267 unambiguous previous-over events from the first deliveries of overs 17–20. With half-strength previous-over evidence already present, adding half-strength cumulative updates changed dense standalone F1 by −0.00047 in 2024 and +0.00048 in 2025. Log loss worsened slightly in both. I kept the previously chosen half-strength variant for the primary comparison. Its 2025 blend scored 0.454798 versus 0.454238 without totals. A larger contribution lacks support.
- **What remained uncertain.** The original simulator, hidden random draws and exact training configuration behind the supplied 2025 cache remain unknown. The strongest new evidence comes from the generator’s nonlinear structure and the larger set of visible prior deliveries.

## Submission integrity

The 2025 reference uses the supplied sampling-corrected columns directly. Rounded source probabilities differ from reapplying its historical factors to the raw cache by at most 0.00000236. For 2026, I multiplied the original raw probabilities by the frozen 2022–25 factors once and normalized each row. The generator already includes its own 0.60-scaled conditional sampling adjustment. The final probability matrix is 75% generator plus 25% corrected reference. **Do not run postprocess.py on the candidate.**

The original raw NPY has no row IDs. I verified its numerical array hash, the archived class order, and original test order by reproducing all 30,000 original labels and the complete CSV bytes. The candidate matches the sample submission’s IDs, row order, columns and allowed labels. Each 2026 row represents a different match. The generator uses only supplied pre-delivery evidence. Realized 2026 durations, future events and current labels are unavailable and unused.

| Class in probability order | Existing CSV | Candidate |
|---|---:|---:|
| dot | 9,284 | 9,144 |
| single | 7,650 | 7,881 |
| double | 2,318 | 2,255 |
| four | 3,284 | 3,224 |
| six | 3,290 | 3,175 |
| wicket | 2,687 | 3,070 |
| extra | 1,487 | 1,251 |

The candidate changes 2,989 rows, or 9.96%. A clean rerun using the supplied raw test cache, frozen generator coefficients and competition data reproduced the blended probability matrix with zero maximum numerical difference and regenerated the identical candidate CSV.

| File | SHA-256 |
|---|---|
| submission_pp.csv | 303af9f227a80db5d0ba8ac9670b356552d40aa70379e784036d99aec9c18cc0 |
| submission_generator_blend.csv | 82d123d878cfe61cb147ad92dcdd388257345bfc5e4e262baf331863890a01c8 |

The contest statement requires a code or notebook link before 10 PM IST and says to keep predictions and code within the team. The accompanying private archive contains the scripts, frozen arrays, diagnostics, original files and exact CSV. No external data was used.
