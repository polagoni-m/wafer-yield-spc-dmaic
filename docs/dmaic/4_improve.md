# Improve

Source: `results/doe.json`, figure `results/figures/doe_effects.png`. Scripts: `scripts/run_doe_training.sh`,
`scripts/run_doe.py`.

## Design

A `2^3` full factorial on the inspection recipe, response = macro-F1 on the validation split (the test
split is not used for any decision).

| Factor | Low (-1) | High (+1) | Why it matters on an inspection tool |
|---|---|---|---|
| A decision threshold on the pattern score | 0.5 | 0.8 | sensitivity vs false-alarm trade-off of the recipe |
| B map resolution fed to the CNN (pixels) | 32 | 48 | how much spatial detail survives resampling (thin scratches) |
| C rotation / flip augmentation in training | off | on | robustness to wafer orientation (notch position) |

Replicates: two training seeds per cell, so `8` CNNs were trained (each on all pattern wafers of the
training split plus 20,000 'none' wafers, 6 epochs, CPU). Factor A is applied to the saved
validation probabilities of each model, so both A levels share one trained network: A behaves like a
split-plot factor, its replicate errors are correlated with B and C, and the p-values below are
approximate.

## Effects and ANOVA

Effect = mean response at the high level minus mean at the low level of the term's contrast column;
SS = N x effect^2 / 4 with N = `16` observations; error from the seed replicates.

| Term | Effect on macro-F1 | SS | F | p |
|---|---|---|---|---|
| A threshold | +0.0284 | 0.003234 | 36.06 | 3.2e-04 |
| B resolution | -0.0089 | 0.000320 | 3.56 | 0.096 |
| C augmentation | -0.0038 | 0.000059 | 0.66 | 0.440 |
| A*B | +0.0011 | 0.000005 | 0.05 | 0.827 |
| A*C | +0.0005 | 0.000001 | 0.01 | 0.915 |
| B*C | +0.0016 | 0.000010 | 0.11 | 0.751 |
| A*B*C | +0.0014 | 0.000008 | 0.09 | 0.768 |
| Error | | 0.000717 | | |

Grand mean macro-F1 0.8547; error mean square 0.000090 on 8 degrees of freedom.

The largest effect is A (+0.0284 macro-F1). Terms significant at the `5 %` level: A. Effects smaller than the seed-to-seed scatter should not drive a recipe change on their own.

The effect and ANOVA code is unit-tested on a hand-worked `2^2` example (`tests/test_doe.py`).

## Decision

The best cell, threshold 0.8, resolution 32 px, augmentation off (mean validation macro-F1 0.876), becomes the recipe of the final model (`scripts/train_cnn.py --from-doe`).
That model is evaluated once on the held-out test split: macro-F1 0.890 against
0.620 for the rule-based baseline (`results/test_metrics.json`). The split is drawn per wafer, so lots are
shared between splits; on a lot-grouped split with the same recipe the result is 0.875 against 0.575
(`results/lot_split_check.json`), so the improvement holds on lots the model has not seen.
