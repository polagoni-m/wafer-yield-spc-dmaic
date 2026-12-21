# Measure

Sources: `results/gage_rr.json` (script `scripts/run_gage.py`), `results/spc.json`, `results/rules_val.json`.

## Measurement system analysis: the classifier as a gauge

An inspection classifier is a measurement system: it reads a wafer and reports a value. Before its
readings are used to judge the process, its own variation has to be small compared with the
wafer-to-wafer variation it is meant to see. The study uses the AIAG crossed design and the ANOVA method.

| Element | Classic Gage R&R | Here |
|---|---|---|
| Part | a physical part | a validation wafer map; one of each of the eight pattern classes plus two 'none' wafers (10 parts), chosen at random with a fixed seed |
| Operator / appraiser | a person or fixture | a CNN with identical recipe and data but a different training seed (3 seeds) |
| Replicate | re-measurement of the same part | the same map shown as identity, quarter-turn rotation and horizontal flip (3 views). A defect pattern does not change under these views, so a change in the reading is gauge error |
| Measurement | dimension | pattern score = `1 - P(none)`, continuous in `[0, 1]` |

Why this is defensible: seeds change only the random initialisation and data order, which is the
model-world analogue of a different appraiser using the same procedure; label-preserving views are the
closest software analogue of re-loading the same wafer. What it does not capture: re-scanning a physical
wafer (optics, focus, stage position), which a real tool study would add.

### Results (10 parts, AIAG size)

The part-by-operator interaction was not significant at the AIAG `0.25` level and was pooled into repeatability (p = 0.986).

| Source | Variance | % Contribution | % Study variation |
|---|---|---|---|
| Total Gage R&R | 0.000365 | 0.21 | 4.60 |
| Repeatability (views) | 0.000365 | 0.21 | 4.60 |
| Reproducibility (seeds) | 0.000000 | 0.00 | 0.00 |
| Part-to-part | 0.171674 | 99.79 | 99.89 |

Number of distinct categories (ndc): **30**.

Sensitivity check with 100 random validation wafers (most of them 'none', so the part-to-part spread is
smaller): total Gage R&R 17.44 % of study variation, ndc 7, which is in the marginal band (`10-30 %`). Here the interaction was significant and kept in the model, and reproducibility (seed-to-seed) is 10.4 % against repeatability 14.0 %. The 10-part
result depends on parts that span the whole score range; on typical wafers, most of which sit near a
score of `0`, the gauge is noticeably less discriminating. Both numbers are reported because the choice
of parts drives %StudyVar.

Attribute agreement on 2,000 validation wafers (predicted class at threshold `0.5`): all
nine readings (seeds x views) agree on 93.0 % of wafers; within one seed the three views agree on
96.5 %; all nine agree *and* match the label on 91.5 %.

Verdict against the usual AIAG guidance (below `10 %` acceptable, `10-30 %` marginal, ndc `5` or more):
acceptable on the 10-part study, whose parts span the score range the gauge has to separate; marginal on
typical wafers (100 random parts). The gauge is fit to tell pattern from no-pattern wafers, and the
marginal figure is the one to improve.

Which recipe was measured: the three operator networks use the Measure-phase recipe (32 px maps, rotation /
flip augmentation on, 6 epochs) and the attribute agreement uses threshold `0.5`. The final recipe chosen in
Improve (augmentation off, threshold 0.8, 10 epochs) has not been put through its own Gage R&R; the control
plan (`C6`, `R7`) requires that before release.

The ANOVA Gage R&R code is unit-tested against the published SAS/QC gasket-thickness example
(`tests/test_gage.py`; the variance components match to five decimals).

## Baseline performance and capability

* Rule-based classifier (the baseline "current recipe"), validation split: macro-F1
  0.600; recall ranges from 0.089 (Scratch) to 1.000 (Near-full).
* Die yield per wafer for the charted product (710 dies per wafer, main stream, 27,317 wafers): mean
  0.833; against the stated LSL 0.80, Cpk 0.42 (within-lot sigma 0.0265) and Ppk 0.27
  (overall sigma 0.0404).
* Normality check: Anderson-Darling statistic 822.9 against a 5 % critical value of 0.787, skewness
  -3.36: the distribution is strongly left-skewed (a tail of bad wafers), so normal-theory Cpk/Ppk
  overstate capability. The percentile-based Ppk is 0.12, and 12.8 % of wafers are
  observed below the LSL. Cpk being well above Ppk also says the process is not stable from lot to lot,
  which the SPC charts confirm.
