# Analyze

Source: `results/analyze.json`, figures `results/figures/pareto_defect_classes.png` and
`results/figures/fishbone.png`. Script: `scripts/run_analyze.py`.

## Pareto of defect classes (labelled WM-811K wafers)

By wafer count (25,519 patterned wafers):

| Class | Wafers | Cumulative % |
|---|---|---|
| Edge-Ring | 9,680 | 37.9 % |
| Edge-Loc | 5,189 | 58.3 % |
| Center | 4,294 | 75.1 % |
| Loc | 3,593 | 89.2 % |
| Scratch | 1,193 | 93.8 % |
| Random | 866 | 97.2 % |
| Donut | 555 | 99.4 % |
| Near-full | 149 | 100.0 % |

By failing dies above the fail rate of 'none' wafers (8.97 %), i.e. the yield actually lost to the pattern:
Edge-Ring is again first (30.7 % of the excess), followed by Edge-Loc (cumulative 50.0 %), Random (67.4 %) and
Center (84.4 %). Scratch wafers fail *fewer* dies on average (6.44 %) than 'none' wafers, so they add no
excess loss and are clipped to zero: a scratch kills a thin line of dies, which matters for reliability and
handling but barely moves die yield. Random and Donut rank higher by lost dies than by count because each
such wafer loses many dies (fail rates 46.1 % and 28.8 %).

Reading: three classes (Edge-Ring, Edge-Loc, Center) make up three quarters of patterned wafers, and
Edge-Ring alone is the largest single yield-loss bucket. The edge-related classes point first at thermal
processing and edge uniformity of etch / deposition / CMP (see `docs/process_causes.md`).

## Fishbone

![fishbone](../../results/figures/fishbone.png)

The diagram groups candidate causes (6M) for patterned yield loss. Every branch is a hypothesis; the data
set has no tool or recipe history to test them, which is why the Analyze phase stops at statistical
association.

## Hypothesis tests

With tens of thousands of wafers almost any difference is "significant", so each test reports an effect
size and the conclusion is read from both. A p-value that underflows to 0 in double precision is reported
as 0 in the JSON.

| ID | Question | Test | Result | Effect size | Conclusion |
|---|---|---|---|---|---|
| H1 | Does die yield differ across the 8 pattern classes? | Kruskal-Wallis, H = 6,158.4 | p underflows to 0 | epsilon-squared 0.241 | yes, large: median yield ranges from 0.122 (Near-full) and 0.523 (Random) to 0.908 (Scratch) |
| H2 | Do Edge-Ring wafers yield less than 'none' wafers? | Mann-Whitney U, one-sided, U = 372,926,855.5 | p underflows to 0 | rank-biserial 0.477 | yes, moderate: median 0.860 vs 0.902 |
| H3 | Does the pattern rate depend on the wafer slot (`1-12` vs `13-25`)? | chi-square 2x2, chi2 = 2.16, df 1 | p = 0.142 | Cramer's V 0.0035 | no evidence: 14.6 % vs 14.9 % |
| H4 | Does the pattern mix differ between the 5 largest products? | chi-square, chi2 = 13,518.6, df 28 | p underflows to 0 | Cramer's V 0.642 | yes, strong: products have different dominant patterns |
| H5 | Is the Edge-Ring share different in early vs late lots? | chi-square 2x2, chi2 = 5,781.9, df 1 | p underflows to 0 | Cramer's V 0.476 | yes: 61.0 % of patterned wafers in early lots vs 14.8 % in late lots |

Interpretation and limits:
* The tests treat wafers as independent, but wafers of one lot share process history and often the same
  pattern, so the effective sample size is closer to the number of lots and the p-values are too small.
  The effect sizes, not the p-values, carry the conclusions.
* H3 is the useful negative: no slot effect in the boat/FOUP position, so a handling or slot-dependent
  cause is not supported for pattern occurrence overall.
* H4 and H5 are confounded: products and lot-number ranges overlap, and the dataset does not document how the labelled
  subset was sampled over lots. They justify stratifying by product (as the SPC step does), not a causal claim.
