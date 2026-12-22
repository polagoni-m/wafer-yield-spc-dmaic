# Design notes

## 1. What it does

The project applies Six Sigma DMAIC methods to public data. It classifies defect patterns on real
WM-811K wafer bin maps (a rule-based baseline and a small CPU-trained CNN), fits classical die-yield
models, builds control charts and capability indices from lots rebuilt out of WM-811K lot names, and
screens UCI SECOM process-sensor runs for association with a pass/fail label. The wafer maps and SECOM
runs are real public data; the tool event logs behind the OEE view are SYNTHETIC, produced by a seeded
generator, and describe no real equipment. Physical wafer and die size, time order and the yield spec
limit are not in the data and are stated assumptions (see the README section "Assumptions where the data
is silent").

## 2. How it works

```mermaid
flowchart LR
    RAW["WM-811K pickle<br/>(not committed)"] --> PREP["prepare_wm811k.py<br/>clean labels, split, features, resample"]
    PREP --> WORK[("WAFER_WORK<br/>parquet + npy")]
    WORK --> RULES["run_rules.py<br/>rules.tune / rules.predict"]
    WORK --> DOE["run_doe_training.sh + train_cnn.py<br/>cnn.train"]
    DOE --> GAGE["run_gage.py<br/>gage.anova_gage_rr"]
    DOE --> DOEA["run_doe.py<br/>doe.analyze"]
    DOEA --> FINAL["train_cnn.py --from-doe"]
    RULES --> TEST["evaluate_test.py<br/>only reader of the test split"]
    FINAL --> TEST
    WORK --> LOT["check_lot_split.py<br/>lot-grouped re-run"]
    WORK --> YIELD["run_yield.py<br/>yieldmodels.fit, fit_window_negbin"]
    YIELD --> SPC["run_spc.py<br/>spc.*"]
    YIELD --> ANA["run_analyze.py<br/>Pareto, fishbone, tests"]
    SECOMRAW["UCI SECOM"] --> SECOM["run_secom.py<br/>secom.ColumnScreen + CV"]
    GEN["oee.generate (SYNTHETIC, seeded)"] --> OEE["run_oee.py<br/>oee.oee"]
    TEST --> RES[("results/*.json, figures")]
    LOT --> RES
    GAGE --> RES
    SPC --> RES
    ANA --> RES
    SECOM --> RES
    OEE --> RES
    RES --> DBL["db_load.py -> PostgreSQL<br/>db/schema.sql views"]
    DBL --> DASH["db_report.py<br/>results/dashboard.html"]
```

Stages, in the order [`reproduce.sh`](../reproduce.sh) runs them:

* **Preparation** ([`scripts/prepare_wm811k.py`](../scripts/prepare_wm811k.py),
  [`src/waferdmaic/wafermap.py`](../src/waferdmaic/wafermap.py)). Cleans the nested label arrays of the
  pickle (`clean_label`), counts dies and failing dies, draws the stratified wafer-level split, computes the
  hand-made features (`features`: ring and sector fail densities, outer-ring uniformity, geometry of the
  largest failing cluster), area-weighted images for the CNN (`resample`) and window counts for the
  clustering estimate (`window_counts`). Large intermediates go to `WAFER_WORK`, never into the repository
  ([`src/waferdmaic/paths.py`](../src/waferdmaic/paths.py)).
* **Rule-based baseline** ([`src/waferdmaic/rules.py`](../src/waferdmaic/rules.py),
  [`scripts/run_rules.py`](../scripts/run_rules.py)). An ordered decision list over the features; only
  the thresholds are tuned, by coordinate search on the training split.
* **CNN, DOE and Gage R&R** ([`src/waferdmaic/cnn.py`](../src/waferdmaic/cnn.py),
  [`scripts/train_cnn.py`](../scripts/train_cnn.py), [`scripts/run_doe.py`](../scripts/run_doe.py),
  [`src/waferdmaic/doe.py`](../src/waferdmaic/doe.py), [`scripts/run_gage.py`](../scripts/run_gage.py),
  [`src/waferdmaic/gage.py`](../src/waferdmaic/gage.py)). A three-block CNN is trained for each cell of a
  `2^3` design (decision threshold, input resolution, augmentation) with two seeds; the ANOVA of
  validation macro-F1 picks the final recipe. The same trained models act as the "gauge" in a crossed
  Gage R&R, with training seeds as operators and dihedral views as replicates.
* **Test evaluation** ([`scripts/evaluate_test.py`](../scripts/evaluate_test.py),
  [`src/waferdmaic/metrics.py`](../src/waferdmaic/metrics.py)). The only script that reads the test split;
  it hashes the frozen configuration and refuses to overwrite results produced with a different one.
* **Lot-grouped check** ([`scripts/check_lot_split.py`](../scripts/check_lot_split.py)). Measures lot
  overlap of the main split and repeats the rules-vs-CNN comparison on a split with no lot in two parts.
* **Yield** ([`scripts/run_yield.py`](../scripts/run_yield.py),
  [`src/waferdmaic/yieldmodels.py`](../src/waferdmaic/yieldmodels.py)). Fits Poisson, Murphy, Seeds and
  negative-binomial models with a gross-yield factor to pooled yield vs die area, and the windowing method
  for the clustering parameter.
* **SPC and capability** ([`scripts/run_spc.py`](../scripts/run_spc.py),
  [`src/waferdmaic/spc.py`](../src/waferdmaic/spc.py)). Rebuilds lots of one product, splits the two
  lot-mean streams, and computes X-bar/R, I-MR, p/u and Laney p'/u' charts, Western Electric rules and
  Cpk/Ppk/percentile Ppk.
* **Analyze phase** ([`scripts/run_analyze.py`](../scripts/run_analyze.py),
  [`src/waferdmaic/fishbone.py`](../src/waferdmaic/fishbone.py)). Pareto of defect classes, fishbone
  diagram, hypothesis tests that report an effect size next to every p-value.
* **SECOM** ([`scripts/run_secom.py`](../scripts/run_secom.py),
  [`src/waferdmaic/secom.py`](../src/waferdmaic/secom.py)). All screening, imputation, scaling and
  feature selection sit inside a scikit-learn pipeline, so they are refitted in every CV fold.
* **OEE (SYNTHETIC)** ([`scripts/run_oee.py`](../scripts/run_oee.py),
  [`src/waferdmaic/oee.py`](../src/waferdmaic/oee.py)). Seeded event generator with SEMI E10 state names,
  then availability x performance x quality per tool.
* **Database layer** ([`db/schema.sql`](../db/schema.sql), [`scripts/db_load.py`](../scripts/db_load.py),
  [`scripts/db_report.py`](../scripts/db_report.py), [`src/waferdmaic/db.py`](../src/waferdmaic/db.py)).
  COPY bulk load into PostgreSQL, check constraints against impossible rows, and an HTML report built only
  from SQL views.

## 3. Key equations

**Die-yield models** ([`yieldmodels.py`](../src/waferdmaic/yieldmodels.py): `poisson`, `murphy`, `seeds`,
`negbin`, fitted by `fit`). With die area $A$ (cm²), killer-defect density $D_0$ (cm⁻²), gross-yield
factor $Y_0$ and clustering parameter $\alpha$:

$$Y_\text{Poisson} = Y_0 e^{-AD_0},\qquad Y_\text{Murphy} = Y_0\left(\frac{1-e^{-AD_0}}{AD_0}\right)^2,\qquad
Y_\text{Seeds} = \frac{Y_0}{1+AD_0},\qquad Y_\text{NB} = Y_0\left(1+\frac{AD_0}{\alpha}\right)^{-\alpha}$$

Models are compared by $\text{AIC} = n\ln(\text{SSE}_w/n) + 2k$ with $k$ fitted parameters.

**Windowing method** (`fit_window_negbin`). For blocks of $m$ dies, $Y(m)$ is the fraction of complete
blocks with no failing die and $\lambda_1$ the mean killer defects per die:

$$Y(m) = \left(1 + \frac{m\lambda_1}{\alpha}\right)^{-\alpha}$$

A small $\alpha$ means strong clustering; $\alpha\to\infty$ recovers Poisson.

**Control limits** ([`spc.py`](../src/waferdmaic/spc.py): `d2`, `d3`, `xbar_r`, `i_mr`). The constants are
computed from the distribution of the relative range $W=R/\sigma$ of $n$ normal observations rather than
copied from a table:

$$d_2(n) = \int_{-\infty}^{\infty}\left[1-\Phi(x)^n-(1-\Phi(x))^n\right]dx,\qquad
A_2 = \frac{3}{d_2\sqrt n},\qquad D_4 = 1+\frac{3d_3}{d_2}$$

X-bar limits are $\bar{\bar x} \pm A_2\bar R$; I-chart limits are $\bar x \pm 3\,\overline{MR}/d_2(2)$.

**Laney p' chart** (`p_chart(..., laney=True)`, `u_chart` likewise). With lot sizes $n_i$ and pooled
fraction $\bar p$, the binomial sigma is inflated by the moving-range sigma of the standardised values:

$$z_i = \frac{p_i-\bar p}{\sqrt{\bar p(1-\bar p)/n_i}},\qquad \sigma_z = \frac{\overline{|z_i-z_{i-1}|}}{d_2(2)},\qquad
\text{limits } \bar p \pm 3\,\sigma_z\sqrt{\bar p(1-\bar p)/n_i}$$

**Capability** (`capability`). With lower spec $L$, mean $\mu$, within-lot sigma $\sigma_w$, overall sigma
$\sigma$ and empirical quantiles $q_{0.00135}$, $q_{0.5}$:

$$C_{pk} = \frac{\mu-L}{3\sigma_w},\qquad P_{pk} = \frac{\mu-L}{3\sigma},\qquad
P_{pk}^{\text{perc}} = \frac{q_{0.5}-L}{q_{0.5}-q_{0.00135}}$$

**Gage R&R, ANOVA method** ([`gage.py`](../src/waferdmaic/gage.py): `anova_gage_rr`). For $p$ parts,
$o$ operators and $r$ replicates, with the interaction pooled into error when its p-value exceeds the
conventional cut:

$$\sigma^2_\text{repeat} = MS_E,\quad \sigma^2_{PO} = \frac{MS_{PO}-MS_E}{r},\quad
\sigma^2_O = \frac{MS_O-MS_{PO}}{pr},\quad \sigma^2_P = \frac{MS_P-MS_{PO}}{or},\quad
\text{ndc} = \left\lfloor 1.41\sqrt{\sigma^2_P/\sigma^2_\text{GRR}}\right\rfloor$$

**Two-level factorial effects** ([`doe.py`](../src/waferdmaic/doe.py): `analyze`). For a contrast column
$c$ of the coded design and $N$ total observations:

$$\text{effect} = \bar y_{c=+1} - \bar y_{c=-1},\qquad SS = \frac{N\cdot\text{effect}^2}{4}$$

**Inspection decision rule** ([`metrics.py`](../src/waferdmaic/metrics.py): `decide`) and **OEE**
([`oee.py`](../src/waferdmaic/oee.py): `oee`):

$$\hat c = \begin{cases}\arg\max_{c\neq\text{none}} P(c) & 1-P(\text{none}) \ge t\\ \text{none} & \text{otherwise}\end{cases},\qquad
\text{OEE} = \underbrace{\frac{T_\text{prod}}{T_\text{planned}}}_{A}\cdot
\underbrace{\frac{t_\text{ideal}\,N_\text{proc}}{T_\text{prod}}}_{P}\cdot\underbrace{\frac{N_\text{good}}{N_\text{proc}}}_{Q}$$

## 4. Design choices

* **Chose a hand-written decision list with tuned thresholds over a generic classifier on the same
  features** because the baseline should be readable by a process engineer and show what geometry alone
  achieves; the CNN is then measured against something interpretable.
* **Chose area-weighted resampling over nearest-neighbour resizing** (`wafermap.resample`) because maps
  come in many die-grid sizes and nearest-neighbour would drop small fail clusters such as scratches.
* **Chose class-weighted loss with square-root inverse frequency plus 'none' undersampling over full
  inverse-frequency weights** (`cnn.class_weights`) because the class counts span orders of magnitude:
  full inverse weights would let a handful of rare-class wafers dominate the loss, while the square root
  still lifts rare classes and the 'none' cap keeps epochs short on a CPU.
* **Chose macro-F1 and per-class recall over accuracy** because 'none' dominates the labelled maps;
  a classifier that always says 'none' would score high accuracy.
* **Chose I-MR on lot means and Laney p'/u' over plain p/u charts** because with thousands of dies per lot
  the binomial limits are far too narrow; the plain charts flag most lots, which is over-dispersion, not
  special causes.
* **Chose to compute control-chart constants from the range distribution over hard-coding a table**
  (`spc.d2`, `spc.d3`), so any subgroup size works and the textbook values become a unit test.
* **Chose a percentile-based Ppk next to the normal-theory indices** because die yield per wafer is
  strongly left-skewed and fails the normality test.
* **Chose to keep the test split behind one script with a configuration hash over ad-hoc evaluation**
  so the test numbers cannot drift with later tuning; the lot-grouped re-run is reported beside them
  instead of replacing them.

## 5. Limits and assumptions

* WM-811K bin maps carry no process history, timestamps or physical dimensions. Wafer diameter, edge
  exclusion, die area, the use of lot-number order as time, and the yield spec limit are assumptions.
* A bin map cannot separate parametric from defect fails, so the defect density is a killer-defect
  equivalent, and the yield models cannot be told apart on the available die-area range.
* The main split is drawn per wafer, so lots are shared between train, validation and test; the
  lot-grouped check is one seed of the final recipe, not a re-run of the DOE.
* WM-811K labels are known to be noisy, and rare classes have few test wafers, so their recall is
  uncertain.
* In the Gage R&R the operators are training seeds and the replicates are rotated or flipped views of the
  same map, not repeated physical scans; the Gage R&R used the Measure-phase recipe, not the final one.
* The DOE threshold factor reuses the same trained models across its two levels, so its ANOVA p-values
  are approximate.
* SECOM sensors are anonymous and the analysis finds associations with the pass/fail label, not causes.
* About half of the full lots of the charted product form a low-fail stream of unknown origin; only the
  main stream is charted.
* OEE uses SYNTHETIC event logs only; it exercises the arithmetic and the SQL view.

## 6. Where the numbers come from

| Headline result | Producing script | Output file |
|---|---|---|
| CNN vs rules macro-F1, wafer-level split; per-class table | [`scripts/evaluate_test.py`](../scripts/evaluate_test.py) | [`results/test_metrics.json`](../results/test_metrics.json) |
| CNN vs rules macro-F1, lot-grouped split; lot overlap | [`scripts/check_lot_split.py`](../scripts/check_lot_split.py) | [`results/lot_split_check.json`](../results/lot_split_check.json) |
| Rule thresholds and validation score | [`scripts/run_rules.py`](../scripts/run_rules.py) | [`results/rules_val.json`](../results/rules_val.json) |
| Gage R&R percentages and ndc | [`scripts/run_gage.py`](../scripts/run_gage.py) | [`results/gage_rr.json`](../results/gage_rr.json) |
| DOE effects, ANOVA, final recipe | [`scripts/run_doe.py`](../scripts/run_doe.py) | [`results/doe.json`](../results/doe.json) |
| Die yield, D0, AIC per model, windowing alpha | [`scripts/run_yield.py`](../scripts/run_yield.py) | [`results/yield_models.json`](../results/yield_models.json) |
| Control-chart limits, rule counts, Cpk/Ppk | [`scripts/run_spc.py`](../scripts/run_spc.py) | [`results/spc.json`](../results/spc.json), [`results/spc_lot_series.csv`](../results/spc_lot_series.csv) |
| Pareto counts and hypothesis tests | [`scripts/run_analyze.py`](../scripts/run_analyze.py) | [`results/analyze.json`](../results/analyze.json) |
| SECOM ROC-AUC / PR-AUC and sensor ranking | [`scripts/run_secom.py`](../scripts/run_secom.py) | [`results/secom.json`](../results/secom.json), [`results/secom_sensor_ranking.csv`](../results/secom_sensor_ranking.csv) |
| OEE per tool (SYNTHETIC) | [`scripts/run_oee.py`](../scripts/run_oee.py) | [`results/oee.json`](../results/oee.json) |
| Dataset counts and the die-size check | [`scripts/prepare_wm811k.py`](../scripts/prepare_wm811k.py) | [`results/data_summary.json`](../results/data_summary.json) |
| Dashboard tables | [`scripts/db_report.py`](../scripts/db_report.py) | [`results/dashboard.html`](../results/dashboard.html) |

The headline values themselves are listed once, in the README results table; `tests/test_readme_numbers.py`
checks every number in the README and in `docs/dmaic/` against these JSON files, and
`tests/test_headline_numbers.py` ties the main figures to named keys in those files.
