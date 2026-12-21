# Control

How the improved inspection recipe and the lot-level yield would be held in place. The limits below are
the ones computed in this project (`results/spc.json`, `results/doe.json`, `results/gage_rr.json`); on a
real line they would have to be recomputed on that line's own data before any use.

## Control plan

| # | Process step / item | Characteristic | Specification or limit | Method | Sample / frequency | Control method | Reaction plan |
|---|---|---|---|---|---|---|---|
| `C1` | Wafer test (bin map) | die yield per wafer | LSL 0.80 (stated assumption) | bin map -> `die_yield` in table `wafer` | every wafer | capability review (percentile Ppk, currently 0.12) | `R1`, then `R3` if the lot is affected |
| `C2` | Lot disposition | lot-mean defect density (main stream) | I-MR: centre 0.192, UCL 0.268, LCL 0.117 defects/cm^2 | view `v_yield_by_lot` | every lot | Western Electric rules `1-4` | rule `1`: `R2`; rules `2-4`: `R4` |
| `C3` | Lot disposition | fraction failing dies per lot | Laney p' limits (sigma_z 6.76) around p-bar 0.1668 | view `v_yield_by_lot` | every lot | Western Electric rules `1-4` | as `C2` |
| `C4` | Lot stream check | low-fail stream share | bimodal split at 0.05 defects/cm^2 | lot-mean density | every lot | route lot to its own stream chart | `R5` if a lot falls in the gap |
| `C5` | Inspection recipe | pattern call per wafer | recipe `cnn-final`: decision threshold 0.8, 32 px maps | table `defect_class_result` | every wafer | Pareto view `v_defect_pareto` | `R6` |
| `C6` | Inspection recipe (measurement system) | Gage R&R of the pattern score | total Gage R&R %StudyVar, ndc (Measure-phase recipe: 4.6 %, 30; to be repeated for `cnn-final` before release) | `scripts/run_gage.py` | after any model or recipe change | AIAG acceptance bands | `R7` |
| `C7` | Inspection recipe | per-class recall on a labelled audit sample | not below the frozen test result per class (`results/test_metrics.json`) | manual review of a random sample of flagged wafers | monthly | trend chart of recall | `R7` |
| `C8` | Inspection tools (SYNTHETIC data) | OEE, MTBF, MTTR | fleet OEE reference 0.830 (synthetic) | view `v_tool_health` | daily | trend vs reference | `R8` |

## Reaction plan

| Code | Trigger | Action | Owner |
|---|---|---|---|
| `R1` | wafer below LSL | hold the wafer, check its bin map pattern class; if patterned, send the class to the process owner mapped in `docs/process_causes.md` | yield engineer |
| `R2` | one lot beyond 3 sigma (rule `1`) | hold the lot; review pattern Pareto of the lot; check tool history of the edge / thermal / CMP steps for the dominant class | yield engineer + process-area owner |
| `R3` | several wafers below LSL in one lot | add the lot to the excursion list; compare with neighbouring lots on the I-MR chart | yield engineer |
| `R4` | run or trend rules `2-4` | no hold; open a drift investigation; compare lot genealogy (tools, chambers) of the run | process-area owner |
| `R5` | lot-mean density falls between the two streams | data-integrity check (test program, binning) before any yield conclusion | test / data owner |
| `R6` | Pareto share of one class jumps week over week | confirm with manual review of a sample, then treat as `R2` for the matching process area | inspection application engineer |
| `R7` | Gage R&R or recall outside acceptance | freeze the recipe at the last accepted version; retrain or re-tune; repeat the MSA before release | inspection application engineer |
| `R8` | tool OEE trend down / MTTR up | check unscheduled-down events and PM history of the tool | equipment engineer |
