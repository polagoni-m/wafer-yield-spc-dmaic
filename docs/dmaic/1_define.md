# Define

Six Sigma DMAIC methods applied to public data: real wafer maps from a public dataset (WM-811K), a
public process-sensor dataset (UCI SECOM) and SYNTHETIC tool event logs. This is an analysis project,
not an improvement carried out on a running manufacturing line.

## Project charter

| Item | Content |
|---|---|
| Problem statement | Spatially patterned die loss (Edge-Ring, Edge-Loc, Center, Scratch, ...) is visible in the WM-811K wafer maps, but there is no repeatable way in this data set to (a) flag the pattern on every wafer, (b) quantify how much yield it costs, and (c) tell when a lot drifts. |
| Business case | Each patterned wafer points to a process-area cause (see `docs/process_causes.md`). Fast, repeatable pattern calls shorten the path from a bad lot to the tool or step that needs attention. |
| Scope (in) | All 811,457 wafer maps of WM-811K (46,293 lot names); the 172,950 labelled maps for classification; UCI SECOM for sensor-to-fail association; SYNTHETIC tool logs for the OEE and database views. |
| Scope (out) | Physical failure analysis, real tool logs, real process recipes, any change to a real process. |
| Primary metric (Y) | Inspection-classifier macro-F1 on held-out wafers; die yield per wafer. |
| Secondary metrics | Gage R&R of the classifier, per-class recall, lot-level defect density signals on control charts. |
| Goal | Beat the rule-based baseline on macro-F1 with a classifier whose measurement-system variation is acceptable, and put lot-level yield under SPC with a control plan. No numeric target is set in advance; results are reported as measured. |
| Constraints | CPU only; public data has no timestamps (lot-number order is used as a time proxy) and no die size (stated assumption). |

## CTQ tree

```
Customer need: "tell me early, and correctly, when wafers lose yield to a systematic pattern"
|
+-- Correct pattern call ............ CTQ: macro-F1 and per-class recall on held-out wafers
|                                      CTQ: Gage R&R %StudyVar of the classifier's pattern score
+-- Yield visibility ................ CTQ: die yield per wafer vs a stated lower spec (Cpk / Ppk)
|                                      CTQ: killer-defect density D0 from yield-model fits
+-- Early warning on lots ........... CTQ: control-chart signals (Western Electric rules) per lot
+-- Tool availability ............... CTQ: OEE = availability x performance x quality (SYNTHETIC logs)
```

## SIPOC

| Suppliers | Inputs | Process | Outputs | Customers |
|---|---|---|---|---|
| MIR Lab (WM-811K), UCI (SECOM), seeded generator (tool logs) | wafer bin maps, lot names, labels; sensor vectors with pass/fail; tool state events | prepare maps -> classify pattern (rules, CNN) -> compute die yield and defect density -> chart lots (SPC) -> correlate sensors -> load PostgreSQL -> dashboard | pattern per wafer, yield per wafer and lot, control-chart signals, ranked candidate sensors, OEE per tool | yield / inspection engineer, process-area owners (litho, etch, CMP, deposition, implant), tool owners |
