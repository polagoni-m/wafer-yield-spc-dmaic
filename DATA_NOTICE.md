# Data notice

The MIT licence in `LICENSE` covers the code only. Data used or redistributed here keeps its own terms.

## WM-811K (MIR-WM811K)

* Source (no login): http://mirlab.org/dataSet/public/ , file http://mirlab.org/dataset/public/MIR-WM811K.zip
  (the Python folder holds `WM811K.pkl`, the same table often distributed as `LSWMD.pkl`).
* Terms, quoted from the `readme.txt` shipped inside the archive:

  > Copyright 2015 Jyh-Shing Roger Jang (roger.jang@gmail.com)
  >
  > Redistribution and use of this data set, with or without modification, are permitted provided that the
  > following conditions are met:
  >
  > 1. Redistribution in any form must retain the above copyright notice and this list of conditions.
  > 2. Redistribution and use in any form must be accompanied by the following two citations:
  >
  >    [1] Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition and
  >    Similarity Ranking for Large-Scale Data Sets," in IEEE Transactions on Semiconductor Manufacturing,
  >    vol. 28, no. 1, pp. 1-12, Feb. 2015, doi: 10.1109/TSM.2014.2364237.
  >
  >    [2] MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015 http://mirlab.org/dataset/public/

* What this repository redistributes: only `tests/fixtures/wm811k_sample.npz`, 27 unmodified wafer maps
  (3 per class) copied from the dataset for unit tests, under the conditions above (the notice is quoted
  verbatim from the archive's `readme.txt`; the maps are byte-identical to the source pickle). The raw pickle is not
  committed. Everything in `results/` is derived statistics.

## UCI SECOM

* Source: https://archive.ics.uci.edu/dataset/179/secom (download https://archive.ics.uci.edu/static/public/179/secom.zip)
* Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
* Citation: M. McCann and A. Johnston, "SECOM," UCI Machine Learning Repository, 2008, doi: 10.24432/C54305.
* Not redistributed here; `results/` holds derived statistics only.

## Synthetic tool event logs

`data/synthetic/tool_events.csv` is SYNTHETIC, produced by the seeded generator in
`src/waferdmaic/oee.py` (`scripts/run_oee.py`). It describes no real equipment. MIT, like the code.
