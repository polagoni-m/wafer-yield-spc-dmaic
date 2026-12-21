#!/usr/bin/env bash
# One-command reproduction of every file in results/.
#
#   WAFER_DATA=/path/with/WM811K.pkl-and-secom  WAFER_WORK=/path/for/intermediates  ./reproduce.sh
#
# Needs: Python 3.12 with requirements-train.txt installed, the WM-811K pickle
# (http://mirlab.org/dataset/public/MIR-WM811K.zip) and UCI SECOM (secom.data, secom_labels.data in
# $WAFER_DATA/secom). Optional: DATABASE_URL pointing at an empty PostgreSQL 16 database for the
# loader and the dashboard. CPU only; the CNN steps take roughly 1.5-2 hours on 12 cores and resume
# from checkpoints if interrupted.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python scripts/prepare_wm811k.py        # intermediates + results/data_summary.json + test fixture
python scripts/run_yield.py             # results/yield_models.json
python scripts/run_spc.py               # results/spc.json, spc_lot_series.csv
python scripts/run_rules.py             # results/rules_val.json (train + val only)
bash scripts/run_doe_training.sh        # 9 CNN runs (DOE cells x 2 seeds + 1 Gage operator)
python scripts/run_gage.py              # results/gage_rr.json
python scripts/run_doe.py               # results/doe.json
python scripts/train_cnn.py --name final --from-doe --epochs 10 --seed 0 --none-cap 20000
python scripts/evaluate_test.py         # the only step that reads the test split
python scripts/check_lot_split.py       # sensitivity check on a lot-grouped split (one more CNN run)
python scripts/run_secom.py             # results/secom.json, secom_sensor_ranking.csv
python scripts/run_oee.py               # SYNTHETIC tool logs + results/oee.json
python scripts/run_analyze.py           # results/analyze.json, Pareto + fishbone figures
if [ -n "${DATABASE_URL:-}" ]; then
  python scripts/db_load.py
  python scripts/db_report.py           # results/dashboard.html, built only from SQL views
fi
python -m pytest -q
