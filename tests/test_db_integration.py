"""Integration tests against a real PostgreSQL server (a postgres:16 service container in CI).
Skipped when DATABASE_URL is not set."""
import math
import os
from pathlib import Path

import pandas as pd
import pytest

from waferdmaic import db, oee

pytestmark = [pytest.mark.db, pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="DATABASE_URL not set")]
FIX = Path(__file__).parent / "fixtures" / "db"


def frames():
    lots = pd.read_csv(FIX / "lots.csv")
    wafers = pd.read_csv(FIX / "wafers.csv")
    wafers["true_label"] = wafers["true_label"].astype(object).where(wafers["true_label"].notna(), None)
    wafers["split"] = wafers["split"].astype(object).where(wafers["split"].notna(), None)
    recipes = pd.read_csv(FIX / "recipes.csv")
    recipes["augmentation"] = recipes["augmentation"].map({True: True, "true": True}).astype(object)
    results = pd.read_csv(FIX / "results.csv")
    events = oee.generate(days=3, seed=5)
    return lots, wafers, recipes, results, events


@pytest.fixture(scope="module")
def conn():
    c = db.connect()
    db.apply_schema(c)
    lots, wafers, recipes, results, events = frames()
    db.load(c, lots=lots, wafers=wafers, recipes=recipes, results=results, events=events)
    yield c
    c.close()


def test_row_counts(conn):
    n = db.query(conn, """SELECT (SELECT count(*) FROM lot) l, (SELECT count(*) FROM wafer) w,
                                 (SELECT count(*) FROM defect_class_result) r, (SELECT count(*) FROM inspection_recipe) i""").iloc[0]
    assert (n["l"], n["w"], n["r"], n["i"]) == (3, 9, 18, 2)


def test_yield_by_lot_view(conn):
    v = db.query(conn, "SELECT * FROM v_yield_by_lot ORDER BY lot_id").set_index("lot_id")
    assert v.loc[1, "die_yield"] == pytest.approx(0.9)
    assert v.loc[2, "die_yield"] == pytest.approx(0.9)
    assert v.loc[3, "die_yield"] == pytest.approx(0.5)
    assert v.loc[3, "defect_density_cm2"] == pytest.approx(math.log(2))
    assert v.loc[1, "defect_density_cm2"] == pytest.approx(-math.log(0.9))
    assert v.loc[2, "mean_wafer_yield"] == pytest.approx(0.9)
    assert int(v.loc[3, "wafers"]) == 4


def test_pareto_view(conn):
    v = db.query(conn, "SELECT * FROM v_defect_pareto WHERE recipe = 'rules-v1' ORDER BY pareto_rank, predicted_class")
    assert v["predicted_class"].tolist() == ["Edge-Ring", "Center", "Scratch"]
    assert v["wafers"].tolist() == [3, 2, 1]
    assert [round(float(x), 2) for x in v["cum_pct"]] == [50.0, 83.33, 100.0]
    c = db.query(conn, "SELECT sum(pct) s FROM v_defect_pareto WHERE recipe = 'cnn-final'").iloc[0]["s"]
    assert float(c) == pytest.approx(100.0)


def test_tool_health_view_matches_python(conn):
    _, _, _, _, events = frames()
    py = oee.oee(events).set_index("tool_id")
    v = db.query(conn, "SELECT * FROM v_tool_health").set_index("tool_id")
    assert set(v.index) == set(py.index)
    assert v["synthetic"].all()
    for col in ("availability", "performance", "quality", "oee", "mtbf_h", "mttr_h"):
        for t in py.index:
            a = float("nan") if v.loc[t, col] is None else float(v.loc[t, col])
            b = float(py.loc[t, col])
            assert a == pytest.approx(b, rel=1e-9, abs=1e-12) or (math.isnan(b) and math.isnan(a))


def test_constraints_reject_bad_rows(conn):
    import psycopg

    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.cursor() as cur:
            cur.execute("INSERT INTO wafer VALUES (99, 1, 5, 100, 101, 1.0, NULL, NULL)")
    conn.rollback()
    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO tool_event (tool_id, state, start_ts, end_ts, ideal_cycle_s, is_synthetic)
                           VALUES ('X', 'PRODUCTIVE', now(), now(), 60, false)""")
    conn.rollback()


def test_dashboard_builds_from_sql(conn):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import db_report

    page = db_report.build(conn, min_lot_wafers=1)
    assert "SYNTHETIC" in page and "v_tool_health" in page and "lot3" in page
