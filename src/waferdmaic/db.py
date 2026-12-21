"""PostgreSQL loader and queries (psycopg 3). The connection string comes from DATABASE_URL."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

SCHEMA = Path(__file__).resolve().parents[2] / "db" / "schema.sql"


def connect(url: str | None = None):
    import psycopg

    return psycopg.connect(url or os.environ["DATABASE_URL"], autocommit=False)


def apply_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA.read_text())
    conn.commit()


def _py(v):
    """numpy scalars -> Python scalars; NaN / NaT -> NULL."""
    if v is None or v is pd.NaT:
        return None
    if hasattr(v, "item") and not isinstance(v, pd.Timestamp):
        v = v.item()
    if isinstance(v, float):
        if v != v:
            return None
        if v.is_integer():  # pandas turns int columns with NULLs into float; COPY accepts "32" for both types
            return int(v)
    return v


def _copy(conn, table: str, df: pd.DataFrame, cols: list[str]) -> int:
    with conn.cursor() as cur:
        with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
            for row in df[cols].itertuples(index=False, name=None):
                cp.write_row([_py(v) for v in row])
    return len(df)


def load(conn, *, lots: pd.DataFrame, wafers: pd.DataFrame, recipes: pd.DataFrame | None = None,
         results: pd.DataFrame | None = None, events: pd.DataFrame | None = None) -> dict:
    """Bulk-load data frames with COPY. ``results`` has a ``recipe`` column holding the recipe name."""
    n = {}
    n["lot"] = _copy(conn, "lot", lots, ["lot_id", "lot_name", "die_count"])
    n["wafer"] = _copy(conn, "wafer", wafers, ["wafer_id", "lot_id", "wafer_index", "die_count", "fail_count",
                                               "die_area_cm2", "true_label", "split"])
    if recipes is not None:
        n["inspection_recipe"] = _copy(conn, "inspection_recipe", recipes,
                                       ["name", "classifier", "map_resolution", "decision_threshold", "augmentation", "notes"])
    if results is not None:
        with conn.cursor() as cur:
            cur.execute("SELECT name, recipe_id FROM inspection_recipe")
            ids = dict(cur.fetchall())
        r = results.assign(recipe_id=results["recipe"].map(ids))
        n["defect_class_result"] = _copy(conn, "defect_class_result", r,
                                         ["wafer_id", "recipe_id", "predicted_class", "pattern_score"])
    if events is not None:
        n["tool_event"] = _copy(conn, "tool_event", events, ["tool_id", "state", "start_ts", "end_ts", "wafers_processed",
                                                             "wafers_rejected", "ideal_cycle_s"])
    conn.commit()
    return n


def query(conn, sql: str, params=None) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)
