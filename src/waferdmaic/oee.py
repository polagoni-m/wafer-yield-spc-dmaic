"""SYNTHETIC tool event logs and OEE-style metrics.

Everything produced by ``generate`` is synthetic: the states follow SEMI E10 names, but the durations,
rates and tool names are invented by a seeded random generator so the OEE arithmetic and the database
views have something to run on. No real equipment data is involved.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STATES = ["PRODUCTIVE", "STANDBY", "ENGINEERING", "SCHEDULED_DOWN", "UNSCHEDULED_DOWN", "NON_SCHEDULED"]


@dataclass
class ToolProfile:
    tool_id: str
    ideal_cycle_s: float  # ideal seconds per wafer
    speed_loss: float  # actual cycle = ideal * (1 + speed_loss)
    mtbf_h: float  # mean productive hours between unscheduled downs
    mttr_h: float
    reject_rate: float


DEFAULT_TOOLS = [
    ToolProfile("SYN-INSP-01", 60.0, 0.08, 40.0, 2.0, 0.004),
    ToolProfile("SYN-INSP-02", 60.0, 0.15, 25.0, 3.5, 0.006),
    ToolProfile("SYN-INSP-03", 75.0, 0.05, 60.0, 1.5, 0.003),
    ToolProfile("SYN-REVIEW-01", 120.0, 0.10, 30.0, 4.0, 0.010),
]


def generate(days: int = 28, seed: int = 20261221, tools=DEFAULT_TOOLS, start="2026-01-05") -> pd.DataFrame:
    """Seeded SYNTHETIC event log: one row per state segment with wafers processed/rejected."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start, tz="UTC")
    horizon = days * 24.0
    rows = []
    for tp in tools:
        t = 0.0
        next_pm = rng.uniform(100, 168)
        while t < horizon:
            if t >= next_pm:  # preventive maintenance
                dur, state = rng.uniform(4, 8), "SCHEDULED_DOWN"
                next_pm = t + dur + 168.0
            else:
                u = rng.random()
                if u < 0.62:
                    dur, state = rng.exponential(tp.mtbf_h / 3), "PRODUCTIVE"
                elif u < 0.80:
                    dur, state = rng.exponential(1.5), "STANDBY"
                elif u < 0.86:
                    dur, state = rng.exponential(1.0), "ENGINEERING"
                elif u < 0.86 + 0.10 * 25.0 / tp.mtbf_h:
                    dur, state = rng.lognormal(np.log(tp.mttr_h), 0.6), "UNSCHEDULED_DOWN"
                elif u < 0.97:
                    dur, state = rng.exponential(tp.mtbf_h / 3), "PRODUCTIVE"
                else:
                    dur, state = rng.uniform(2, 8), "NON_SCHEDULED"
            dur = min(dur, horizon - t)
            wafers = rejects = 0
            if state == "PRODUCTIVE":
                wafers = int(dur * 3600.0 / (tp.ideal_cycle_s * (1 + tp.speed_loss) * rng.uniform(0.97, 1.03)))
                rejects = int(rng.binomial(wafers, tp.reject_rate))
            rows.append(
                {
                    "tool_id": tp.tool_id,
                    "state": state,
                    "start_ts": t0 + pd.to_timedelta(t, unit="h"),
                    "end_ts": t0 + pd.to_timedelta(t + dur, unit="h"),
                    "wafers_processed": wafers,
                    "wafers_rejected": rejects,
                    "ideal_cycle_s": tp.ideal_cycle_s,
                }
            )
            t += dur
    df = pd.DataFrame(rows)
    df["start_ts"] = df["start_ts"].dt.round("s")
    df["end_ts"] = df["end_ts"].dt.round("s")
    return df


def oee(events: pd.DataFrame) -> pd.DataFrame:
    """OEE per tool.

    planned time  = total - NON_SCHEDULED - SCHEDULED_DOWN
    availability  = PRODUCTIVE time / planned time
    performance   = ideal_cycle * wafers processed / PRODUCTIVE time
    quality       = good wafers / wafers processed
    MTBF / MTTR   = productive hours per unscheduled down / mean unscheduled down duration
    """
    e = events.copy()
    e["hours"] = (pd.to_datetime(e["end_ts"]) - pd.to_datetime(e["start_ts"])).dt.total_seconds() / 3600.0
    out = []
    for tool, g in e.groupby("tool_id", sort=True):
        h = g.groupby("state")["hours"].sum().reindex(STATES, fill_value=0.0)
        total = h.sum()
        planned = total - h["NON_SCHEDULED"] - h["SCHEDULED_DOWN"]
        prod = h["PRODUCTIVE"]
        wafers = g["wafers_processed"].sum()
        rej = g["wafers_rejected"].sum()
        ideal = (g["ideal_cycle_s"] * g["wafers_processed"]).sum() / 3600.0
        n_fail = int((g["state"] == "UNSCHEDULED_DOWN").sum())
        a = prod / planned if planned > 0 else 0.0
        p = ideal / prod if prod > 0 else 0.0
        q = (wafers - rej) / wafers if wafers > 0 else 0.0
        out.append(
            {
                "tool_id": tool,
                "total_h": total,
                "planned_h": planned,
                "productive_h": prod,
                "unscheduled_down_h": h["UNSCHEDULED_DOWN"],
                "wafers_processed": int(wafers),
                "wafers_rejected": int(rej),
                "availability": a,
                "performance": p,
                "quality": q,
                "oee": a * p * q,
                "n_unscheduled_downs": n_fail,
                "mtbf_h": prod / n_fail if n_fail else float("nan"),
                "mttr_h": h["UNSCHEDULED_DOWN"] / n_fail if n_fail else float("nan"),
            }
        )
    return pd.DataFrame(out)
