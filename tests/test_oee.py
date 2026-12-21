import pandas as pd
import pytest

from waferdmaic import oee


def ev(state, start_h, end_h, wafers=0, rej=0, ct=60.0, tool="T1"):
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    return {"tool_id": tool, "state": state, "start_ts": t0 + pd.Timedelta(hours=start_h),
            "end_ts": t0 + pd.Timedelta(hours=end_h), "wafers_processed": wafers, "wafers_rejected": rej, "ideal_cycle_s": ct}


def test_hand_example():
    # 24 h: 2 h non-scheduled, 2 h PM, 3 h unscheduled down (2 events), 15 h productive, 2 h standby.
    # planned = 20 h; availability = 15/20 = 0.75. 720 wafers x 60 s = 12 h ideal -> performance 12/15 = 0.8.
    # 18 rejects -> quality 702/720 = 0.975. OEE = 0.75 * 0.8 * 0.975 = 0.585.
    rows = [ev("NON_SCHEDULED", 0, 2), ev("SCHEDULED_DOWN", 2, 4), ev("PRODUCTIVE", 4, 12, 400, 10),
            ev("UNSCHEDULED_DOWN", 12, 14), ev("PRODUCTIVE", 14, 21, 320, 8), ev("UNSCHEDULED_DOWN", 21, 22),
            ev("STANDBY", 22, 24)]
    r = oee.oee(pd.DataFrame(rows)).iloc[0]
    assert r["planned_h"] == pytest.approx(20)
    assert r["availability"] == pytest.approx(0.75)
    assert r["performance"] == pytest.approx(0.8)
    assert r["quality"] == pytest.approx(0.975)
    assert r["oee"] == pytest.approx(0.585)
    assert r["mtbf_h"] == pytest.approx(7.5)
    assert r["mttr_h"] == pytest.approx(1.5)


def test_generator_is_seeded_and_bounded():
    a = oee.generate(days=5, seed=1)
    b = oee.generate(days=5, seed=1)
    pd.testing.assert_frame_equal(a, b)
    t = oee.oee(a)
    assert ((t["oee"] > 0) & (t["oee"] <= 1)).all()
    assert set(a["state"]) <= set(oee.STATES)
    # segments tile the horizon without gaps per tool
    for _, g in a.groupby("tool_id"):
        assert (g["start_ts"].iloc[1:].to_numpy() == g["end_ts"].iloc[:-1].to_numpy()).all()


def test_committed_synthetic_log_matches_generator():
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_oee

    committed = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "synthetic" / "tool_events.csv",
                            parse_dates=["start_ts", "end_ts"])
    regen = oee.generate(days=run_oee.DAYS, seed=run_oee.SEED)
    assert len(committed) == len(regen)
    assert (committed["wafers_processed"].to_numpy() == regen["wafers_processed"].to_numpy()).all()
