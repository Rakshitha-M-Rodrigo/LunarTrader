"""Tests for bot.research: no look-ahead, session alignment, conservative fills."""

import numpy as np
import pandas as pd
import pytest

from bot.research.data import _decorate, align_htf, resample, FIVE_MIN
from bot.research.indicators import pivots, trendlines
from bot.research.sim import ExitCfg, manage, run_signals
from bot.research.specs import SPECS, Spec

SPEC0 = Spec("T", tick=0.01, point_value=1.0, fee_side=0.0, slip_ticks=0,
             rth_open="09:30", rth_close="16:00")


def _bars5(start_et: str, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 1, n))
    o = np.concatenate([[100], c[:-1]])
    h = np.maximum(o, c) + rng.uniform(0, 1, n)
    l = np.minimum(o, c) - rng.uniform(0, 1, n)
    start = pd.date_range(pd.Timestamp(start_et, tz="America/New_York"), periods=n,
                          freq="5min").tz_convert("UTC")
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                       "volume": 1.0, "start": start})
    return _decorate(df, FIVE_MIN)


class TestSessionAlignment:
    """Trading-date and 4H bucket boundaries follow the CME 18:00 ET session."""

    def test_evening_bar_belongs_to_next_trade_date(self):
        df = _bars5("2025-03-03 17:55", 2)  # Monday 17:55, 18:00
        assert df["tdate"].iloc[0] == pd.Timestamp("2025-03-03")
        assert df["tdate"].iloc[1] == pd.Timestamp("2025-03-04")

    def test_4h_bars_start_at_18_22_02(self):
        df = _bars5("2025-03-03 18:00", 12 * 10)  # 10 hours
        h4 = resample(df, "4H")
        assert list(h4["et"].dt.hour[:3]) == [18, 22, 2]
        assert h4["end"].iloc[0] == h4["start"].iloc[0] + pd.Timedelta(hours=4)

    def test_daily_end_is_last_bar_close(self):
        df = _bars5("2025-03-03 18:00", 30)
        d = resample(df, "D")
        assert len(d) == 1
        assert d["end"].iloc[0] == df["start"].iloc[-1] + FIVE_MIN
        assert d["high"].iloc[0] == df["high"].max()


class TestNoLookAhead:
    """Indicators and HTF joins at bar t must not change when future bars change."""

    def test_trendlines_causal(self):
        df = _bars5("2025-03-03 18:00", 600, seed=3)
        h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
        full = trendlines(h, l, c, 4, 4)
        t = 400
        cut = trendlines(h[:t + 1], l[:t + 1], c[:t + 1], 4, 4)
        for k in full:
            np.testing.assert_array_equal(full[k][:t + 1], cut[k])

    def test_pivot_needs_right_bars(self):
        h = np.array([1, 2, 5, 2, 1, 0], float)
        ph, _ = pivots(h, h, 2, 2)
        assert ph[2] and ph.sum() == 1
        ph_short, _ = pivots(h[:4], h[:4], 2, 2)  # only 1 right bar exists
        assert not ph_short.any()

    def test_align_htf_waits_for_bar_end(self):
        df = _bars5("2025-03-03 18:00", 12 * 9)
        h4 = resample(df, "4H")
        h4["v"] = np.arange(len(h4))
        out = align_htf(df, h4, ["v"], "x_")
        # bars inside the first 4H window (ends before 22:00) see nothing yet
        assert out["x_v"].iloc[:47].isna().all()
        # the 5m bar ending exactly at 22:00 sees the completed first 4H bar
        assert out["x_v"].iloc[47] == 0
        assert out["x_v"].iloc[48 + 47] == 1


class TestFills:
    """Simulator fills are pessimistic and costs are always deducted."""

    def _arrs(self, o, h, l, c):
        return {"open": np.array(o, float), "high": np.array(h, float),
                "low": np.array(l, float), "close": np.array(c, float),
                "atr": np.ones(len(o))}

    def test_entry_next_open_and_stop_wins_tie(self):
        a = self._arrs([10, 10, 10], [10, 13, 10], [10, 8, 10], [10, 10, 10])
        side = np.array([1, 0, 0]); stop = np.array([9.0, 0, 0])
        tr = run_signals(a, side, stop, SPEC0, ExitCfg(target_r=2.0))
        assert len(tr) == 1
        assert tr[0].entry == 10 and tr[0].reason == "stop" and tr[0].r == pytest.approx(-1)

    def test_gap_through_stop_fills_at_open(self):
        o, h, l, c = [10, 10, 10, 6], [10, 10.5, 10.5, 6], [10, 9.5, 9.5, 5], [10, 10, 10, 6]
        j, px, why = manage(np.array(o, float), np.array(h, float), np.array(l, float),
                            np.array(c, float), np.ones(4), 1, 1, 10.0, 9.0, None,
                            ExitCfg(None), None, 0.0)
        assert (j, px, why) == (3, 6.0, "stop")

    def test_fees_and_slippage_reduce_pnl(self):
        spec = Spec("T", 1.0, 10.0, 2.5, 1, "09:30", "16:00")
        a = self._arrs([10, 10, 30], [10, 30, 30], [10, 10, 30], [10, 30, 30])
        tr = run_signals(a, np.array([1, 0, 0]), np.array([5.0, 0, 0]), spec, ExitCfg(2.0))
        t = tr[0]
        assert t.entry == 11  # open + 1 tick slip
        assert t.reason == "target" and t.exit == pytest.approx(11 + 2 * 6)
        assert t.pnl_pts == pytest.approx(12 - 0.5)  # 2 x $2.50 / $10 per point

    def test_one_position_at_a_time(self):
        a = self._arrs([10] * 6, [10.5] * 6, [9.5] * 6, [10] * 6)
        side = np.array([1, 1, 1, 0, 0, 0]); stop = np.full(6, 5.0)
        tr = run_signals(a, side, stop, SPEC0, ExitCfg(None, max_bars=2))
        assert [t.entry_idx for t in tr] == [1, 3]

    def test_specs_have_positive_costs(self):
        for s in SPECS.values():
            assert s.round_trip_cost_points > 0
