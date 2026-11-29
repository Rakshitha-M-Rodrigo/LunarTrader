"""Tests for TrendlineBreak4H, live 4H session bars, and the swing controller."""

import asyncio
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import bot.risk.engine as risk_mod
from bot.data.session_bars import session_4h_bars
from bot.execution.ibkr_broker import Fill
from bot.portfolio.tracker import PortfolioTracker
from bot.research.data import _decorate, resample
from bot.research.specs import SPECS
from bot.research.strategies import prepare, trendline_signals
from bot.risk.engine import RiskEngine
from bot.runners.swing_4h import Swing4HController, SwingState, load_state, save_state
from bot.strategies.base import Side, Signal
from bot.strategies.trendline_break_4h import TrendlineBreak4H

H = pd.Timedelta(hours=1)


def _run(coro):
    """Run a coroutine without asyncio.run(), which unsets the loop that
    older tests obtain via asyncio.get_event_loop()."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def _bars_1h(days: int = 110, seed: int = 7, drift: float = 0.6) -> pd.DataFrame:
    """Synthetic 1h futures bars, 18:00–17:00 ET sessions (17:00 hour closed)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(pd.Timestamp("2025-01-05 18:00", tz="America/New_York"),
                        periods=days * 24, freq="1h")
    idx = idx[idx.hour != 17]
    n = len(idx)
    regime = np.sign(np.sin(np.arange(n) / 400.0)) * drift
    c = 3000 + np.cumsum(rng.normal(regime * 0.3, 4.0, n))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) + rng.uniform(0, 3, n)
    l = np.minimum(o, c) - rng.uniform(0, 3, n)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0},
                        index=idx.tz_convert("UTC"))


def _research_frames(b1h: pd.DataFrame) -> dict:
    df = b1h.copy()
    df["start"] = df.index
    df = _decorate(df.reset_index(drop=True), H)
    return {"4H": resample(df, "4H", base=H), "D": resample(df, "D", base=H)}


class TestSessionBars:
    """Live 4H bars match research 4H bars and never include unfinished buckets."""

    def test_matches_research_resample(self):
        b = _bars_1h(20)
        now = b.index[-1] + pd.Timedelta(hours=6)
        live = session_4h_bars(b, now)
        ref = _research_frames(b)["4H"]
        ref = ref.iloc[: len(live)]
        for k in ("open", "high", "low", "close"):
            np.testing.assert_allclose(live[k].to_numpy(), ref[k].to_numpy())
        assert (live["end"].to_numpy() == ref["end"].to_numpy()).all()

    def test_drops_incomplete_bucket_and_partial_hour(self):
        b = _bars_1h(5)
        # 'now' = 20:30 ET on a session day: 18:00 bucket (ends 22:00) not complete
        t = pd.Timestamp("2025-01-08 20:30", tz="America/New_York").tz_convert("UTC")
        live = session_4h_bars(b[b.index <= t], t)
        assert live["end"].max() <= t
        assert live["et"].iloc[-1].hour == 14   # last complete bucket is 14:00-17:00


class TestParityWithResearch:
    """Live strategy signals equal the research backtest signals bar for bar."""

    def test_side_and_stop_identical(self):
        b = _bars_1h(110)
        fr = _research_frames(b)
        prep = prepare(fr, "4H", SPECS["MGC"], 5)
        r_side, r_stop = trendline_signals(prep, "break_cont", "D", buf_atr=0.75,
                                           skip_sessions=((22, 2),), session_vol_gate=2.0)
        live = session_4h_bars(b, b.index[-1] + pd.Timedelta(hours=8))
        s = TrendlineBreak4H("MGC")
        l_side, l_stop, _ = s.evaluate(live)
        n = len(live) - 6  # final session may be incomplete in the live view
        assert r_side[:n].astype(int).tolist() == l_side[:n].astype(int).tolist()
        m = r_side[:n] != 0
        assert m.sum() > 0, "synthetic data should produce signals"
        np.testing.assert_allclose(r_stop[:n][m], l_stop[:n][m])

    def test_on_bar_emits_signal_on_signal_bar(self):
        b = _bars_1h(110)
        live = session_4h_bars(b, b.index[-1] + pd.Timedelta(hours=8))
        s = TrendlineBreak4H("MGC")
        side, stop, _ = s.evaluate(live)
        idx = [i for i in np.flatnonzero(side) if i + 1 >= s.warmup_bars()]
        assert idx, "need a signal after warm-up"
        i = idx[0]
        sig = s.on_bar(live.iloc[: i + 1])
        assert sig is not None and sig.strategy == "TrendlineBreak4H"
        assert (sig.side == Side.LONG) == (side[i] > 0)
        risk = abs(sig.entry_price - sig.stop_loss)
        assert abs(sig.take_profit - sig.entry_price) == pytest.approx(4 * risk, abs=0.051)

    def test_no_signal_before_warmup(self):
        b = _bars_1h(30)
        live = session_4h_bars(b, b.index[-1] + pd.Timedelta(hours=8))
        assert TrendlineBreak4H("MGC").on_bar(live) is None


class TestTrailStop:
    """Chandelier trail only tightens and is rounded to tick."""

    def test_long_ratchets_and_never_loosens(self):
        b = session_4h_bars(_bars_1h(30), _bars_1h(30).index[-1] + 8 * H)
        s = TrendlineBreak4H("MGC")
        stop, best = 0.0, 0.0
        stops = []
        for i in range(30, len(b)):
            stop, best = s.trail_stop(Side.LONG, 0.0, stop, best, b.iloc[: i + 1])
            stops.append(stop)
        assert all(b2 >= a2 for a2, b2 in zip(stops, stops[1:]))
        assert all(abs(x * 10 - round(x * 10)) < 1e-6 for x in stops)

    def test_short_stop_moves_down_only(self):
        b = session_4h_bars(_bars_1h(30), _bars_1h(30).index[-1] + 8 * H)
        s = TrendlineBreak4H("MGC")
        stop, best = 1e9, 1e9
        prev = stop
        for i in range(30, len(b)):
            stop, best = s.trail_stop(Side.SHORT, 0.0, stop, best, b.iloc[: i + 1])
            assert stop <= prev
            prev = stop


class TestSchedule:
    """Ticks run 2 minutes after each 4H bucket close."""

    def test_next_run(self):
        from swing_main import next_run
        et = ZoneInfo("America/New_York")
        assert next_run(datetime(2026, 12, 1, 10, 5, tzinfo=et)).hour == 14
        r = next_run(datetime(2026, 12, 1, 17, 1, tzinfo=et))
        assert (r.hour, r.minute) == (18, 2)      # 17:00 bar acted on at the reopen
        r = next_run(datetime(2026, 12, 1, 23, 0, tzinfo=et))
        assert (r.day, r.hour) == (2, 2)


# ── controller ───────────────────────────────────────────────────────────────

class FakeBroker:
    def __init__(self, bars):
        self.bars, self.qty, self.placed, self.stops = bars, 0, [], []
        self.fill_px = None

    async def history_1h(self, symbol, duration):
        return self.bars

    async def position_qty(self, symbol):
        return self.qty

    async def account_equity(self):
        return 100_000.0

    async def available_margin(self):
        return 90_000.0

    async def open_positions(self):
        return []

    async def place_bracket(self, order, entry_type="limit"):
        self.placed.append((order, entry_type))
        self.qty = order.contracts if order.side == Side.LONG else -order.contracts
        side = "BUY" if order.side == Side.LONG else "SELL"
        return [Fill(1, order.symbol, side, order.contracts, order.signal.entry_price + 0.1, 1.0)]

    async def modify_stop(self, symbol, px):
        self.stops.append(px)
        return True

    async def last_fill_price(self, symbol):
        return self.fill_px


class FakeNotify:
    def __init__(self):
        self.events = []

    async def on_fill(self, fill, strategy=""):
        self.events.append("fill")

    async def on_close(self, trade):
        self.events.append(("close", round(trade.realized_pnl, 2)))

    async def on_error(self, msg):
        self.events.append("error")


class StubStrategy:
    name = "TrendlineBreak4H"
    symbol = "MGC"

    def __init__(self, signal=None):
        self.signal = signal

    def warmup_bars(self):
        return 0

    def on_bar(self, bars):
        return self.signal

    def trail_stop(self, side, entry, stop, best, bars):
        return stop + 1.0, best

    def reset(self):
        pass

    def round_price(self, px, down=None):
        return round(px, 1)


def _signal():
    return Signal(Side.LONG, "MGC", 3000.0, 2990.0, 3100.0, "test", "4H", "TrendlineBreak4H")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk_state.json")
    b = _bars_1h(10)
    now = b.index[-1] + 8 * H
    return tmp_path, b, now


def _ctl(tmp_path, broker, strat, notify=None):
    return Swing4HController(strat, RiskEngine(), broker, notify or FakeNotify(),
                             PortfolioTracker(), tmp_path / "swing.json")


class TestController:
    """Reconciliation, entry, trailing and persistence with a fake broker."""

    def test_flat_signal_enters_market_bracket_and_persists(self, env):
        tmp, b, now = env
        br = FakeBroker(b)
        ctl = _ctl(tmp, br, StubStrategy(_signal()))
        assert _run(ctl.tick(now)) == "entered-long"
        order, kind = br.placed[0]
        # $100k x 1% = $1,000 risk; 10 pts = 100 ticks x $1 = $100/contract -> 10, capped at 5
        assert kind == "market" and order.contracts == 5
        st = load_state(tmp / "swing.json")
        assert st.is_open and st.side == "long" and st.stop == 2990.0 and st.entry == 3000.1

    def test_open_position_trails_stop(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 3000.0, 2990.0, 3100.0, 3000.0))
        br = FakeBroker(b); br.qty = 1
        ctl = _ctl(tmp, br, StubStrategy())
        assert _run(ctl.tick(now)) == "trail->2991.0"
        assert br.stops == [2991.0]
        assert load_state(tmp / "swing.json").stop == 2991.0

    def test_broker_flat_records_exit_pnl(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 2, 3000.0, 2990.0, 3100.0, 3000.0))
        br = FakeBroker(b); br.fill_px = 3012.0
        notify = FakeNotify()
        ctl = _ctl(tmp, br, StubStrategy(), notify)
        status = _run(ctl.tick(now))
        assert status.startswith("closed;")
        assert ("close", 240.0) in notify.events   # 120 ticks x $1 x 2
        assert not load_state(tmp / "swing.json").is_open

    def test_unmanaged_position_alerts_and_does_not_trade(self, env):
        tmp, b, now = env
        br = FakeBroker(b); br.qty = 3
        notify = FakeNotify()
        ctl = _ctl(tmp, br, StubStrategy(_signal()), notify)
        assert _run(ctl.tick(now)) == "unmanaged-position"
        assert br.placed == [] and "error" in notify.events

    def test_short_history_warns_once(self, env):
        tmp, b, now = env
        br = FakeBroker(b)
        notify = FakeNotify()
        strat = StubStrategy()
        strat.warmup_bars = lambda: 10_000
        ctl = _ctl(tmp, br, strat, notify)
        _run(ctl.tick(now))
        _run(ctl.tick(now + 4 * H))
        assert notify.events.count("error") == 1

    def test_same_bar_twice_is_noop(self, env):
        tmp, b, now = env
        br = FakeBroker(b)
        ctl = _ctl(tmp, br, StubStrategy())
        _run(ctl.tick(now))
        assert _run(ctl.tick(now)) == "no-new-bar"


class TestAsiaSessionFilter:
    """22:00-02:00 ET signal bars are dropped (shared research/live logic)."""

    def test_in_sessions_wraps_midnight(self):
        from bot.research.strategies import in_sessions
        et = pd.Series(pd.to_datetime(["2025-01-15 21:00", "2025-01-15 22:00", "2025-01-15 23:00",
                                       "2025-01-16 01:00", "2025-01-16 02:00", "2025-01-16 14:00"]))
        assert in_sessions(et, ((22, 2),)).tolist() == [False, True, True, True, False, False]

    def test_live_strategy_drops_asia_signals_only(self):
        fr = _research_frames(_bars_1h(110))
        h4 = session_4h_bars(_bars_1h(110), _bars_1h(110).index[-1] + 2 * H)
        on = TrendlineBreak4H("MGC")
        off = TrendlineBreak4H("MGC", {"skip_sessions": ()})
        s_on, _, _ = on.evaluate(h4)
        s_off, _, _ = off.evaluate(h4)
        asia = h4["et"].dt.hour.isin([22, 23, 0, 1]).to_numpy()
        assert (s_on[asia] == 0).all()
        assert (s_on[~asia] == s_off[~asia]).all()


class TestAdaptiveSessionGate:
    """Asian-bar signals survive only with >= 2x that session's usual volume."""

    def _df(self, vols, hour=22):
        et = pd.Series(pd.date_range("2025-01-01 22:00", periods=len(vols), freq="1D"))
        return pd.DataFrame({"et": et, "volume": vols})

    def test_rel_volume_uses_only_past_same_bucket(self):
        from bot.research.strategies import bucket_rel_volume
        rv = bucket_rel_volume(self._df([100.0] * 25 + [300.0]))
        assert np.isnan(rv[:20]).all()          # warm-up
        assert rv[-1] == pytest.approx(3.0)     # 300 vs median 100 of prior bars

    def test_gate_keeps_high_volume_asia_signal(self):
        from bot.research.strategies import Prepared
        n = 26
        df = self._df([100.0] * (n - 1) + [250.0])
        arrs = {k: np.full(n, 100.0) for k in ("open", "high", "low", "close")}
        arrs["close"] = arrs["close"] + 1; arrs["atr"] = np.full(n, 1.0)
        tl = {"res": np.full(n, 100.5), "res_brk": np.zeros(n, bool), "sup": np.full(n, 99.0),
              "sup_brk": np.zeros(n, bool), "last_pl": np.full(n, 99.0), "last_ph": np.full(n, 102.0)}
        df["d_bias"] = 1; df["h4_struct"] = 0
        prep = Prepared(df, arrs, tl, "4H", None, None)
        gated, _ = trendline_signals(prep, "break_cont", "D", skip_sessions=((22, 2),), session_vol_gate=2.0)
        hard, _ = trendline_signals(prep, "break_cont", "D", skip_sessions=((22, 2),))
        assert gated[-1] == 1 and (gated[:-1] == 0).all()   # only the 2.5x bar survives
        assert (hard == 0).all()


class TestStockSchedule:
    """Stocks: extended hours 04:00-20:00 ET Mon-Fri; post-market bar acted on at 04:02."""

    def test_stock_hours(self):
        from bot.runners.swing_4h import stock_market_open
        t = lambda s: pd.Timestamp(s, tz="America/New_York")
        assert stock_market_open(t("2026-12-01 04:00")) and stock_market_open(t("2026-12-01 19:59"))
        assert not stock_market_open(t("2026-12-01 20:00")) and not stock_market_open(t("2026-12-01 03:59"))
        assert not stock_market_open(t("2026-12-05 10:00"))          # Saturday

    def test_stock_next_run(self):
        from swing_main import STOCK_BOUNDARY_HOURS, next_run
        from zoneinfo import ZoneInfo
        et = ZoneInfo("America/New_York")
        r = next_run(datetime(2026, 12, 1, 18, 5, tzinfo=et), STOCK_BOUNDARY_HOURS)
        assert (r.day, r.hour, r.minute) == (2, 4, 2)
