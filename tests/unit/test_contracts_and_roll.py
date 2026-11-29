import json
"""Tests for contract selection/roll rules, symbol-scoped broker exits, and controller rolls."""

import asyncio
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

import bot.risk.engine as risk_mod
from bot.execution.contracts import ContractInfo, is_tradeable, needs_roll, pick_contract
from bot.execution.ibkr_broker import IBKRBroker
from bot.data.session_bars import session_4h_bars
from bot.risk.engine import RiskEngine
from bot.portfolio.tracker import PortfolioTracker
from bot.runners.swing_4h import Swing4HController, SwingState, load_state, market_open, save_state
from tests.unit.test_trendline_break_4h import (
    H, FakeBroker, _run, FakeNotify, StubStrategy, _bars_1h, _ctl,
)

MGC = [ContractInfo(1, "20261229", "202612"), ContractInfo(2, "20270125", "202701"),
       ContractInfo(3, "20270224", "202702"), ContractInfo(4, "20270428", "202704")]
MNG = [ContractInfo(10, "20261224", "202701"), ContractInfo(11, "20270126", "202702")]


class TestContractRules:
    """Metals avoid first notice and non-active months; energy avoids last trade."""

    def test_metal_front_before_buffer(self):
        assert pick_contract("MGC", MGC, date(2026, 11, 20)).con_id == 1

    def test_metal_skips_month_inside_fnd_buffer_and_serial_month(self):
        # Dec within 7 days of Dec 1; Jan is not an active month -> Feb
        assert pick_contract("MGC", MGC, date(2026, 11, 26)).con_id == 3

    def test_energy_rolls_before_last_trade(self):
        assert pick_contract("MNG", MNG, date(2026, 12, 18)).con_id == 10
        assert pick_contract("MNG", MNG, date(2026, 12, 20)).con_id == 11

    def test_needs_roll(self):
        held = MGC[0]
        assert needs_roll("MGC", held, MGC, date(2026, 11, 20)) is None
        assert needs_roll("MGC", held, MGC, date(2026, 11, 25)).con_id == 3

    def test_no_tradeable_raises(self):
        with pytest.raises(ValueError):
            pick_contract("MNG", MNG[:1], date(2027, 1, 1))

    def test_is_tradeable_oz_same_as_mgc(self):
        c = ContractInfo(5, "20270224", "202702")
        assert is_tradeable("1OZ", c, date(2027, 1, 24)) and not is_tradeable("1OZ", c, date(2027, 1, 25))


def _trade(symbol, otype="STP", done=False, aux=3500.0):
    t = MagicMock()
    t.contract.symbol = symbol
    t.order = SimpleNamespace(orderType=otype, auxPrice=aux, transmit=True, orderId=7, parentId=0)
    t.isDone.return_value = done
    t.orderStatus = SimpleNamespace(status="Submitted", filled=0, avgFillPrice=0.0)
    t.log = []
    return t


def _echo(t, fill_px=None):
    """placeOrder side effect: IBKR accepts and echoes the sent order (optionally fills)."""
    def place(contract, order):
        t.log.append(SimpleNamespace(errorCode=0, status="Submitted", message="Modify"))
        t.order = SimpleNamespace(**vars(order))
        if fill_px is not None:
            t.isDone.return_value = True
            t.orderStatus = SimpleNamespace(status="Filled", filled=2, avgFillPrice=fill_px)
        return t
    return place


def _reject(t, code=10147):
    def place(contract, order):
        t.log.append(SimpleNamespace(errorCode=0, status="Submitted", message="Modify"))  # local entry
        t.log.append(SimpleNamespace(errorCode=code, status="", message="rejected"))
        return t
    return place


class TestBrokerExits:
    """Exits never leave a window without a stop, and only touch their own symbol."""

    def _broker(self):
        b = IBKRBroker()
        b._ib = MagicMock()
        b._ib.reqPositionsAsync = AsyncMock()
        return b

    def test_cancel_symbol_orders_leaves_other_symbols(self):
        b = self._broker()
        mng, mgc = _trade("MNG"), _trade("MGC")
        b._ib.openTrades.return_value = [mng, mgc]
        assert _run(b.cancel_symbol_orders("MNG")) == 1
        b._ib.cancelOrder.assert_called_once_with(mng.order)
        b._ib.reqGlobalCancel.assert_not_called()

    def test_close_converts_existing_stop_to_market(self):
        b = self._broker()
        stop = _trade("MNG")
        original = stop.order
        b._ib.openTrades.return_value = [stop, _trade("MGC")]
        b._ib.placeOrder.side_effect = _echo(stop, fill_px=3.456)
        assert _run(b.close_position("MNG", timeout=0.5)) == pytest.approx(3.456)
        sent = b._ib.placeOrder.call_args.args[1]
        assert sent.orderType == "MKT" and sent is not original and original.orderType == "STP"
        b._ib.cancelOrder.assert_not_called()

    def test_rejected_conversion_keeps_stop_and_falls_back_safely(self):
        b = self._broker()
        stop = _trade("MNG")
        b._ib.openTrades.return_value = [stop]
        b._ib.placeOrder.side_effect = _reject(stop)
        # fallback cancels and must see the cancel confirmed; here it is not -> no close sent
        assert _run(b.close_position("MNG", timeout=0.3)) is None
        assert stop.order.orderType == "STP"          # cached view still matches the broker
        assert b._ib.placeOrder.call_count == 1       # no blind market order

    def test_close_without_stop_waits_for_cancels_before_market(self):
        b = self._broker()
        tgt = _trade("MNG", otype="LMT", done=False)
        b._ib.openTrades.return_value = [tgt]
        assert _run(b.close_position("MNG", timeout=0.1)) is None  # cancel never confirmed
        b._ib.placeOrder.assert_not_called()

    def test_close_without_stop_or_orders_sends_market(self):
        b = self._broker()
        b._ib.openTrades.return_value = []
        b._ib.positions.return_value = [SimpleNamespace(
            contract=SimpleNamespace(symbol="MNG", exchange=""), position=2)]
        placed = MagicMock()
        placed.isDone.return_value = True
        placed.orderStatus = SimpleNamespace(status="Filled", filled=2, avgFillPrice=3.5)
        b._ib.placeOrder.return_value = placed
        assert _run(b.close_position("MNG", timeout=0.1)) == 3.5
        contract, order = b._ib.placeOrder.call_args.args
        assert order.action == "SELL" and order.totalQuantity == 2 and contract.exchange == "NYMEX"
        b._ib.reqPositionsAsync.assert_awaited()

    def test_close_flat_returns_none(self):
        b = self._broker()
        b._ib.openTrades.return_value = []
        b._ib.positions.return_value = []
        assert _run(b.close_position("MNG")) is None

    def test_position_qty_disconnected_raises(self):
        b = self._broker()
        b._ib.isConnected.return_value = False
        with pytest.raises(ConnectionError):
            _run(b.position_qty("MGC"))

    def test_modify_stop_error_is_not_success(self):
        b = self._broker()
        t = _trade("MGC")
        b._ib.placeOrder.side_effect = _reject(t)
        b._ib.openTrades.return_value = [t]
        assert _run(b.modify_stop("MGC", 3600.0)) is False
        assert t.order.auxPrice == 3500.0

    def test_local_modify_entry_alone_is_not_an_ack(self):
        b = self._broker()
        t = _trade("MGC")
        b._ib.placeOrder.side_effect = lambda c, o: t.log.append(
            SimpleNamespace(errorCode=0, status="Submitted", message="Modify"))
        b._ib.openTrades.return_value = [t]
        assert _run(b._send_and_confirm(t, SimpleNamespace(auxPrice=3600.0),
                                        lambda: t.order.auxPrice == 3600.0, timeout=0.3)) is False

    def test_modify_stop_ack_on_echo(self):
        b = self._broker()
        t = _trade("MGC")
        b._ib.placeOrder.side_effect = _echo(t)
        b._ib.openTrades.return_value = [t]
        assert _run(b.modify_stop("MGC", 3600.0)) is True
        assert t.order.auxPrice == 3600.0


class RollBroker(FakeBroker):
    def __init__(self, bars, basis=0.0):
        super().__init__(bars)
        self.qty = 1
        self.roll_due = True
        self._basis = basis
        self.closed = 0

    async def roll_target(self, symbol):
        return ContractInfo(3, "20270224", "202702") if self.roll_due else None

    async def close_position(self, symbol):
        self.closed += 1
        self.qty = 0
        return 3000.0

    def refresh_contract(self, symbol):
        self.roll_due = False

    async def quote(self, symbol):
        return 3020.0

    async def basis(self, symbol, held=False):
        return self._basis


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk_state.json")
    b = _bars_1h(10)
    return tmp_path, b, b.index[-1] + 8 * H


class TestControllerRoll:
    """Expiring months are rolled with levels shifted by the calendar spread."""

    def test_roll_shifts_levels_and_records_old_leg(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 2950.0, 2990.0, 3400.0, 3005.0))
        br, notify = RollBroker(b), FakeNotify()
        ctl = _ctl(tmp, br, StubStrategy(), notify)
        status = _run(ctl.tick(now))
        assert status.startswith("rolled(shift +20.00)")
        order, kind = br.placed[0]
        assert kind == "market" and order.stop_loss == 3010.0 and order.take_profit == 3420.0
        assert order.contracts == 1
        st = load_state(tmp / "swing.json")
        assert st.is_open and st.best == pytest.approx(3025.0)   # same +20.00 shift as the stop
        assert ("close", 500.0) in notify.events    # 50 pts = 500 ticks x $1
        assert st.carried_pnl == 500.0               # not yet booked to the kill switch
        assert ctl.risk._state.get("realized_pnl", 0.0) == 0.0
        assert br.stops == [3011.0]                  # trail ran after the roll (stub +1)

    def test_basis_converts_entry_levels(self, env):
        tmp, b, now = env
        br = FakeBroker(b)
        br.basis = lambda s, held=False: _coro(15.0)
        ctl = _ctl(tmp, br, StubStrategy(_sig()))
        assert _run(ctl.tick(now)) == "entered-long"
        order, _ = br.placed[0]
        assert (order.signal.entry_price, order.stop_loss, order.take_profit) == (3015.0, 3005.0, 3115.0)

    def test_unknown_basis_blocks_entry(self, env):
        tmp, b, now = env
        br = FakeBroker(b)
        br.basis = lambda s, held=False: _coro(None)
        ctl = _ctl(tmp, br, StubStrategy(_sig()))
        assert _run(ctl.tick(now)) == "skip-no-basis"
        assert br.placed == []


async def _coro(v):
    return v


def _sig():
    from tests.unit.test_trendline_break_4h import _signal
    return _signal()


class TestControllerSafety:
    """Review fixes: no false exits, no halt-hour orders, pending/roll recovery."""

    def test_disconnected_does_nothing(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 3000.0, 2990.0, 3100.0, 3000.0))
        br = FakeBroker(b)
        br.is_connected = lambda: False
        notify = FakeNotify()
        assert _run(_ctl(tmp, br, StubStrategy(_sig()), notify).tick(now)) == "disconnected"
        assert notify.events == [] and load_state(tmp / "swing.json").is_open

    def test_position_query_connection_error_is_not_an_exit(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 3000.0, 2990.0, 3100.0, 3000.0))
        br = FakeBroker(b)

        async def boom(symbol):
            raise ConnectionError
        br.position_qty = boom
        assert _run(_ctl(tmp, br, StubStrategy()).tick(now)) == "disconnected"
        assert load_state(tmp / "swing.json").is_open

    def test_market_closed_leaves_bar_unconsumed(self, env):
        tmp, b, _ = env
        sat = pd.Timestamp("2025-01-18 12:00", tz="America/New_York").tz_convert("UTC")
        ctl = _ctl(tmp, FakeBroker(b), StubStrategy(_sig()))
        assert _run(ctl.tick(sat)) == "market-closed"
        assert ctl.state.last_bar_end == ""

    def test_halt_hour_is_closed(self):
        t = pd.Timestamp("2025-01-15 17:02", tz="America/New_York")
        assert not market_open(t) and market_open(t + pd.Timedelta(hours=1))
        assert not market_open(pd.Timestamp("2025-01-17 17:30", tz="America/New_York"))
        assert market_open(pd.Timestamp("2025-01-19 18:02", tz="America/New_York"))

    def test_unconfirmed_entry_becomes_pending_then_adopted(self, env):
        tmp, b, now = env
        br = FakeBroker(b)

        async def no_fill(order, entry_type="limit"):
            br.placed.append((order, entry_type))
            return []
        br.place_bracket = no_fill
        ctl = _ctl(tmp, br, StubStrategy(_sig()))
        br.bars = b.iloc[:-8]                          # one 4H bar earlier
        assert _run(ctl.tick(now)) == "entry-pending"
        assert load_state(tmp / "swing.json").pending
        br.bars = b
        br.qty, br.fill_px = 5, 3001.0                 # filled at the reopen
        status = _run(ctl.tick(now))
        assert status.startswith("pending-adopted;")
        st = load_state(tmp / "swing.json")
        assert not st.pending and st.entry == 3001.0 and st.contracts == 5

    def test_pending_never_filled_is_cancelled(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 3000.0, 2990.0, 3100.0, 3000.0,
                                                  pending=True))
        br = FakeBroker(b)
        br.cancelled = 0

        async def cancel(symbol):
            br.cancelled += 1
            return 1
        br.cancel_symbol_orders = cancel
        assert _run(_ctl(tmp, br, StubStrategy(_sig())).tick(now)) == "pending-expired"
        assert br.cancelled == 1 and br.placed == []
        assert not load_state(tmp / "swing.json").is_open

    def test_crash_mid_roll_resumes_reentry(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 2950.0, 2990.0, 3400.0, 3005.0,
                                                  rolling=True, roll_exit=3000.0, carried_pnl=500.0))
        br = RollBroker(b)
        br.qty = 0
        status = _run(_ctl(tmp, br, StubStrategy()).tick(now))
        assert status.startswith("rolled(shift +20.00)")
        st = load_state(tmp / "swing.json")
        assert st.is_open and not st.rolling and st.carried_pnl == 500.0

    def test_final_exit_books_carried_roll_pnl(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 3020.0, 3010.0, 3420.0, 3025.0,
                                                  carried_pnl=500.0))
        br = FakeBroker(b)
        br.fill_px = 3010.0                            # stopped out: -10 pts = -$100
        ctl = _ctl(tmp, br, StubStrategy())
        _run(ctl.tick(now))
        assert ctl.risk._state["realized_pnl"] == pytest.approx(400.0)

    def test_trail_applies_every_missed_bar(self, env):
        tmp, b, now = env
        bars = session_4h_bars(b, now)
        last = str(bars["end"].iloc[-4])               # three bars missed
        save_state(tmp / "swing.json", SwingState("long", 1, 3000.0, 2990.0, 3100.0, 3000.0,
                                                  last_bar_end=last))
        br = FakeBroker(b); br.qty = 1
        assert _run(_ctl(tmp, br, StubStrategy()).tick(now)) == "trail->2993.0"


class TestRecoveryPaths:
    """Second-review fixes: exact adopted roll levels, no double entry, pending P&L."""

    def test_adopted_roll_uses_levels_actually_sent(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState(
            "long", 1, 2950.0, 2990.0, 3400.0, 3005.0, rolling=True, roll_exit=3000.0,
            roll_sent=True, roll_stop=3010.0, roll_target=3420.0, roll_shift=20.0,
            roll_started="2025-01-15T20:00:00+00:00"))
        br = RollBroker(b)
        br.qty, br.fill_px = 1, 3021.3                 # slippage vs the 3020 quote
        br.roll_due = False                            # held month is now the new one
        assert _run(_ctl(tmp, br, StubStrategy()).tick(now)).startswith("roll-adopted;")
        st = load_state(tmp / "swing.json")
        assert (st.stop >= 3010.0, st.target, st.best, st.rolling) == (True, 3420.0, 3025.0, False)

    def test_resumed_roll_cancels_and_detects_round_trip(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState(
            "long", 1, 2950.0, 2990.0, 3400.0, 3005.0, rolling=True, roll_exit=3000.0,
            roll_sent=True, roll_stop=3010.0, roll_target=3420.0, roll_shift=20.0,
            roll_started="2025-01-15T20:00:00+00:00", carried_pnl=500.0))
        br = RollBroker(b)
        br.qty = 0
        br.cancel_entry = lambda s: _coro("none")
        br.executions_today = lambda s: _coro([("BUY", 1, 3020.0, "2025-01-15T20:01:00+00:00"),
                                               ("SELL", 1, 3010.0, "2025-01-15T21:00:00+00:00")])
        ctl = _ctl(tmp, br, StubStrategy())
        assert _run(ctl.tick(now)) == "roll-filled-and-closed"
        assert br.placed == []                         # no second entry
        assert ctl.risk._state["realized_pnl"] == pytest.approx(400.0)   # -100 leg + 500 carried

    def test_resumed_roll_unconfirmed_cancel_waits(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState(
            "long", 1, 2950.0, 2990.0, 3400.0, 3005.0, rolling=True, roll_exit=3000.0,
            roll_sent=True, roll_started="2025-01-15T20:00:00+00:00"))
        br = RollBroker(b)
        br.qty = 0
        br.cancel_entry = lambda s: _coro("unknown")
        assert _run(_ctl(tmp, br, StubStrategy()).tick(now)) == "roll-unresolved"
        assert br.placed == [] and load_state(tmp / "swing.json").rolling

    def test_pending_filled_and_stopped_books_pnl(self, env):
        tmp, b, now = env
        save_state(tmp / "swing.json", SwingState("long", 1, 3000.0, 2990.0, 3100.0, 3000.0,
                                                  entry_time="2025-01-15T20:00:00+00:00", pending=True))
        br = FakeBroker(b)
        br.cancel_entry = lambda s: _coro("none")
        br.executions_today = lambda s: _coro([("BUY", 1, 3001.0, "2025-01-15T20:00:05+00:00", 0.95),
                                               ("SELL", 1, 2990.0, "2025-01-15T22:00:00+00:00", 0.95)])
        ctl = _ctl(tmp, br, StubStrategy(_sig()))
        assert _run(ctl.tick(now)).startswith("pending-filled-and-closed")
        assert ctl.risk._state["realized_pnl"] == pytest.approx(-110.0 - 1.9)   # incl. commissions


def test_loss_recorded_before_first_approve_survives_day_reset(tmp_path, monkeypatch):
    """RiskEngine fix: record_pnl starts the day itself, so approve() can't wipe it."""
    from bot.strategies.base import Side, Signal
    monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk.json")
    r = RiskEngine(daily_loss_limit_pct=0.03)
    r.record_pnl(-400.0)                                # e.g. overnight swing stop-out
    sig = Signal(Side.LONG, "MGC", 3000.0, 2990.0, 3100.0, "t", "4H", "TrendlineBreak4H")
    assert r.approve(sig, account_equity=10_000, open_positions=[]) is None   # 4% > 3% limit
    assert r._state["realized_pnl"] == -400.0


def test_unbalanced_executions_are_not_booked(tmp_path, monkeypatch):
    """A partial / manual fill must not produce a guessed P&L."""
    monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk.json")
    b = _bars_1h(10)
    save_state(tmp_path / "swing.json", SwingState("long", 2, 3000.0, 2990.0, 3100.0, 3000.0,
                                                   entry_time="2025-01-15T20:00:00+00:00", pending=True))
    br = FakeBroker(b)
    br.cancel_entry = lambda s: _coro("none")
    br.executions_today = lambda s: _coro([("BUY", 2, 3001.0, "2025-01-15T20:00:05+00:00", 1.0),
                                           ("SELL", 1, 2990.0, "2025-01-15T22:00:00+00:00", 1.0)])
    ctl = _ctl(tmp_path, br, StubStrategy())
    assert _run(ctl.tick(b.index[-1] + 8 * H)).startswith("pending-expired")
    assert ctl.risk._state.get("realized_pnl", 0.0) == 0.0


class TestCrossContractSignals:
    """1OZ traded from MGC's chart: history from the signal symbol, levels via cross_basis."""

    def _broker(self, b, basis):
        br = FakeBroker(b)
        br.asked = []
        orig = br.history_1h

        async def hist(symbol, duration):
            br.asked.append(symbol)
            return await orig(symbol, duration)
        br.history_1h = hist
        br.cross_basis = lambda s, sig, held=False: _coro(basis)
        return br

    def test_entry_uses_signal_chart_and_cross_basis(self, env):
        tmp, b, now = env
        br = self._broker(b, 4.0)
        strat = StubStrategy(_sig())
        strat.symbol = "1OZ"
        ctl = Swing4HController(strat, RiskEngine(), br, FakeNotify(), PortfolioTracker(),
                                tmp / "swing.json", signal_symbol="MGC")
        assert _run(ctl.tick(now)) == "entered-long"
        assert br.asked == ["MGC"]
        order = br.placed[0][0]
        assert order.signal.entry_price == 3004.0 and order.stop_loss == 2994.0   # +4 basis

    def test_missing_cross_quote_blocks_entry(self, env):
        tmp, b, now = env
        br = self._broker(b, None)
        strat = StubStrategy(_sig())
        strat.symbol = "1OZ"
        ctl = Swing4HController(strat, RiskEngine(), br, FakeNotify(), PortfolioTracker(),
                                tmp / "swing.json", signal_symbol="MGC")
        assert _run(ctl.tick(now)) == "skip-no-basis" and br.placed == []


class TestFairPrice:
    """Basis quotes use the bid/ask mid and reject thin, wide markets."""

    def test_mid_and_wide_spread(self):
        tk = lambda b, a: SimpleNamespace(bid=b, ask=a)
        assert IBKRBroker._fair_price(tk(4000.0, 4000.5), "1OZ") == 4000.25
        assert IBKRBroker._fair_price(tk(4000.0, 4002.0), "1OZ") is None   # 8 ticks wide
        assert IBKRBroker._fair_price(tk(float("nan"), 4000.0), "1OZ") is None
        assert IBKRBroker._fair_price(tk(0.0, 4000.0), "MGC") is None


def test_roll_aborts_when_shifted_target_already_reached(env):
    tmp, b, now = env
    save_state(tmp / "swing.json", SwingState("long", 1, 2950.0, 2990.0, 3001.0, 3005.0))
    br = RollBroker(b)          # old month exits at 3000, next month quotes 3020: shift +20
    st = load_state(tmp / "swing.json")
    st.target = 2995.0          # shifted target 3015 is already below the 3020 quote
    save_state(tmp / "swing.json", st)
    status = _run(_ctl(tmp, br, StubStrategy()).tick(now))
    assert "roll-flat (shifted target already reached)" in status and br.placed == []


class TestMinOneContract:
    """Opt-in small-account rule: 1 contract when sizing gives 0 but risk <= cap."""

    def _sig(self, stop):
        from bot.strategies.base import Side, Signal
        return Signal(Side.LONG, "1OZ", 4000.0, stop, 4400.0, "t", "4H", "TrendlineBreak4H")

    def test_off_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "r.json")
        r = RiskEngine(max_risk_per_trade_pct=0.02)
        assert r.approve(self._sig(3900.0), 2150.0, []) is None      # $100 risk > $43 budget

    def test_takes_one_within_cap_and_rejects_beyond(self, tmp_path, monkeypatch):
        monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "r.json")
        r = RiskEngine(max_risk_per_trade_pct=0.02, min_one_max_risk_pct=0.05)
        assert r.approve(self._sig(3900.0), 2150.0, []).contracts == 1   # $100 = 4.7%
        assert r.approve(self._sig(3880.0), 2150.0, []) is None          # $120 = 5.6%


def test_kill_switch_is_shared_across_runner_processes(tmp_path, monkeypatch):
    """Two engines (= two symbol runners) add to one daily total; neither overwrites the other."""
    from bot.strategies.base import Side, Signal
    monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk.json")
    a, b = RiskEngine(daily_loss_limit_pct=0.03), RiskEngine(daily_loss_limit_pct=0.03)
    a.record_pnl(-200.0)
    b.record_pnl(-150.0)                       # b never saw a's loss in memory
    sig = Signal(Side.LONG, "MGC", 3000.0, 2990.0, 3100.0, "t", "4H", "TrendlineBreak4H")
    assert a.approve(sig, account_equity=10_000, open_positions=[]) is None   # -350 > 3% of 10k
    assert json.loads((tmp_path / "risk.json").read_text())["realized_pnl"] == -350.0


def test_shares_sized_by_risk_and_capped_by_cash(tmp_path, monkeypatch):
    from bot.strategies.base import Side, Signal
    monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk.json")
    r = RiskEngine(max_risk_per_trade_pct=0.02, max_contracts_per_symbol=5)
    o = r.approve(Signal(Side.LONG, "GLD", 370.0, 364.0, 394.0, "t", "4H", "x"), 2150.0, [])
    assert o.contracts == 5            # $43 / $6 = 7 shares, cash cap 2150/370 = 5
    o = r.approve(Signal(Side.LONG, "GLD", 100.0, 99.0, 104.0, "t", "4H", "x"), 2150.0, [])
    assert o.contracts == 21           # $43 / $1 = 43, cash cap 21 (> max_contracts 5: shares exempt)


class TestStockOrders:
    """GLD: stop-limit stops (work outside RTH), 2109 is a failure, shares fit buying power."""

    def test_stock_bracket_uses_stop_limit_outside_rth(self):
        from bot.risk.engine import Order
        from bot.strategies.base import Side, Signal
        b = IBKRBroker()
        b._ib = MagicMock()
        b._ib.client.getReqId.side_effect = iter(range(100, 200))
        b._ib.reqTickersAsync = AsyncMock(return_value=[SimpleNamespace(ask=370.10, bid=370.00)])
        b._ib.qualifyContractsAsync = AsyncMock()
        sig = Signal(Side.LONG, "GLD", 370.0, 364.0, 394.0, "t", "4H", "x")
        legs = _run(b._stock_bracket("BUY", "SELL", Order(sig, 5, 364.0, 394.0)))
        parent, tp, sl = legs
        assert parent.orderType == "LMT" and parent.lmtPrice == round(370.10 * 1.002, 2)
        assert sl.orderType == "STP LMT" and sl.auxPrice == 364.0 and sl.lmtPrice == 360.36
        assert all(o.outsideRth for o in legs) and sl.transmit and not parent.transmit

    def test_2109_fails_stock_stop_move(self):
        b = IBKRBroker()
        b._ib = MagicMock()
        t = _trade("GLD", otype="STP LMT")
        t.order.action = "SELL"
        t.order.lmtPrice = 360.0
        b._ib.placeOrder.side_effect = _reject(t, code=2109)
        b._ib.openTrades.return_value = [t]
        assert _run(b.modify_stop("GLD", 366.0)) is False

    def test_shares_capped_by_available_funds(self, tmp_path, monkeypatch):
        from bot.strategies.base import Side, Signal
        monkeypatch.setattr(risk_mod, "_STATE_FILE", tmp_path / "risk.json")
        r = RiskEngine(max_risk_per_trade_pct=0.02)
        o = r.approve(Signal(Side.LONG, "GLD", 100.0, 99.0, 104.0, "t", "4H", "x"), 2150.0, [],
                      available_margin=800.0)
        assert o.contracts == 8
