"""4H swing runner: one tick per completed 4H session bar.

Each tick:
  1. Skip if disconnected or the CME market is closed (the bar stays unconsumed
     and is processed at the next open tick).
  2. Fetch 1h bars, build complete 4H bars; skip if no new bar since last tick.
  3. Reconcile with a freshly requested broker position:
       - pending entry (unconfirmed fill)  -> adopt it if filled, else cancel it
       - rolling (crash mid-roll)          -> finish the re-entry or adopt it
       - state open, broker flat           -> stop/target filled: record P&L
       - state open, broker open           -> roll if due, then ratchet the trail
                                              over every bar since the last tick
       - state flat, broker open           -> unmanaged position: alert only
  4. If flat: strategy.on_bar -> RiskEngine.approve -> market bracket order.

State is persisted to JSON after every step that changes the broker position,
so a restart never trails from stale levels. Exits are broker-resident orders.

Example:
    ctl = Swing4HController(strategy, risk, broker, dispatcher, tracker, state_path)
    await ctl.tick(now=pd.Timestamp.now(tz="UTC"))
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bot.data.session_bars import session_4h_bars
from bot.execution.ibkr_broker import Fill
from bot.portfolio.tracker import ClosedTrade, PortfolioTracker
from bot.risk.engine import CONTRACTS, Order, RiskEngine
from bot.strategies.base import Side, Signal
from bot.strategies.trendline_break_4h import TrendlineBreak4H

log = logging.getLogger(__name__)


@dataclass
class SwingState:
    side: str = ""            # "long" | "short" | "" (flat)
    contracts: int = 0
    entry: float = 0.0
    stop: float = 0.0
    target: float = 0.0
    best: float = 0.0
    entry_time: str = ""
    last_bar_end: str = ""
    pending: bool = False     # entry order sent, fill not yet confirmed
    rolling: bool = False     # old month closed, next month not yet confirmed
    roll_exit: float = 0.0    # old-month exit price of an in-progress roll
    carried_pnl: float = 0.0  # realized roll legs, booked to RiskEngine at final exit
    roll_sent: bool = False   # next-month re-entry order has been transmitted
    roll_stop: float = 0.0    # exact stop / target sent with that re-entry bracket
    roll_target: float = 0.0
    roll_shift: float = 0.0   # quote(next month) - roll_exit used for those levels
    roll_started: str = ""    # UTC iso time the roll began (execution lookups)

    @property
    def is_open(self) -> bool:
        return self.side in ("long", "short")

    @property
    def sign(self) -> int:
        return 1 if self.side == "long" else -1


def load_state(path: Path) -> SwingState:
    """Read persisted state; missing or corrupt file -> flat state."""
    try:
        raw = json.loads(path.read_text())
        known = {f.name for f in fields(SwingState)}
        return SwingState(**{k: v for k, v in raw.items() if k in known})
    except Exception:
        return SwingState()


def save_state(path: Path, st: SwingState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(st), indent=2))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ts(iso: str) -> pd.Timestamp:
    t = pd.Timestamp(iso)
    return t.tz_localize("UTC") if t.tzinfo is None else t


def market_open(now: pd.Timestamp) -> bool:
    """CME Globex hours: Sun 18:00 ET → Fri 17:00 ET, closed daily 17:00–18:00 ET.

    Exchange holidays are not modelled; an order sent into one is handled by
    the pending-entry path.

    Example:
        market_open(pd.Timestamp("2026-12-05 12:00", tz="America/New_York"))  # Saturday -> False
    """
    et = now.tz_convert("America/New_York")
    wd, hm = et.weekday(), et.hour * 60 + et.minute
    if 17 * 60 <= hm < 18 * 60:
        return False
    if wd == 5:
        return False
    if wd == 6:
        return hm >= 18 * 60
    if wd == 4:
        return hm < 17 * 60
    return True


def stock_market_open(now: pd.Timestamp) -> bool:
    """US stock extended hours: Mon-Fri 04:00-20:00 ET (holidays not modelled).

    Example:
        stock_market_open(pd.Timestamp("2026-12-01 05:00", tz="America/New_York"))  # True
    """
    et = now.tz_convert("America/New_York")
    return et.weekday() < 5 and 4 * 60 <= et.hour * 60 + et.minute < 20 * 60


class Swing4HController:
    """Stateful 4H swing loop for one symbol.

    Args:
        strategy: TrendlineBreak4H instance.
        risk: RiskEngine (mandatory gate).
        broker: Object with history_1h, position_qty, place_bracket, modify_stop,
                last_fill_price, account_equity, available_margin, open_positions;
                optional: is_connected, roll_target, close_position, refresh_contract,
                quote, basis, cancel_symbol_orders.
        dispatcher: NotificationDispatcher.
        tracker: PortfolioTracker.
        state_path: JSON file for crash-safe state.
        history: IBKR duration for the 1h request. >= 250 days needed for exact
                 parity with the backtest (EMA50 warm-up); "1 Y" default.
        signal_symbol: Contract whose chart generates signals (default: the traded
                 symbol). A thin contract can be traded from a liquid twin's chart,
                 e.g. 1OZ from MGC; levels are converted with broker.cross_basis.
    """

    def __init__(self, strategy: TrendlineBreak4H, risk: RiskEngine, broker, dispatcher,
                 tracker: PortfolioTracker, state_path: Path, history: str = "1 Y",
                 signal_symbol: str | None = None) -> None:
        self.s = strategy
        self.risk = risk
        self.broker = broker
        self.notify = dispatcher
        self.tracker = tracker
        self.path = state_path
        self.history = history
        self.state = load_state(state_path)
        self.symbol = strategy.symbol
        self.signal_symbol = signal_symbol or strategy.symbol
        from bot.execution.contracts import is_stock
        self._is_open = stock_market_open if is_stock(self.symbol) else market_open
        self._warned_short = False
        if self.state.is_open and not self.state.pending:
            self._seed_tracker(self.state.entry, self.state.contracts)

    # ── main loop ────────────────────────────────────────────────────────────

    async def tick(self, now: pd.Timestamp) -> str:
        """Run one decision cycle. Returns a short status string (logged + tested)."""
        if hasattr(self.broker, "is_connected") and not self.broker.is_connected():
            return "disconnected"
        if not self._is_open(now):
            return "market-closed"
        bars_1h = await self.broker.history_1h(self.signal_symbol, self.history)
        bars = session_4h_bars(bars_1h, now)
        if bars.empty:
            return "no-bars"
        if len(bars) < self.s.warmup_bars() and not self._warned_short:
            self._warned_short = True
            await self.notify.on_error(
                f"{self.symbol}: only {len(bars)} 4H bars from IBKR (< {self.s.warmup_bars()}); "
                "no entries until history is long enough")
        last_end = str(bars["end"].iloc[-1])
        if last_end == self.state.last_bar_end:
            return "no-new-bar"

        try:
            qty = await self.broker.position_qty(self.symbol)
        except ConnectionError:
            return "disconnected"

        status = ""
        if self.state.rolling:
            status = await self._resume_roll(qty)
            if not self.state.is_open or self.state.rolling:
                return self._finish(last_end, status)
            qty = self.state.sign * self.state.contracts
        if self.state.pending:
            status += await self._resolve_pending(qty)
            if not self.state.is_open:
                if status.endswith("pending-expired"):
                    return self._finish(last_end, status)
                # filled-then-stopped or never filled: fall through to entry check

        if self.state.is_open and qty == 0:
            await self._record_exit(await self.broker.last_fill_price(self.symbol)
                                    or float(bars["close"].iloc[-1]))
            status += "closed;"
        elif self.state.is_open:
            if qty * self.state.sign <= 0:
                await self.notify.on_error(f"{self.symbol}: broker qty {qty} disagrees with state "
                                           f"{self.state.side} x{self.state.contracts} — not acting")
                return self._finish(last_end, status + "qty-mismatch")
            side = Side.LONG if self.state.sign > 0 else Side.SHORT
            if hasattr(self.broker, "roll_target") and await self.broker.roll_target(self.symbol):
                status += await self._roll(side)
                if not self.state.is_open or self.state.rolling:
                    return self._finish(last_end, status)
            status += await self._trail(side, bars)
            return self._finish(last_end, status)
        elif qty != 0:
            await self.notify.on_error(
                f"{self.symbol}: broker shows {qty} contracts but runner state is flat — "
                "not managing it. Close or adopt manually.")
            return self._finish(last_end, status + "unmanaged-position")

        status += await self._maybe_enter(bars)
        return self._finish(last_end, status)

    def _finish(self, last_end: str, status: str) -> str:
        self.state.last_bar_end = last_end
        save_state(self.path, self.state)
        return status

    # ── entries ──────────────────────────────────────────────────────────────

    async def _maybe_enter(self, bars: pd.DataFrame) -> str:
        sig = self.s.on_bar(bars)
        if sig is None:
            return "no-signal"
        basis = await self._basis(held=False)
        if basis is None:
            await self.notify.on_error(f"{self.symbol}: signal skipped — cannot price contract basis")
            return "skip-no-basis"
        if basis:
            r = self.s.round_price
            sig = Signal(sig.side, sig.symbol, r(sig.entry_price + basis), r(sig.stop_loss + basis),
                         r(sig.take_profit + basis), sig.reason + f" (basis {basis:+.2f})",
                         sig.timeframe, sig.strategy, sig.timestamp)
        order = self.risk.approve(sig, await self.broker.account_equity(),
                                  await self._positions(), await self.broker.available_margin())
        if order is None:
            return "rejected"
        sent_at = _now_iso()   # before sending: a late fill must still be after it
        fill = await self._place(order)
        if fill is None:
            # Persist intent; next tick adopts the fill or cancels the order.
            self.state = SwingState(side=sig.side.value, contracts=order.contracts,
                                    entry=sig.entry_price, stop=order.stop_loss,
                                    target=order.take_profit, best=sig.entry_price,
                                    entry_time=sent_at,
                                    last_bar_end=self.state.last_bar_end, pending=True)
            await self.notify.on_error(f"{self.symbol}: entry not confirmed yet — will adopt or cancel next tick")
            return "entry-pending"
        self._open_from_fill(fill, order)
        await self.notify.on_fill(fill, strategy=self.s.name)
        return f"entered-{sig.side.value}"

    async def _resolve_pending(self, qty: int) -> str:
        st = self.state
        if qty * st.sign > 0:
            px = await self.broker.last_fill_price(self.symbol) or st.entry
            self.state = replace(st, pending=False, contracts=abs(qty), entry=px, best=px)
            self._seed_tracker(px, abs(qty))
            return "pending-adopted;"
        if qty != 0:
            return ""  # opposite sign: falls to the qty-mismatch alert
        outcome = await self._cancel_entry()
        if outcome == "unknown":
            await self.notify.on_error(f"{self.symbol}: pending entry cancel not confirmed — retry next tick")
            return "pending-unresolved"
        pnl = await self._round_trip_pnl(st.entry_time)
        if pnl is not None:   # filled and already stopped/targeted out before this tick
            self.risk.record_pnl(pnl + st.carried_pnl)
            await self.notify.on_error(f"{self.symbol}: pending entry filled and closed; P&L {pnl:+.2f} booked")
            self.state = SwingState(last_bar_end=st.last_bar_end)
            return "pending-filled-and-closed"
        self.state = SwingState(last_bar_end=st.last_bar_end)
        return "pending-expired"

    async def _cancel_entry(self) -> str:
        if hasattr(self.broker, "cancel_entry"):
            return await self.broker.cancel_entry(self.symbol)
        if hasattr(self.broker, "cancel_symbol_orders"):
            await self.broker.cancel_symbol_orders(self.symbol)
        return "cancelled"

    async def _round_trip_pnl(self, since_iso: str) -> float | None:
        """USD P&L of an entry+exit visible in today's executions since `since_iso`.

        None when no entry-side execution is visible (IBKR shows only today's).
        """
        if not hasattr(self.broker, "executions_today") or not since_iso:
            return None
        since = _ts(since_iso)
        ex = [e for e in await self.broker.executions_today(self.symbol) if _ts(e[3]) >= since]
        entry_side = "BUY" if self.state.sign > 0 else "SELL"
        if not any(e[0] == entry_side for e in ex):
            return None
        if sum(q if e[0] == "BUY" else -q for e in ex for q in [e[1]]) != 0:
            return None  # unbalanced (manual trade, partial, still open): don't guess
        spec = CONTRACTS[self.symbol]
        cash = sum((e[2] if e[0] == "SELL" else -e[2]) * e[1] for e in ex)
        commission = sum(e[4] for e in ex if len(e) > 4)
        return cash / spec.tick_size * spec.tick_value - commission

    async def _place(self, order: Order) -> Fill | None:
        fills = await self.broker.place_bracket(order, entry_type="market")
        want = "BUY" if order.side == Side.LONG else "SELL"
        return next((f for f in fills if f.side == want and f.contracts > 0), None)

    def _open_from_fill(self, fill: Fill, order: Order, **extra) -> None:
        self.tracker.on_fill(fill, strategy=self.s.name)
        self.state = SwingState(side=order.side.value, contracts=fill.contracts,
                                entry=fill.avg_fill_price, stop=order.stop_loss,
                                target=order.take_profit, best=fill.avg_fill_price,
                                entry_time=_now_iso(),
                                last_bar_end=self.state.last_bar_end, **extra)

    # ── trailing ─────────────────────────────────────────────────────────────

    async def _trail(self, side: Side, bars: pd.DataFrame) -> str:
        basis = await self._basis(held=True)
        if basis is None:
            await self.notify.on_error(f"{self.symbol}: cannot price contract basis — stop not moved")
            return "hold-no-basis"
        # Apply the trail for every bar completed since the last processed one.
        ends = pd.to_datetime(bars["end"])
        last = pd.Timestamp(self.state.last_bar_end) if self.state.last_bar_end else ends.iloc[-1]
        todo = [i for i in range(len(bars)) if ends.iloc[i] > last] or [len(bars) - 1]
        st = self.state
        stop_c, best_c = st.stop - basis, st.best - basis
        for i in todo:
            stop_c, best_c = self.s.trail_stop(side, st.entry - basis, stop_c, best_c, bars.iloc[: i + 1])
        new_stop = self.s.round_price(stop_c + basis, down=side == Side.LONG)
        new_stop = max(new_stop, st.stop) if side == Side.LONG else min(new_stop, st.stop)
        st.best = best_c + basis
        if new_stop == st.stop:
            return "hold"
        if await self.broker.modify_stop(self.symbol, new_stop):
            st.stop = new_stop
            return f"trail->{new_stop}"
        await self.notify.on_error(f"{self.symbol}: broker did not accept stop {new_stop}; still {st.stop}")
        return "trail-failed"

    # ── rolls ────────────────────────────────────────────────────────────────

    async def _roll(self, side: Side) -> str:
        """Phase 1: close the expiring month (its own stop is converted to market)."""
        exit_px = await self.broker.close_position(self.symbol)
        if exit_px is None:
            await self.notify.on_error(f"{self.symbol}: roll close not confirmed — check TWS")
            return "roll-close-failed"
        leg = self._leg_pnl(exit_px)
        trade = self.tracker.on_close(self.symbol, exit_px)
        if trade:
            await self.notify.on_close(trade)
        self.state = replace(self.state, rolling=True, roll_exit=exit_px, roll_started=_now_iso(),
                             carried_pnl=self.state.carried_pnl + leg)
        save_state(self.path, self.state)
        return await self._roll_reenter()

    async def _roll_reenter(self) -> str:
        """Phase 2: open the next month with levels shifted by the calendar spread."""
        st = self.state
        side = Side.LONG if st.sign > 0 else Side.SHORT
        self.broker.refresh_contract(self.symbol)
        new_px = await self.broker.quote(self.symbol)
        if new_px is None:
            return await self._roll_abort("no quote for next month")
        shift = new_px - st.roll_exit
        sig = Signal(side=side, symbol=self.symbol, entry_price=new_px,
                     stop_loss=self.s.round_price(st.stop + shift, down=st.sign > 0),
                     take_profit=self.s.round_price(st.target + shift),
                     reason=f"roll {self.symbol}: shift {shift:+.2f}", timeframe="4H",
                     strategy=self.s.name)
        if st.sign * (new_px - sig.stop_loss) <= 0:
            return await self._roll_abort("shifted stop already crossed")
        if st.sign * (sig.take_profit - new_px) <= 0:
            return await self._roll_abort("shifted target already reached")
        order = self.risk.approve(sig, await self.broker.account_equity(),
                                  await self._positions(), await self.broker.available_margin())
        if order is None:
            return await self._roll_abort("re-entry rejected by RiskEngine")
        order = Order(order.signal, min(order.contracts, st.contracts), order.stop_loss, order.take_profit)
        # Persist exactly what is about to be sent, so a crash/timeout can adopt it.
        self.state = replace(st, roll_sent=True, roll_stop=order.stop_loss,
                             roll_target=order.take_profit, roll_shift=shift,
                             roll_started=st.roll_started or _now_iso())
        save_state(self.path, self.state)
        fill = await self._place(order)
        if fill is None:
            await self.notify.on_error(f"{self.symbol}: roll re-entry not confirmed — will reconcile next tick")
            return "roll-entry-pending"
        await self.notify.on_fill(fill, strategy=self.s.name)
        prev = self.state
        self._open_from_fill(fill, order, carried_pnl=prev.carried_pnl)
        self.state.best = prev.best + shift
        self.state.entry_time = prev.entry_time
        save_state(self.path, self.state)
        return f"rolled(shift {shift:+.2f});"

    async def _resume_roll(self, qty: int) -> str:
        """After a crash/timeout mid-roll: adopt the re-entry, or retry it safely."""
        st = self.state
        if qty * st.sign > 0:
            if not st.roll_sent:
                await self.notify.on_error(f"{self.symbol}: mid-roll position without a recorded re-entry — not acting")
                return "roll-mismatch"
            px = await self.broker.last_fill_price(self.symbol) or st.roll_exit + st.roll_shift
            self.state = replace(st, rolling=False, roll_sent=False, contracts=abs(qty), entry=px,
                                 stop=st.roll_stop, target=st.roll_target,
                                 best=st.best + st.roll_shift)
            self._seed_tracker(px, abs(qty))
            await self.notify.on_error(f"{self.symbol}: adopted roll re-entry @ {px}; stop {st.roll_stop}")
            return "roll-adopted;"
        if qty != 0:
            await self.notify.on_error(f"{self.symbol}: mid-roll but broker qty {qty} has the wrong sign")
            return "roll-mismatch"
        if st.roll_sent:
            outcome = await self._cancel_entry()
            if outcome == "unknown":
                await self.notify.on_error(f"{self.symbol}: roll re-entry cancel not confirmed — retry next tick")
                return "roll-unresolved"
            pnl = await self._round_trip_pnl(st.roll_started)
            if pnl is not None or outcome == "filled":
                self.risk.record_pnl((pnl or 0.0) + st.carried_pnl)
                note = (f"leg P&L {pnl:+.2f} booked" if pnl is not None else
                        "leg P&L NOT visible in today's executions — book it manually from TWS")
                await self.notify.on_error(f"{self.symbol}: roll re-entry filled and closed before this tick — "
                                           f"flat; carried {st.carried_pnl:+.2f} booked; {note}")
                self.state = SwingState(last_bar_end=st.last_bar_end)
                self.s.reset()
                return "roll-filled-and-closed"
            self.state = replace(st, roll_sent=False)
        return await self._roll_reenter()

    async def _roll_abort(self, why: str) -> str:
        await self.notify.on_error(f"{self.symbol}: rolled out but {why} — flat")
        self.risk.record_pnl(self.state.carried_pnl)
        self.state = SwingState(last_bar_end=self.state.last_bar_end)
        self.s.reset()
        return f"roll-flat ({why})"

    # ── exits / helpers ──────────────────────────────────────────────────────

    def _leg_pnl(self, px: float) -> float:
        spec = CONTRACTS[self.symbol]
        st = self.state
        return st.sign * (px - st.entry) / spec.tick_size * spec.tick_value * st.contracts

    async def _record_exit(self, px: float) -> None:
        trade = self.tracker.on_close(self.symbol, px)
        if trade is None:  # tracker lost it; compute from persisted state
            trade = ClosedTrade(self.symbol, Side(self.state.side), self.state.contracts,
                                self.state.entry, px, self._leg_pnl(px), 0.0, self.s.name)
        # Kill switch sees the whole trade, including rolled legs.
        self.risk.record_pnl(trade.realized_pnl + self.state.carried_pnl)
        await self.notify.on_close(trade)
        self.state = SwingState(last_bar_end=self.state.last_bar_end)
        self.s.reset()

    async def _basis(self, held: bool) -> float | None:
        if self.signal_symbol != self.symbol:
            return await self.broker.cross_basis(self.symbol, self.signal_symbol, held=held)
        if not hasattr(self.broker, "basis"):
            return 0.0
        return await self.broker.basis(self.symbol, held=held)

    async def _positions(self) -> list:
        return [p for p in await self.broker.open_positions() if getattr(p, "position", 1) != 0]

    def _seed_tracker(self, px: float, n: int) -> None:
        if self.tracker.is_flat(self.symbol):
            self.tracker.on_fill(Fill(0, self.symbol, "BUY" if self.state.sign > 0 else "SELL",
                                      n, px, 0.0), strategy=self.s.name)
