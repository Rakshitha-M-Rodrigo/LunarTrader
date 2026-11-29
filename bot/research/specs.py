"""Contract specs and cost assumptions for research backtests.

Costs are per contract per side: commission + exchange/NFA fees (IBKR tiered,
rounded up), plus slippage in ticks on every market/stop fill.

Example:
    spec = SPECS["MGC"]
    dollars = points * spec.point_value
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    """Futures contract research spec.

    Args:
        root: Contract root (file prefix in the Databento folder).
        tick: Minimum price increment in points.
        point_value: USD per 1.0 point per contract.
        fee_side: USD commission + fees per contract per side.
        slip_ticks: Ticks of slippage per fill (entry and exit).
        rth_open: Session open used for ORB, "HH:MM" ET.
        rth_close: Intraday flatten time, "HH:MM" ET.
    """

    root: str
    tick: float
    point_value: float
    fee_side: float
    slip_ticks: float
    rth_open: str
    rth_close: str

    @property
    def round_trip_cost_points(self) -> float:
        """Total round-trip friction expressed in price points."""
        return 2 * self.slip_ticks * self.tick + 2 * self.fee_side / self.point_value


SPECS: dict[str, Spec] = {
    "GC":  Spec("GC",  0.10, 100.0, 2.40, 1, "08:20", "13:25"),
    "MGC": Spec("MGC", 0.10, 10.0,  0.95, 1, "08:20", "13:25"),
    "1OZ": Spec("1OZ", 0.25, 1.0,   0.60, 1, "08:20", "13:25"),
    "ES":  Spec("ES",  0.25, 50.0,  2.20, 1, "09:30", "15:55"),
    "MES": Spec("MES", 0.25, 5.0,   0.62, 1, "09:30", "15:55"),
    "NQ":  Spec("NQ",  0.25, 20.0,  2.20, 1, "09:30", "15:55"),
    "YM":  Spec("YM",  1.00, 5.0,   2.20, 1, "09:30", "15:55"),
    "RTY": Spec("RTY", 0.10, 50.0,  2.20, 1, "09:30", "15:55"),
    "CL":  Spec("CL",  0.01, 1000., 2.40, 1, "09:00", "14:25"),
    "MNG": Spec("MNG", 0.001, 1000., 0.85, 1, "09:00", "14:25"),
}

FILE_SYMBOL = {
    "GC": "GC.v.0", "MGC": "MGC.v.0", "1OZ": "1OZ.c.0", "ES": "ES.v.0",
    "MES": "MES.v.0", "NQ": "NQ.v.0", "YM": "YM.v.0", "RTY": "RTY.v.0", "CL": "CL.v.0",
}
