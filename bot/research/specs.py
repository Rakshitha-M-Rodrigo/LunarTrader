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
    # Added 2026-11-29 for the small-account universe study. Contract sizes are the
    # CME standard; fee_side values are conservative estimates (IBKR tiered + exchange),
    # not quotes — verify in IBKR before going live.
    "NG":  Spec("NG",  0.001, 10000., 2.40, 1, "09:00", "14:25"),
    "MCL": Spec("MCL", 0.01, 100.0,  0.85, 1, "09:00", "14:25"),
    "SI":  Spec("SI",  0.005, 5000., 2.40, 1, "08:25", "13:20"),
    "SIL": Spec("SIL", 0.005, 1000., 0.95, 1, "08:25", "13:20"),
    "HG":  Spec("HG",  0.0005, 25000., 2.40, 1, "08:10", "13:00"),
    "MHG": Spec("MHG", 0.0005, 2500., 0.85, 1, "08:10", "13:00"),
    "PL":  Spec("PL",  0.10, 50.0,   2.40, 1, "08:20", "13:05"),
    "6E":  Spec("6E",  0.00005, 125000., 2.20, 1, "08:20", "14:55"),
    "M6E": Spec("M6E", 0.0001, 12500.,  0.55, 1, "08:20", "14:55"),
    "6A":  Spec("6A",  0.00005, 100000., 2.20, 1, "08:20", "14:55"),
    "M6A": Spec("M6A", 0.0001, 10000.,  0.55, 1, "08:20", "14:55"),
    "6B":  Spec("6B",  0.0001, 62500.,  2.20, 1, "08:20", "14:55"),
    "M6B": Spec("M6B", 0.0001, 6250.,   0.55, 1, "08:20", "14:55"),
    "6J":  Spec("6J",  0.0000005, 12500000., 2.20, 1, "08:20", "14:55"),
    "MJY": Spec("MJY", 0.000001, 1250000., 0.55, 1, "08:20", "14:55"),
    "6C":  Spec("6C",  0.00005, 100000., 2.20, 1, "08:20", "14:55"),
    "MCD": Spec("MCD", 0.0001, 10000.,  0.55, 1, "08:20", "14:55"),
    "BTC": Spec("BTC", 5.0, 5.0,     7.00, 1, "09:30", "15:55"),
    "MBT": Spec("MBT", 5.0, 0.1,     2.50, 1, "09:30", "15:55"),
    "ZN":  Spec("ZN",  0.015625, 1000., 1.60, 1, "08:20", "14:55"),
    "ZB":  Spec("ZB",  0.03125, 1000.,  1.70, 1, "08:20", "14:55"),
    "ZC":  Spec("ZC",  0.25, 50.0,   2.40, 1, "09:30", "14:15"),
    "ZS":  Spec("ZS",  0.25, 50.0,   2.40, 1, "09:30", "14:15"),
    "ZW":  Spec("ZW",  0.25, 50.0,   2.40, 1, "09:30", "14:15"),
    # Sizes/ticks below verified against Databento GLBX definitions (2026-11-20).
    "6S":  Spec("6S",  0.00005, 125000., 2.20, 1, "08:20", "14:55"),
    "6N":  Spec("6N",  0.00005, 100000., 2.20, 1, "08:20", "14:55"),
    "6M":  Spec("6M",  0.00001, 500000., 2.20, 1, "08:20", "14:55"),
    "ETH": Spec("ETH", 0.50, 50.0,   7.00, 1, "09:30", "15:55"),
    "MET": Spec("MET", 0.50, 0.1,    1.00, 1, "09:30", "15:55"),
    "SOL": Spec("SOL", 0.05, 500.0,  5.00, 1, "09:30", "15:55"),
    "MSL": Spec("MSL", 0.05, 25.0,   1.00, 1, "09:30", "15:55"),
    "XRP": Spec("XRP", 0.0005, 50000., 5.00, 1, "09:30", "15:55"),
    # Also verified against Databento definitions (2026-11-20); point_value = size x price unit.
    "ZT":  Spec("ZT",  0.00390625, 2000., 1.60, 1, "08:20", "14:55"),
    "ZF":  Spec("ZF",  0.0078125, 1000.,  1.60, 1, "08:20", "14:55"),
    "SR3": Spec("SR3", 0.0025, 2500.,  1.60, 1, "08:20", "14:55"),
    "HO":  Spec("HO",  0.0001, 42000., 2.40, 1, "09:00", "14:25"),
    "MHO": Spec("MHO", 0.0001, 4200.,  0.85, 1, "09:00", "14:25"),
    "RB":  Spec("RB",  0.0001, 42000., 2.40, 1, "09:00", "14:25"),
    "MRB": Spec("MRB", 0.0001, 4200.,  0.85, 1, "09:00", "14:25"),
    "QG":  Spec("QG",  0.005, 2500.,   1.20, 1, "09:00", "14:25"),
    "QM":  Spec("QM",  0.025, 500.,    1.20, 1, "09:00", "14:25"),
    "PA":  Spec("PA",  0.50, 100.0,  2.40, 1, "08:30", "13:00"),
    "HE":  Spec("HE",  0.025, 400.0, 2.40, 1, "09:30", "14:00"),   # cents/lb x 40,000 lb
    "LE":  Spec("LE",  0.025, 400.0, 2.40, 1, "09:30", "14:00"),
    "GF":  Spec("GF",  0.025, 500.0, 2.40, 1, "09:30", "14:00"),
    "NKD": Spec("NKD", 5.0, 5.0,     2.20, 1, "09:30", "15:55"),
    "MNK": Spec("MNK", 5.0, 0.5,     0.62, 1, "09:30", "15:55"),
    "ZL":  Spec("ZL",  0.01, 600.0,  2.40, 1, "09:30", "14:15"),   # cents/lb x 60,000 lb
    "MZL": Spec("MZL", 0.02, 60.0,   0.85, 1, "09:30", "14:15"),
    "ZM":  Spec("ZM",  0.10, 100.0,  2.40, 1, "09:30", "14:15"),
    "MZM": Spec("MZM", 0.20, 10.0,   0.85, 1, "09:30", "14:15"),
    "KE":  Spec("KE",  0.25, 50.0,   2.40, 1, "09:30", "14:15"),
    "ZO":  Spec("ZO",  0.25, 50.0,   2.40, 1, "09:30", "14:15"),
    "MZC": Spec("MZC", 0.50, 5.0,    0.85, 1, "09:30", "14:15"),
    "MZS": Spec("MZS", 0.50, 5.0,    0.85, 1, "09:30", "14:15"),
    "MZW": Spec("MZW", 0.50, 5.0,    0.85, 1, "09:30", "14:15"),
    # 6L (BRL): CME standard 100,000 BRL, tick 0.00005 — NOT definition-verified.
    "6L":  Spec("6L",  0.00005, 100000., 2.20, 1, "08:20", "14:55"),
    "MNQ": Spec("MNQ", 0.25, 2.0,    0.62, 1, "09:30", "15:55"),
    "M2K": Spec("M2K", 0.10, 5.0,    0.62, 1, "09:30", "15:55"),
    "MYM": Spec("MYM", 1.00, 0.5,    0.62, 1, "09:30", "15:55"),
    # US stocks/ETFs: per share; fee_side = IBKR fixed $0.005/share (the $1/order
    # minimum is applied in account simulations, not here).
    **{t: Spec(t, 0.01, 1.0, 0.005, 1, "09:30", "15:55")
       for t in ("GLD", "IAU", "SLV", "QQQ", "SPY", "AAPL", "NVDA", "MSFT", "TSLA", "AMZN")},
}

FILE_SYMBOL = {
    "GC": "GC.v.0", "MGC": "MGC.v.0", "1OZ": "1OZ.c.0", "ES": "ES.v.0",
    "MES": "MES.v.0", "NQ": "NQ.v.0", "YM": "YM.v.0", "RTY": "RTY.v.0", "CL": "CL.v.0",
}
