'''
A mock portfolio management system (PMS) for the examples.

Everything it returns is synthetic sample data: the funds, managers, positions, trades and
prices are generated from fixed seeds, not taken from any real portfolio or market. The same
seeds give the same data in every process.
'''
import math
import numpy as np
import pandas as pd
import logging

from typing import List
from datetime import datetime, timedelta, date
import random
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except ImportError:
    ZoneInfo = None

log = logging.getLogger(__name__)

# -----------------------------
# CONFIGURATION
# -----------------------------
SEED_PRICES = {
    "AAPL": 180.0,
    "GOOG": 2800.0,
    "TSLA": 700.0,
    "MSFT": 320.0,
    "AMZN": 3500.0,
    "NVDA": 220.0,
}
SECURITIES = list(SEED_PRICES.keys())

START_DATE = "2025-01-01"
END_DATE = "2025-08-31"

FUNDS = ["AlphaFund", "BetaFund"]
MANAGERS = ["Smith", "Johnson"]
STRATEGIES = ["Equities", "TechGrowth"]
SUBSTRATEGIES = ["Momentum", "Value"]

DIRECTIONS = ["BUY", "SELL"]

class _PmsClient:
    def __init__(self):
        log.debug('Creating PmsClient')
        n_trades=150
        seed = 123

        self.initial_positions = _generate_default_positions(seed=seed)
        self.trades = _generate_trades(START_DATE, END_DATE, n_trades, positions=self.initial_positions.copy(), seed=seed)

    def get_positions(self, as_of: datetime) -> pd.DataFrame:
        """
        Returns positions as of a given datetime.
        - If as_of < START_DATE (SOD), returns initial positions.
        - Otherwise, applies trades up to as_of (inclusive).
        """
        start_dt = datetime.strptime(START_DATE, "%Y-%m-%d").replace(tzinfo=_tz_for_name())

        # if before trading start, return initial
        if as_of < start_dt:
            positions = self.initial_positions.copy()
        else:
            # start from initial
            positions = self.initial_positions.copy()
            # apply trades in order
            for trade in self.trades:
                trade_date = trade["time"]
                if trade_date > as_of:
                    break
                key = (trade["fund"], trade["manager"], trade["strategy"],
                       trade["substrategy"], trade["symbol"])
                if trade["direction"] == "BUY":
                    positions[key] += trade["qty"]
                else:
                    positions[key] -= trade["qty"]

        # build DataFrame
        df = pd.DataFrame([
            {
                "fund": fund,
                "manager": manager,
                "strategy": strategy,
                "substrategy": substrategy,
                "symbol": symbol,
                "quantity": qty
            }
            for (fund, manager, strategy, substrategy, symbol), qty in positions.items()
        ])
        df.set_index(["fund", "manager", "strategy", "substrategy", "symbol"], inplace=True)
        return df

    def get_trades(self) -> pd.DataFrame:
        """
        Returns a DataFrame of trades.
        """
        df = pd.DataFrame(self.trades)
        return df

    # TODO: the PNL here might be wrong - we should make it so each qty has its own cost basis so that partial sells are correctly accounted for
    def get_pnl(self, as_of: datetime) -> pd.DataFrame:
        """
        Returns a DataFrame with PnL per position grouping as of `as_of`.
        Columns:
            - quantity
            - market_value (unrealized)
            - cost_basis
            - unrealized_pnl
        """
        # Initialize tracking
        positions = self.initial_positions.copy()
        cost_basis = {k: positions[k] * SEED_PRICES[k[-1]] for k in positions}  # initial cost
        last_prices = SEED_PRICES.copy()
        realized_pnl = {k: 0.0 for k in positions}

        # Apply trades up to as_of
        for trade in self.trades:
            if trade["time"] > as_of:
                break
            key = (trade["fund"], trade["manager"], trade["strategy"],
                   trade["substrategy"], trade["symbol"])
            symbol = key[-1]
            qty = trade["qty"]
            price = trade["price"]

            # update last price
            last_prices[symbol] = price

            if trade["direction"] == "BUY":
                total_cost = cost_basis[key] + qty * price
                positions[key] += qty
                cost_basis[key] = total_cost
            else:  # SELL
                if positions[key] <= 0:
                    continue  # safeguard
                avg_cost = cost_basis[key] / positions[key]
                positions[key] -= qty
                cost_basis[key] -= avg_cost * qty
                realized_pnl[key] += (price - avg_cost) * qty

        # Compute mark-to-market / unrealized PnL
        data = []
        for k, qty in positions.items():
            symbol = k[-1]
            market_value = qty * last_prices[symbol]
            cost = cost_basis[k]
            unrealized = market_value - cost
            data.append({
                "fund": k[0],
                "manager": k[1],
                "strategy": k[2],
                "substrategy": k[3],
                "symbol": symbol,
                "quantity": qty,
                "market_value": market_value,
                "cost_basis": cost,
                "unrealized_pnl": unrealized,
                "realized_pnl": realized_pnl[k],
            })

        df = pd.DataFrame(data)
        df.set_index(["fund", "manager", "strategy", "substrategy", "symbol"], inplace=True)
        return df

# -----------------------------
# GENERATE DEFAULT POSITIONS
# -----------------------------
def _generate_default_positions(seed: int = 42, min_qty: int = 50, max_qty: int = 500):
    """
    Generate default starting positions for all groupings.
    """
    random.seed(seed)
    positions = {}
    for fund in FUNDS:
        for mgr in MANAGERS:
            for strat in STRATEGIES:
                for substrat in SUBSTRATEGIES:
                    for sym in SECURITIES:
                        positions[(fund, mgr, strat, substrat, sym)] = random.randint(min_qty, max_qty)
    return positions

# -----------------------------
# GENERATE TRADES
# -----------------------------
def _generate_trades(start_date: str, end_date: str, n_trades: int,
                    positions: dict, seed: int = 42, tz_name: str = "America/New_York"):
    """
    Generate trades within date range, updating positions along the way.
    """
    random.seed(seed)
    price_rng = np.random.default_rng(seed)  # its own stream, so the trades drawn from `random` stay the same
    last_prices = SEED_PRICES.copy()

    # get sorted business datetimes
    datetimes = generate_business_datetimes(
        start_date, end_date, n_trades, tz_name=tz_name, seed=seed
    )

    trades = []
    for trade_dt in datetimes:
        # Random grouping
        fund = random.choice(FUNDS)
        manager = random.choice(MANAGERS)
        strategy = random.choice(STRATEGIES)
        substrategy = random.choice(SUBSTRATEGIES)
        symbol = random.choice(SECURITIES)

        key = (fund, manager, strategy, substrategy, symbol)
        avail = positions.get(key, 0)

        # Decide direction
        if avail == 0:
            direction = "BUY"
        else:
            direction = random.choice(DIRECTIONS)

        # Generate quantity
        if direction == "SELL":
            qty = random.randint(1, positions[key])  # cannot exceed available
            positions[key] -= qty
        else:
            qty = random.randint(10, 300)
            positions[key] = avail + qty

        # Price
        prev_price = last_prices[symbol]
        price = _evolve_price(prev_price, price_rng, volatility=0.01)
        last_prices[symbol] = price

        trades.append({
            "time": trade_dt,
            "fund": fund,
            "manager": manager,
            "strategy": strategy,
            "substrategy": substrategy,
            "symbol": symbol,
            "direction": direction,
            "price": price,
            "qty": qty,
            "position_after_trade": positions[key]
        })

    return trades

def generate_business_datetimes(
    start_date: str,
    end_date: str,
    n: int,
    tz_name: str = "America/New_York",
    seed: int = 42
) -> List[datetime]:
    """
    Generate n random datetimes between start_date and end_date (inclusive).
    Only business days (Mon–Fri), and times between 9:00AM–4:00PM EST.
    Returned list is sorted chronologically.
    """

    random.seed(seed)
    tz = _tz_for_name(tz_name)

    # convert to date objects
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()

    if end_dt < start_dt:
        raise ValueError("end_date must be >= start_date")

    # build list of valid business days
    days = [
        start_dt + timedelta(days=i)
        for i in range((end_dt - start_dt).days + 1)
        if _is_business_day(start_dt + timedelta(days=i))
    ]
    if not days:
        raise ValueError("No business days in the given range")

    datetimes: List[datetime] = []
    seconds_in_trading_day = (16 - 9) * 3600  # 7 hours = 25,200 seconds

    for _ in range(n):
        d = random.choice(days)
        sec_offset = random.randint(0, seconds_in_trading_day - 1)
        hour = 9 + (sec_offset // 3600)
        minute = (sec_offset % 3600) // 60
        second = sec_offset % 60

        dt = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=tz)
        datetimes.append(dt)

    # sort chronologically
    datetimes.sort()
    return datetimes

def _tz_for_name(tz_name: str = "America/New_York"):
    """Safely get timezone object, fallback if zoneinfo missing."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            pass
    from datetime import timezone
    return timezone(timedelta(hours=-4))  # fallback EST/EDT offset

def _is_business_day(d: date) -> bool:
    """Return True if weekday is Mon–Fri."""
    return d.weekday() < 5

def _evolve_price(
    prev_price: float,
    rng: np.random.Generator,
    volatility: float = 0.02,  # ~2% daily-ish volatility
    drift: float = 0.0
) -> float:
    """
    Evolve a price using a log-normal random walk, drawing the shock from the seeded `rng`.
    Returns a new price close to prev_price.
    """
    # Normal shock
    shock = rng.normal(drift, volatility)
    # Log-return update
    new_price = prev_price * math.exp(shock)
    return round(new_price, 2)

_client = None

def instance() -> _PmsClient:
    global _client
    if _client is None:
        _client = _PmsClient()
    return _client
