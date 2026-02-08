"""
Constraints Module

Applies trading constraints to raw trade lists.
Supports min trade size, max trades, no shorting, and share rounding.
"""

from dataclasses import dataclass
from typing import Optional
import math


@dataclass
class ConstraintConfig:
    """
    Configuration for trade constraints.
    
    Attributes:
        min_trade_notional: Minimum trade size in dollars (skip smaller)
        max_trades: Maximum number of trades per rebalance
        fractional_shares: Whether fractional shares are allowed
        transaction_cost_bps: Transaction cost in basis points
    """
    min_trade_notional: float = 25.0
    max_trades: int = 5
    fractional_shares: bool = True
    transaction_cost_bps: float = 10.0


def apply_constraints(
    trades: list,
    holdings: dict[str, float],
    prices: dict[str, float],
    config: ConstraintConfig
) -> list:
    """
    Apply all constraints to a list of trades.
    
    Constraint order:
    1. No shorting (cap sells at holdings)
    2. Min trade filter (skip tiny trades)
    3. Round shares (if fractional not allowed)
    4. Max trades (keep largest by notional)
    
    Args:
        trades: Raw list of Trade objects
        holdings: Current holdings for no-shorting check
        prices: Current prices for recalculating notionals
        config: Constraint configuration
        
    Returns:
        Filtered and adjusted list of Trade objects
    """
    from .trades import Trade  # Import here to avoid circular
    
    result = trades.copy() if trades else []
    
    # 1. Apply no shorting
    result = apply_no_shorting(result, holdings, prices)
    
    # 2. Apply min trade filter
    result = apply_min_trade_filter(result, config.min_trade_notional)
    
    # 3. Round shares if needed
    if not config.fractional_shares:
        result = round_shares(result, prices)
    
    # 4. Apply max trades
    result = apply_max_trades(result, config.max_trades)
    
    return result


def apply_min_trade_filter(trades: list, min_notional: float) -> list:
    """
    Filter out trades below minimum notional size.
    
    Args:
        trades: List of Trade objects
        min_notional: Minimum trade size in dollars
        
    Returns:
        Filtered list with small trades removed
    """
    return [t for t in trades if t.notional >= min_notional]


def apply_max_trades(trades: list, max_count: int) -> list:
    """
    Keep only the largest trades up to max_count.
    
    Prioritizes trades by absolute notional value.
    
    Args:
        trades: List of Trade objects
        max_count: Maximum number of trades to keep
        
    Returns:
        Filtered list with at most max_count trades
    """
    if len(trades) <= max_count:
        return trades
    
    # Sort by notional descending, keep top N
    sorted_trades = sorted(trades, key=lambda t: t.notional, reverse=True)
    return sorted_trades[:max_count]


def apply_no_shorting(
    trades: list,
    holdings: dict[str, float],
    prices: dict[str, float]
) -> list:
    """
    Cap sell orders at current holdings (no shorting).
    
    Args:
        trades: List of Trade objects
        holdings: Current holdings per ticker
        prices: Current prices per ticker
        
    Returns:
        Adjusted list with sells capped at holdings
    """
    from .trades import Trade
    
    result = []
    
    for trade in trades:
        if trade.action == 'SELL':
            current_shares = holdings.get(trade.ticker, 0)
            
            if current_shares <= 0:
                # Can't sell what we don't have
                continue
            
            if trade.shares > current_shares:
                # Cap at current holdings
                capped_shares = current_shares
                price = prices.get(trade.ticker, trade.notional / trade.shares)
                capped_notional = capped_shares * price
                
                result.append(Trade(
                    ticker=trade.ticker,
                    action='SELL',
                    notional=capped_notional,
                    shares=capped_shares
                ))
            else:
                result.append(trade)
        else:
            # BUY trades pass through
            result.append(trade)
    
    return result


def round_shares(trades: list, prices: dict[str, float]) -> list:
    """
    Round share counts to whole numbers.
    
    Recalculates notional based on rounded shares.
    
    Args:
        trades: List of Trade objects
        prices: Current prices per ticker
        
    Returns:
        List with rounded share counts
    """
    from .trades import Trade
    
    result = []
    
    for trade in trades:
        rounded_shares = math.floor(trade.shares)  # Always round down
        
        if rounded_shares > 0:
            price = prices.get(trade.ticker, trade.notional / trade.shares)
            new_notional = rounded_shares * price
            
            result.append(Trade(
                ticker=trade.ticker,
                action=trade.action,
                notional=new_notional,
                shares=float(rounded_shares)
            ))
    
    return result


def check_cash_neutrality(
    trades: list, 
    tolerance: float = 1.0,
    total_value: float = None
) -> tuple[bool, float]:
    """
    Check if trades are approximately cash neutral.
    
    Whole-share rounding will always leave some residual cash.
    This is expected behavior, not an error.
    
    Args:
        trades: List of Trade objects
        tolerance: Acceptable imbalance in dollars (absolute), 
                   OR as fraction of total_value if total_value provided
        total_value: If provided, tolerance is interpreted as percentage.
                     E.g., tolerance=0.01, total_value=10000 means $100 allowed
        
    Returns:
        Tuple of (is_neutral, imbalance_dollars)
    """
    total_buy = sum(t.notional for t in trades if t.action == 'BUY')
    total_sell = sum(t.notional for t in trades if t.action == 'SELL')
    imbalance = abs(total_buy - total_sell)
    
    if total_value is not None:
        # Relative tolerance (e.g., 1% of portfolio)
        allowed_imbalance = tolerance * total_value
    else:
        # Absolute tolerance
        allowed_imbalance = tolerance
    
    return imbalance <= allowed_imbalance, imbalance


def calculate_remaining_drift(
    after_weights: dict[str, float],
    target_weights: dict[str, float]
) -> dict[str, float]:
    """
    Calculate remaining drift after applying constrained trades.
    
    Useful for showing that constraints may leave some drift.
    
    Args:
        after_weights: Weights after trades
        target_weights: Target weights
        
    Returns:
        Remaining drift per ticker
    """
    drift = {}
    all_tickers = set(after_weights.keys()) | set(target_weights.keys())
    
    for ticker in all_tickers:
        after = after_weights.get(ticker, 0)
        target = target_weights.get(ticker, 0)
        drift[ticker] = after - target
    
    return drift
