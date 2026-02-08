"""
Portfolio State Module

Computes portfolio values, weights, and snapshots from holdings and prices.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PortfolioState:
    """
    Complete portfolio state snapshot.
    
    Attributes:
        holdings: Mapping of ticker to number of shares
        prices: Mapping of ticker to current price
        values: Mapping of ticker to market value (shares * price)
        weights: Mapping of ticker to portfolio weight (0-1)
        cash: Available cash balance
        total_value: Total portfolio value including cash
    """
    holdings: dict[str, float]
    prices: dict[str, float]
    values: dict[str, float]
    weights: dict[str, float]
    cash: float
    total_value: float
    
    def __str__(self) -> str:
        lines = [f"Portfolio Value: ${self.total_value:,.2f}"]
        lines.append(f"Cash: ${self.cash:,.2f}")
        lines.append("\nPositions:")
        for ticker in sorted(self.holdings.keys()):
            lines.append(
                f"  {ticker}: {self.holdings[ticker]:.4f} shares "
                f"@ ${self.prices[ticker]:.2f} = ${self.values[ticker]:,.2f} "
                f"({self.weights[ticker]*100:.2f}%)"
            )
        return "\n".join(lines)


def compute_values(holdings: dict[str, float], prices: dict[str, float]) -> dict[str, float]:
    """
    Calculate market values for each position.
    
    Args:
        holdings: Mapping of ticker to number of shares
        prices: Mapping of ticker to current price
        
    Returns:
        Mapping of ticker to market value
        
    Raises:
        ValueError: If a ticker in holdings has no price
    """
    values = {}
    for ticker, shares in holdings.items():
        if ticker not in prices:
            raise ValueError(f"No price available for ticker: {ticker}")
        values[ticker] = shares * prices[ticker]
    return values


def compute_weights(values: dict[str, float], cash: float = 0.0) -> dict[str, float]:
    """
    Calculate portfolio weights from market values.
    
    Args:
        values: Mapping of ticker to market value
        cash: Cash balance (default 0)
        
    Returns:
        Mapping of ticker to portfolio weight (0-1)
        
    Raises:
        ValueError: If total portfolio value is zero or negative
    """
    total_value = sum(values.values()) + cash
    
    if total_value <= 0:
        raise ValueError("Total portfolio value must be positive")
    
    weights = {}
    for ticker, value in values.items():
        weights[ticker] = value / total_value
    
    return weights


def portfolio_snapshot(
    holdings: dict[str, float],
    prices: dict[str, float],
    cash: float = 0.0
) -> PortfolioState:
    """
    Create a complete portfolio state snapshot.
    
    Args:
        holdings: Mapping of ticker to number of shares
        prices: Mapping of ticker to current price
        cash: Available cash balance (default 0)
        
    Returns:
        PortfolioState object with all computed values
    """
    values = compute_values(holdings, prices)
    total_value = sum(values.values()) + cash
    weights = compute_weights(values, cash)
    
    return PortfolioState(
        holdings=holdings.copy(),
        prices=prices.copy(),
        values=values,
        weights=weights,
        cash=cash,
        total_value=total_value
    )


def validate_holdings(holdings: dict[str, float]) -> None:
    """
    Validate holdings dictionary.
    
    Args:
        holdings: Mapping of ticker to number of shares
        
    Raises:
        ValueError: If any holdings are negative
    """
    for ticker, shares in holdings.items():
        if shares < 0:
            raise ValueError(f"Holdings cannot be negative: {ticker} = {shares}")


def allocate_initial_holdings(
    cash: float,
    targets: dict[str, float],
    prices: dict[str, float],
    fractional: bool = True
) -> dict[str, float]:
    """
    Allocate initial holdings from cash based on target weights.
    
    Args:
        cash: Starting cash amount
        targets: Target weight for each ticker (must sum to 1)
        prices: Current price for each ticker
        fractional: Allow fractional shares (default True)
        
    Returns:
        Mapping of ticker to number of shares
    """
    holdings = {}
    
    for ticker, target_weight in targets.items():
        if ticker not in prices:
            raise ValueError(f"No price available for ticker: {ticker}")
        
        target_value = cash * target_weight
        shares = target_value / prices[ticker]
        
        if not fractional:
            shares = int(shares)
        
        holdings[ticker] = shares
    
    return holdings
