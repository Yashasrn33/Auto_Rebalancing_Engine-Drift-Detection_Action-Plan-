"""
Trade Planner Module

Generates actionable trade plans to rebalance portfolio to target allocation.
Supports full rebalance-to-target with configurable constraints.
"""

from dataclasses import dataclass, field
from typing import Optional

from .portfolio import PortfolioState
from .constraints import ConstraintConfig, apply_constraints


@dataclass
class Trade:
    """
    A single trade action.
    
    Attributes:
        ticker: Asset ticker symbol
        action: 'BUY' or 'SELL'
        notional: Trade amount in dollars
        shares: Number of shares to trade
    """
    ticker: str
    action: str  # 'BUY' or 'SELL'
    notional: float
    shares: float
    
    def __str__(self) -> str:
        sign = '+' if self.action == 'BUY' else '-'
        return f"{self.action} {self.ticker}: {self.shares:.4f} shares (${self.notional:,.2f})"


@dataclass
class TradePlan:
    """
    Complete trade plan with before/after analysis.
    
    Attributes:
        trades: List of trade actions
        before_weights: Portfolio weights before rebalancing
        after_weights: Expected weights after rebalancing
        turnover: Total traded value / portfolio value
        estimated_cost: Estimated transaction costs
        total_buy: Total buy notional
        total_sell: Total sell notional
    """
    trades: list[Trade]
    before_weights: dict[str, float]
    after_weights: dict[str, float]
    turnover: float
    estimated_cost: float
    total_buy: float = 0.0
    total_sell: float = 0.0
    
    @property
    def num_trades(self) -> int:
        return len(self.trades)
    
    @property
    def is_cash_neutral(self) -> bool:
        """Check if buys approximately equal sells."""
        return abs(self.total_buy - self.total_sell) < 1.0  # $1 tolerance
    
    def __str__(self) -> str:
        lines = [f"Trade Plan ({self.num_trades} trades)"]
        lines.append(f"Turnover: {self.turnover*100:.2f}%")
        lines.append(f"Est. Cost: ${self.estimated_cost:.2f}")
        lines.append("")
        for trade in self.trades:
            lines.append(f"  {trade}")
        return "\n".join(lines)
    
    def to_dict_list(self) -> list[dict]:
        """Convert trades to list of dictionaries for export."""
        return [
            {
                'ticker': t.ticker,
                'action': t.action,
                'shares': t.shares,
                'notional': t.notional
            }
            for t in self.trades
        ]


def generate_trade_plan(
    state: PortfolioState,
    target_weights: dict[str, float],
    constraints: Optional[ConstraintConfig] = None,
    cost_bps: float = 10.0,
    destination: str = 'target',
    band: float = 0.05
) -> TradePlan:
    """
    Generate a trade plan to rebalance portfolio.
    
    Args:
        state: Current portfolio state
        target_weights: Target allocation weights (should sum to 1)
        constraints: Optional constraint configuration
        cost_bps: Transaction cost in basis points (default 10)
        destination: Rebalancing destination:
            - 'target': Full snap-back to exact target weights
            - 'band': Trade only enough to return inside the band (lower turnover)
        band: Drift band for 'band' destination (default 0.05 = 5%)
        
    Returns:
        TradePlan with trades and analysis
    """
    if constraints is None:
        constraints = ConstraintConfig()
    
    total_value = state.total_value
    before_weights = state.weights.copy()
    
    # Calculate raw trades based on destination
    raw_trades = []
    
    # Include all tickers from current holdings and targets
    all_tickers = set(state.holdings.keys()) | set(target_weights.keys())
    
    for ticker in all_tickers:
        current_value = state.values.get(ticker, 0.0)
        current_weight = state.weights.get(ticker, 0.0)
        target_weight = target_weights.get(ticker, 0.0)
        drift = current_weight - target_weight
        
        if destination == 'target':
            # Full snap-back: trade to exact target
            target_value = target_weight * total_value
            trade_notional = target_value - current_value
        else:  # destination == 'band'
            # Minimal trade: only bring back inside the band
            if abs(drift) <= band:
                # Already inside band, no trade needed
                trade_notional = 0
            elif drift > band:
                # Overweight: sell just enough to hit band edge
                # New weight should be target + band
                new_weight = target_weight + band
                new_value = new_weight * total_value
                trade_notional = new_value - current_value  # Will be negative (sell)
            else:  # drift < -band
                # Underweight: buy just enough to hit band edge
                # New weight should be target - band
                new_weight = target_weight - band
                new_value = new_weight * total_value
                trade_notional = new_value - current_value  # Will be positive (buy)
        
        if abs(trade_notional) > 0.01:  # Skip negligible trades
            price = state.prices.get(ticker, 0.0)
            if price <= 0:
                continue  # Can't trade without price
                
            shares = abs(trade_notional) / price
            action = 'BUY' if trade_notional > 0 else 'SELL'
            
            raw_trades.append(Trade(
                ticker=ticker,
                action=action,
                notional=abs(trade_notional),
                shares=shares
            ))
    
    # Apply constraints
    trades = apply_constraints(raw_trades, state.holdings, state.prices, constraints)
    
    # Calculate after-weights based on actual trades
    after_values = state.values.copy()
    for trade in trades:
        delta = trade.notional if trade.action == 'BUY' else -trade.notional
        after_values[trade.ticker] = after_values.get(trade.ticker, 0) + delta
    
    # Compute after weights
    after_total = sum(after_values.values()) + state.cash
    after_weights = {t: v / after_total for t, v in after_values.items() if v > 0}
    
    # Calculate metrics
    total_traded = sum(t.notional for t in trades)
    turnover = total_traded / total_value if total_value > 0 else 0
    estimated_cost = total_traded * (cost_bps / 10000)
    
    total_buy = sum(t.notional for t in trades if t.action == 'BUY')
    total_sell = sum(t.notional for t in trades if t.action == 'SELL')
    
    return TradePlan(
        trades=trades,
        before_weights=before_weights,
        after_weights=after_weights,
        turnover=turnover,
        estimated_cost=estimated_cost,
        total_buy=total_buy,
        total_sell=total_sell
    )


def compute_turnover(trades: list[Trade], total_value: float) -> float:
    """
    Calculate portfolio turnover from trades.
    
    Turnover = sum(|trade_notional|) / portfolio_value
    
    Args:
        trades: List of trades
        total_value: Total portfolio value
        
    Returns:
        Turnover as a decimal (e.g., 0.05 for 5%)
    """
    if total_value <= 0:
        return 0.0
    
    total_traded = sum(t.notional for t in trades)
    return total_traded / total_value


def format_trade_summary(plan: TradePlan) -> str:
    """
    Create a formatted summary of the trade plan.
    
    Args:
        plan: Trade plan to summarize
        
    Returns:
        Multi-line formatted string
    """
    lines = ["=" * 50]
    lines.append("TRADE PLAN SUMMARY")
    lines.append("=" * 50)
    lines.append("")
    
    if not plan.trades:
        lines.append("No trades required.")
        return "\n".join(lines)
    
    lines.append(f"Number of Trades: {plan.num_trades}")
    lines.append(f"Total Buy:  ${plan.total_buy:,.2f}")
    lines.append(f"Total Sell: ${plan.total_sell:,.2f}")
    lines.append(f"Turnover:   {plan.turnover*100:.2f}%")
    lines.append(f"Est. Cost:  ${plan.estimated_cost:.2f}")
    lines.append("")
    
    # Trades table
    lines.append("-" * 50)
    lines.append(f"{'Ticker':<8} {'Action':<6} {'Shares':>12} {'Notional':>14}")
    lines.append("-" * 50)
    
    for trade in sorted(plan.trades, key=lambda t: -t.notional):
        lines.append(
            f"{trade.ticker:<8} {trade.action:<6} "
            f"{trade.shares:>12.4f} ${trade.notional:>13,.2f}"
        )
    
    lines.append("-" * 50)
    lines.append("")
    
    # Before/After weights
    lines.append("WEIGHT CHANGES:")
    lines.append(f"{'Ticker':<8} {'Before':>10} {'After':>10} {'Change':>10}")
    lines.append("-" * 40)
    
    all_tickers = set(plan.before_weights.keys()) | set(plan.after_weights.keys())
    for ticker in sorted(all_tickers):
        before = plan.before_weights.get(ticker, 0) * 100
        after = plan.after_weights.get(ticker, 0) * 100
        change = after - before
        lines.append(f"{ticker:<8} {before:>9.2f}% {after:>9.2f}% {change:>+9.2f}%")
    
    lines.append("=" * 50)
    
    return "\n".join(lines)
