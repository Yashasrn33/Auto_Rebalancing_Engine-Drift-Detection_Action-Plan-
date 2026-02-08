"""
Backtest Module

Simulates portfolio rebalancing over historical data.
Tracks drift, turnover, costs, and other key metrics.

Trade Timing: Trades are executed at NEXT-DAY CLOSE after trigger.
This avoids look-ahead bias when using daily data.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Literal
import pandas as pd

# Support both package imports and direct execution
try:
    from engine.portfolio import PortfolioState, portfolio_snapshot, allocate_initial_holdings
    from engine.policy import PolicyConfig, check_rebalance, compute_drift
    from engine.trades import TradePlan, generate_trade_plan
    from engine.constraints import ConstraintConfig
except ImportError:
    from ..engine.portfolio import PortfolioState, portfolio_snapshot, allocate_initial_holdings
    from ..engine.policy import PolicyConfig, check_rebalance, compute_drift
    from ..engine.trades import TradePlan, generate_trade_plan
    from ..engine.constraints import ConstraintConfig


@dataclass
class BacktestMetrics:
    """
    Summary metrics from a backtest run.
    
    Attributes:
        total_rebalances: Number of rebalance events
        total_turnover: Sum of all turnover across rebalances
        total_cost: Cumulative transaction costs
        avg_absolute_drift: Average of max absolute drift per period (legacy)
        max_drift: Largest drift observed during backtest (legacy)
        avg_l1_drift: Mean of sum_i(|drift_i|) across all periods
        max_abs_drift: max_{t,i}(|drift_{t,i}|) - largest single-asset drift
        ending_value: Final portfolio value
        starting_value: Initial portfolio value
        total_return: (ending - starting) / starting
    """
    total_rebalances: int
    total_turnover: float
    total_cost: float
    avg_absolute_drift: float  # Legacy: avg of max drift per day
    max_drift: float  # Legacy: max of max drift per day
    avg_l1_drift: float  # Mean of L1 norm (sum of |drift|) per day
    max_abs_drift: float  # Max single-asset drift observed
    ending_value: float
    starting_value: float
    total_return: float


@dataclass 
class RebalanceEvent:
    """
    Record of a single rebalance event.
    
    Attributes:
        trigger_date: Date rebalance was triggered
        execution_date: Date trades were executed (next trading day)
        reason: Why rebalance was triggered
        trades: Number of trades executed
        turnover: Turnover for this event
        cost: Transaction cost for this event
        max_drift_before: Max drift before rebalance
    """
    trigger_date: datetime
    execution_date: datetime
    reason: str
    trades: int
    turnover: float
    cost: float
    max_drift_before: float
    
    # Legacy alias for backwards compatibility
    @property
    def date(self):
        return self.trigger_date


@dataclass
class BacktestResult:
    """
    Complete results from a backtest run.
    
    Attributes:
        dates: List of dates in the backtest
        portfolio_values: Portfolio value on each date
        weights_history: Portfolio weights on each date
        drift_history: Drift values on each date
        rebalance_events: List of rebalance events
        metrics: Summary metrics
    """
    dates: list
    portfolio_values: list[float]
    weights_history: list[dict]
    drift_history: list[dict]
    rebalance_events: list[RebalanceEvent]
    metrics: BacktestMetrics
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a pandas DataFrame."""
        data = {
            'date': self.dates,
            'portfolio_value': self.portfolio_values,
        }
        
        # Add weights columns
        if self.weights_history:
            tickers = list(self.weights_history[0].keys())
            for ticker in tickers:
                data[f'weight_{ticker}'] = [w.get(ticker, 0) for w in self.weights_history]
                data[f'drift_{ticker}'] = [d.get(ticker, 0) for d in self.drift_history]
        
        return pd.DataFrame(data)


def run_backtest(
    prices: pd.DataFrame,
    target_weights: dict[str, float],
    policy_config: PolicyConfig,
    constraint_config: ConstraintConfig,
    initial_cash: float = 100000.0,
    initial_holdings: Optional[dict[str, float]] = None,
    trade_timing: Literal['same_day', 'next_day'] = 'next_day'
) -> BacktestResult:
    """
    Run a full backtest simulation.
    
    Trade Timing:
        - 'next_day' (recommended): Trigger evaluated at day T close, 
          trades executed at day T+1 close. Avoids look-ahead bias.
        - 'same_day': Trades executed immediately (less realistic).
    
    Args:
        prices: DataFrame with dates as index and tickers as columns
        target_weights: Target allocation weights
        policy_config: Rebalancing policy configuration
        constraint_config: Trade constraint configuration
        initial_cash: Starting cash if no initial_holdings provided
        initial_holdings: Optional starting holdings (overrides initial_cash allocation)
        trade_timing: When to execute trades after trigger
        
    Returns:
        BacktestResult with full history and metrics
    """
    dates = []
    portfolio_values = []
    weights_history = []
    drift_history = []
    rebalance_events = []
    
    # Track running totals
    total_turnover = 0.0
    total_cost = 0.0
    
    # For drift metrics
    all_max_drifts = []  # max(|drift_i|) per day
    all_l1_drifts = []   # sum(|drift_i|) per day
    all_abs_drifts = []  # All individual |drift| values
    
    # Pending trade to execute next day
    pending_trade: Optional[dict] = None
    
    # Initialize holdings
    first_date = prices.index[0]
    first_prices = prices.iloc[0].to_dict()
    
    if initial_holdings is None:
        holdings = allocate_initial_holdings(
            initial_cash, 
            target_weights, 
            first_prices,
            fractional=constraint_config.fractional_shares
        )
        cash = 0.0  # All cash allocated
    else:
        holdings = initial_holdings.copy()
        cash = 0.0
    
    starting_value = sum(holdings[t] * first_prices[t] for t in holdings) + cash
    
    # Run simulation
    for i, date in enumerate(prices.index):
        current_prices = prices.loc[date].to_dict()
        
        # Compute current state
        try:
            state = portfolio_snapshot(holdings, current_prices, cash)
        except Exception:
            # Skip dates with missing prices
            continue
        
        # Execute pending trade from previous day (next_day timing)
        if pending_trade is not None and trade_timing == 'next_day':
            # Re-generate trade plan with today's prices for accurate execution
            plan = generate_trade_plan(
                state,
                target_weights,
                constraint_config,
                cost_bps=constraint_config.transaction_cost_bps,
                destination=policy_config.rebalance_destination,
                band=policy_config.band_absolute
            )
            
            # Apply trades to holdings
            for trade in plan.trades:
                if trade.action == 'BUY':
                    holdings[trade.ticker] = holdings.get(trade.ticker, 0) + trade.shares
                else:  # SELL
                    holdings[trade.ticker] = holdings.get(trade.ticker, 0) - trade.shares
            
            # Update state after trades
            state = portfolio_snapshot(holdings, current_prices, cash)
            
            # Track costs
            total_turnover += plan.turnover
            total_cost += plan.estimated_cost
            
            # Record event with both dates
            rebalance_events.append(RebalanceEvent(
                trigger_date=pending_trade['trigger_date'],
                execution_date=date,
                reason=pending_trade['reason'],
                trades=plan.num_trades,
                turnover=plan.turnover,
                cost=plan.estimated_cost,
                max_drift_before=pending_trade['max_drift']
            ))
            
            pending_trade = None
        
        # Record state
        dates.append(date)
        portfolio_values.append(state.total_value)
        weights_history.append(state.weights.copy())
        
        # Compute drift
        drift = compute_drift(state.weights, target_weights)
        drift_history.append(drift.copy())
        
        # Compute drift metrics
        abs_drifts = [abs(d) for d in drift.values()]
        max_drift = max(abs_drifts) if abs_drifts else 0
        l1_drift = sum(abs_drifts)
        
        all_max_drifts.append(max_drift)
        all_l1_drifts.append(l1_drift)
        all_abs_drifts.extend(abs_drifts)
        
        # Check if rebalance is triggered
        decision = check_rebalance(
            state,
            target_weights,
            policy_config,
            date=date.to_pydatetime() if hasattr(date, 'to_pydatetime') else date
        )
        
        if decision.should_rebalance:
            if trade_timing == 'next_day':
                # Queue trade for next day
                pending_trade = {
                    'trigger_date': date,
                    'reason': decision.reason,
                    'max_drift': decision.max_drift
                }
            else:
                # Execute immediately (same_day)
                plan = generate_trade_plan(
                    state,
                    target_weights,
                    constraint_config,
                    cost_bps=constraint_config.transaction_cost_bps,
                    destination=policy_config.rebalance_destination,
                    band=policy_config.band_absolute
                )
                
                # Apply trades to holdings
                for trade in plan.trades:
                    if trade.action == 'BUY':
                        holdings[trade.ticker] = holdings.get(trade.ticker, 0) + trade.shares
                    else:  # SELL
                        holdings[trade.ticker] = holdings.get(trade.ticker, 0) - trade.shares
                
                # Track costs
                total_turnover += plan.turnover
                total_cost += plan.estimated_cost
                
                # Record event
                rebalance_events.append(RebalanceEvent(
                    trigger_date=date,
                    execution_date=date,
                    reason=decision.reason,
                    trades=plan.num_trades,
                    turnover=plan.turnover,
                    cost=plan.estimated_cost,
                    max_drift_before=decision.max_drift
                ))
    
    # Compute final metrics
    ending_value = portfolio_values[-1] if portfolio_values else 0
    total_return = (ending_value - starting_value) / starting_value if starting_value > 0 else 0
    
    # Compute precise drift metrics
    avg_max_drift = sum(all_max_drifts) / len(all_max_drifts) if all_max_drifts else 0
    max_max_drift = max(all_max_drifts) if all_max_drifts else 0
    avg_l1_drift = sum(all_l1_drifts) / len(all_l1_drifts) if all_l1_drifts else 0
    max_abs_drift = max(all_abs_drifts) if all_abs_drifts else 0
    
    metrics = BacktestMetrics(
        total_rebalances=len(rebalance_events),
        total_turnover=total_turnover,
        total_cost=total_cost,
        avg_absolute_drift=avg_max_drift,
        max_drift=max_max_drift,
        avg_l1_drift=avg_l1_drift,
        max_abs_drift=max_abs_drift,
        ending_value=ending_value,
        starting_value=starting_value,
        total_return=total_return
    )
    
    return BacktestResult(
        dates=dates,
        portfolio_values=portfolio_values,
        weights_history=weights_history,
        drift_history=drift_history,
        rebalance_events=rebalance_events,
        metrics=metrics
    )


def compare_policies(
    prices: pd.DataFrame,
    target_weights: dict[str, float],
    policies: list[tuple[str, PolicyConfig]],
    constraint_config: ConstraintConfig,
    initial_cash: float = 100000.0
) -> dict[str, BacktestResult]:
    """
    Compare multiple rebalancing policies.
    
    Args:
        prices: Historical prices
        target_weights: Target allocation
        policies: List of (name, PolicyConfig) tuples
        constraint_config: Constraint configuration
        initial_cash: Starting cash
        
    Returns:
        Dictionary mapping policy name to BacktestResult
    """
    results = {}
    
    for name, policy in policies:
        result = run_backtest(
            prices=prices,
            target_weights=target_weights,
            policy_config=policy,
            constraint_config=constraint_config,
            initial_cash=initial_cash
        )
        results[name] = result
    
    return results


def format_backtest_summary(result: BacktestResult) -> str:
    """
    Create a formatted summary of backtest results.
    
    Args:
        result: BacktestResult to summarize
        
    Returns:
        Multi-line formatted string
    """
    m = result.metrics
    
    lines = ["=" * 50]
    lines.append("BACKTEST RESULTS")
    lines.append("=" * 50)
    lines.append("")
    lines.append(f"Period: {result.dates[0].strftime('%Y-%m-%d')} to {result.dates[-1].strftime('%Y-%m-%d')}")
    lines.append(f"Trading Days: {len(result.dates)}")
    lines.append("")
    lines.append("PERFORMANCE:")
    lines.append(f"  Starting Value: ${m.starting_value:,.2f}")
    lines.append(f"  Ending Value:   ${m.ending_value:,.2f}")
    lines.append(f"  Total Return:   {m.total_return*100:+.2f}%")
    lines.append("")
    lines.append("REBALANCING:")
    lines.append(f"  Total Rebalances: {m.total_rebalances}")
    lines.append(f"  Total Turnover:   {m.total_turnover*100:.2f}%")
    lines.append(f"  Total Costs:      ${m.total_cost:,.2f}")
    lines.append("")
    lines.append("DRIFT CONTROL:")
    lines.append(f"  Avg L1 Drift:     {m.avg_l1_drift*100:.2f}% (sum of |drift_i|)")
    lines.append(f"  Max Abs Drift:    {m.max_abs_drift*100:.2f}% (worst single asset)")
    lines.append(f"  Avg Max Drift:    {m.avg_absolute_drift*100:.2f}%")
    lines.append("=" * 50)
    
    return "\n".join(lines)


def create_no_rebalance_policy() -> PolicyConfig:
    """Create a policy that never rebalances (for comparison)."""
    return PolicyConfig(
        frequency='monthly',
        trigger_type='absolute',
        band_absolute=1.0  # 100% band - never triggers
    )


def create_always_rebalance_policy(frequency: str = 'monthly') -> PolicyConfig:
    """Create a policy that always rebalances on schedule."""
    return PolicyConfig(
        frequency=frequency,
        trigger_type='absolute',
        band_absolute=0.0  # 0% band - always triggers
    )
