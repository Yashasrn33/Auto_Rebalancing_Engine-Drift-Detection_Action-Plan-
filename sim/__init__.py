"""Simulation and backtesting module."""

# Support both package imports and direct execution
try:
    from .backtest import run_backtest, BacktestResult, BacktestMetrics
except ImportError:
    from sim.backtest import run_backtest, BacktestResult, BacktestMetrics
