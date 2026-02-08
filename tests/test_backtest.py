"""
Tests for the Backtest module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime

from rebalancer.sim.backtest import (
    run_backtest,
    compare_policies,
    format_backtest_summary,
    create_no_rebalance_policy,
    create_always_rebalance_policy,
    BacktestResult,
    BacktestMetrics
)
from rebalancer.engine.policy import PolicyConfig
from rebalancer.engine.constraints import ConstraintConfig


def create_sample_prices(n_days: int = 100) -> pd.DataFrame:
    """Create sample price data for testing."""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    
    # Generate random walk prices
    vti_returns = np.random.normal(0.0005, 0.01, n_days)
    bnd_returns = np.random.normal(0.0001, 0.003, n_days)
    
    vti_prices = 200 * np.exp(np.cumsum(vti_returns))
    bnd_prices = 80 * np.exp(np.cumsum(bnd_returns))
    
    return pd.DataFrame({
        'VTI': vti_prices,
        'BND': bnd_prices
    }, index=dates)


class TestRunBacktest:
    """Tests for run_backtest function."""
    
    def test_backtest_runs(self):
        """Test that backtest completes without error."""
        prices = create_sample_prices()
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = PolicyConfig(frequency='monthly', trigger_type='absolute', band_absolute=0.05)
        constraints = ConstraintConfig()
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        
        assert isinstance(result, BacktestResult)
        assert len(result.dates) > 0
        assert len(result.portfolio_values) == len(result.dates)
    
    def test_backtest_metrics(self):
        """Test that backtest produces valid metrics."""
        prices = create_sample_prices()
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = PolicyConfig(frequency='monthly', trigger_type='absolute', band_absolute=0.05)
        constraints = ConstraintConfig()
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        
        metrics = result.metrics
        assert isinstance(metrics, BacktestMetrics)
        assert metrics.starting_value == pytest.approx(10000, rel=0.01)
        assert metrics.ending_value > 0
        assert metrics.total_rebalances >= 0
        assert metrics.avg_absolute_drift >= 0
    
    def test_no_rebalance_policy(self):
        """Test that no-rebalance policy has zero rebalances."""
        prices = create_sample_prices()
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = create_no_rebalance_policy()
        constraints = ConstraintConfig()
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        
        assert result.metrics.total_rebalances == 0
        assert result.metrics.total_turnover == 0
    
    def test_always_rebalance_has_events(self):
        """Test that always-rebalance policy produces events."""
        prices = create_sample_prices(n_days=100)  # ~5 months
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = create_always_rebalance_policy('monthly')
        constraints = ConstraintConfig(min_trade_notional=0)
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        
        # Should have at least a few rebalances in 5 months
        assert result.metrics.total_rebalances >= 1
    
    def test_weights_sum_to_one(self):
        """Test that weights always sum to approximately 1."""
        prices = create_sample_prices()
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = PolicyConfig(frequency='monthly', trigger_type='absolute', band_absolute=0.05)
        constraints = ConstraintConfig()
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        
        for weights in result.weights_history:
            total = sum(weights.values())
            assert total == pytest.approx(1.0, abs=0.01)


class TestComparePolicies:
    """Tests for compare_policies function."""
    
    def test_compare_policies_runs(self):
        """Test that policy comparison works."""
        prices = create_sample_prices()
        targets = {'VTI': 0.6, 'BND': 0.4}
        policies = [
            ("No Rebalance", create_no_rebalance_policy()),
            ("Always", create_always_rebalance_policy())
        ]
        constraints = ConstraintConfig()
        
        results = compare_policies(prices, targets, policies, constraints, initial_cash=10000)
        
        assert "No Rebalance" in results
        assert "Always" in results
        assert len(results) == 2


class TestBacktestResult:
    """Tests for BacktestResult methods."""
    
    def test_to_dataframe(self):
        """Test conversion to DataFrame."""
        prices = create_sample_prices(n_days=20)
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = PolicyConfig()
        constraints = ConstraintConfig()
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        df = result.to_dataframe()
        
        assert isinstance(df, pd.DataFrame)
        assert 'date' in df.columns
        assert 'portfolio_value' in df.columns
        assert len(df) == len(result.dates)


class TestFormatBacktestSummary:
    """Tests for format_backtest_summary function."""
    
    def test_format_summary(self):
        """Test formatted summary output."""
        prices = create_sample_prices()
        targets = {'VTI': 0.6, 'BND': 0.4}
        policy = PolicyConfig()
        constraints = ConstraintConfig()
        
        result = run_backtest(prices, targets, policy, constraints, initial_cash=10000)
        summary = format_backtest_summary(result)
        
        assert 'BACKTEST RESULTS' in summary
        assert 'Starting Value' in summary
        assert 'Ending Value' in summary
        assert 'Rebalances' in summary


class TestCreatePolicies:
    """Tests for policy creation helpers."""
    
    def test_no_rebalance_policy(self):
        """Test no-rebalance policy configuration."""
        policy = create_no_rebalance_policy()
        
        assert policy.band_absolute == 1.0  # Never triggers
    
    def test_always_rebalance_policy(self):
        """Test always-rebalance policy configuration."""
        policy = create_always_rebalance_policy('weekly')
        
        assert policy.band_absolute == 0.0  # Always triggers
        assert policy.frequency == 'weekly'
