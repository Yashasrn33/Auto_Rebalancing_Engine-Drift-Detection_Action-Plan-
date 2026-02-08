"""
Tests for the Trades module.
"""

import pytest

from rebalancer.engine.portfolio import portfolio_snapshot
from rebalancer.engine.trades import (
    Trade,
    TradePlan,
    generate_trade_plan,
    compute_turnover,
    format_trade_summary
)
from rebalancer.engine.constraints import ConstraintConfig


class TestTrade:
    """Tests for Trade dataclass."""
    
    def test_trade_creation(self):
        """Test trade object creation."""
        trade = Trade(
            ticker='VTI',
            action='BUY',
            notional=1000.0,
            shares=5.0
        )
        
        assert trade.ticker == 'VTI'
        assert trade.action == 'BUY'
        assert trade.notional == 1000.0
        assert trade.shares == 5.0
    
    def test_trade_str(self):
        """Test trade string representation."""
        trade = Trade('VTI', 'SELL', 500.0, 2.5)
        
        result = str(trade)
        
        assert 'SELL' in result
        assert 'VTI' in result
        assert '500' in result


class TestTradePlan:
    """Tests for TradePlan dataclass."""
    
    def test_trade_plan_num_trades(self):
        """Test num_trades property."""
        trades = [
            Trade('VTI', 'BUY', 100, 1),
            Trade('BND', 'SELL', 100, 1)
        ]
        plan = TradePlan(
            trades=trades,
            before_weights={'VTI': 0.5, 'BND': 0.5},
            after_weights={'VTI': 0.6, 'BND': 0.4},
            turnover=0.02,
            estimated_cost=2.0,
            total_buy=100,
            total_sell=100
        )
        
        assert plan.num_trades == 2
    
    def test_is_cash_neutral(self):
        """Test cash neutrality check."""
        plan = TradePlan(
            trades=[],
            before_weights={},
            after_weights={},
            turnover=0.0,
            estimated_cost=0.0,
            total_buy=1000.0,
            total_sell=1000.5
        )
        
        assert plan.is_cash_neutral is True
    
    def test_is_not_cash_neutral(self):
        """Test non-neutral trades."""
        plan = TradePlan(
            trades=[],
            before_weights={},
            after_weights={},
            turnover=0.0,
            estimated_cost=0.0,
            total_buy=1000.0,
            total_sell=500.0
        )
        
        assert plan.is_cash_neutral is False


class TestGenerateTradePlan:
    """Tests for generate_trade_plan function."""
    
    def test_concrete_example(self):
        """Test with the concrete example from spec."""
        # Target: VTI 60%, VXUS 20%, BND 20%
        # Current: VTI $7,200, VXUS $2,000, BND $1,900 (Total $11,100)
        holdings = {'VTI': 40, 'VXUS': 40, 'BND': 25}
        prices = {'VTI': 180.0, 'VXUS': 50.0, 'BND': 76.0}
        targets = {'VTI': 0.60, 'VXUS': 0.20, 'BND': 0.20}
        
        state = portfolio_snapshot(holdings, prices)
        constraints = ConstraintConfig(min_trade_notional=0, max_trades=10)
        
        plan = generate_trade_plan(state, targets, constraints)
        
        # Expected: SELL VTI ~$540, BUY VXUS ~$220, BUY BND ~$320
        buy_tickers = [t.ticker for t in plan.trades if t.action == 'BUY']
        sell_tickers = [t.ticker for t in plan.trades if t.action == 'SELL']
        
        assert 'VTI' in sell_tickers
        assert 'VXUS' in buy_tickers
        assert 'BND' in buy_tickers
    
    def test_no_trades_when_at_target(self):
        """Test that no trades generated when at target."""
        holdings = {'VTI': 60, 'BND': 40}
        prices = {'VTI': 100.0, 'BND': 100.0}
        targets = {'VTI': 0.60, 'BND': 0.40}
        
        state = portfolio_snapshot(holdings, prices)
        constraints = ConstraintConfig(min_trade_notional=25)
        
        plan = generate_trade_plan(state, targets, constraints)
        
        # Should have no significant trades since we're already at target
        # (any tiny trades should be filtered by min_trade_notional)
        for trade in plan.trades:
            assert trade.notional >= 25  # All trades meet minimum
    
    def test_respects_min_trade_filter(self):
        """Test that small trades are filtered."""
        holdings = {'VTI': 60.5, 'BND': 39.5}  # Only slightly off
        prices = {'VTI': 100.0, 'BND': 100.0}
        targets = {'VTI': 0.60, 'BND': 0.40}
        
        state = portfolio_snapshot(holdings, prices)
        constraints = ConstraintConfig(min_trade_notional=100)  # High filter
        
        plan = generate_trade_plan(state, targets, constraints)
        
        # Small $50 trade should be filtered out
        assert len(plan.trades) == 0
    
    def test_respects_max_trades(self):
        """Test that max trades limit is enforced."""
        holdings = {'VTI': 50, 'VXUS': 20, 'BND': 20, 'BNDX': 10}
        prices = {'VTI': 100.0, 'VXUS': 100.0, 'BND': 100.0, 'BNDX': 100.0}
        targets = {'VTI': 0.25, 'VXUS': 0.25, 'BND': 0.25, 'BNDX': 0.25}
        
        state = portfolio_snapshot(holdings, prices)
        constraints = ConstraintConfig(min_trade_notional=0, max_trades=2)
        
        plan = generate_trade_plan(state, targets, constraints)
        
        assert len(plan.trades) <= 2


class TestComputeTurnover:
    """Tests for compute_turnover function."""
    
    def test_basic_turnover(self):
        """Test turnover calculation."""
        trades = [
            Trade('VTI', 'BUY', 500, 5),
            Trade('BND', 'SELL', 500, 5)
        ]
        total_value = 10000.0
        
        turnover = compute_turnover(trades, total_value)
        
        assert turnover == pytest.approx(0.10, abs=0.001)  # 1000/10000 = 10%
    
    def test_zero_value_returns_zero(self):
        """Test that zero portfolio value returns zero turnover."""
        trades = [Trade('VTI', 'BUY', 100, 1)]
        
        turnover = compute_turnover(trades, 0)
        
        assert turnover == 0.0


class TestFormatTradeSummary:
    """Tests for format_trade_summary function."""
    
    def test_format_with_trades(self):
        """Test formatted output with trades."""
        trades = [
            Trade('VTI', 'SELL', 540, 3),
            Trade('BND', 'BUY', 320, 4)
        ]
        plan = TradePlan(
            trades=trades,
            before_weights={'VTI': 0.65, 'BND': 0.17},
            after_weights={'VTI': 0.60, 'BND': 0.20},
            turnover=0.05,
            estimated_cost=8.60,
            total_buy=320,
            total_sell=540
        )
        
        summary = format_trade_summary(plan)
        
        assert 'VTI' in summary
        assert 'BND' in summary
        assert 'SELL' in summary
        assert 'BUY' in summary
    
    def test_format_no_trades(self):
        """Test formatted output with no trades."""
        plan = TradePlan(
            trades=[],
            before_weights={'VTI': 0.6},
            after_weights={'VTI': 0.6},
            turnover=0.0,
            estimated_cost=0.0
        )
        
        summary = format_trade_summary(plan)
        
        assert 'No trades required' in summary
