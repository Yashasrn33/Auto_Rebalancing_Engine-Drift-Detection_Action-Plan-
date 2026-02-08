"""
Tests for the Portfolio module.
"""

import pytest
from rebalancer.engine.portfolio import (
    compute_values,
    compute_weights,
    portfolio_snapshot,
    validate_holdings,
    allocate_initial_holdings,
    PortfolioState
)


class TestComputeValues:
    """Tests for compute_values function."""
    
    def test_basic_values(self):
        """Test basic market value calculation."""
        holdings = {'VTI': 10, 'BND': 20}
        prices = {'VTI': 200.0, 'BND': 75.0}
        
        values = compute_values(holdings, prices)
        
        assert values['VTI'] == 2000.0
        assert values['BND'] == 1500.0
    
    def test_fractional_shares(self):
        """Test with fractional share holdings."""
        holdings = {'VTI': 10.5, 'BND': 20.25}
        prices = {'VTI': 200.0, 'BND': 80.0}
        
        values = compute_values(holdings, prices)
        
        assert values['VTI'] == 2100.0
        assert values['BND'] == 1620.0
    
    def test_missing_price_raises_error(self):
        """Test that missing price raises ValueError."""
        holdings = {'VTI': 10, 'MISSING': 5}
        prices = {'VTI': 200.0}
        
        with pytest.raises(ValueError, match="No price available"):
            compute_values(holdings, prices)
    
    def test_zero_holdings(self):
        """Test with zero shares."""
        holdings = {'VTI': 0}
        prices = {'VTI': 200.0}
        
        values = compute_values(holdings, prices)
        
        assert values['VTI'] == 0.0


class TestComputeWeights:
    """Tests for compute_weights function."""
    
    def test_basic_weights(self):
        """Test basic weight calculation."""
        values = {'VTI': 6000.0, 'BND': 4000.0}
        
        weights = compute_weights(values)
        
        assert weights['VTI'] == pytest.approx(0.6, abs=0.001)
        assert weights['BND'] == pytest.approx(0.4, abs=0.001)
    
    def test_weights_sum_to_one(self):
        """Test that weights sum to 1.0."""
        values = {'VTI': 5000.0, 'VXUS': 2000.0, 'BND': 3000.0}
        
        weights = compute_weights(values)
        
        assert sum(weights.values()) == pytest.approx(1.0, abs=0.0001)
    
    def test_with_cash(self):
        """Test weight calculation with cash."""
        values = {'VTI': 8000.0}
        cash = 2000.0
        
        weights = compute_weights(values, cash)
        
        assert weights['VTI'] == pytest.approx(0.8, abs=0.001)
    
    def test_zero_total_raises_error(self):
        """Test that zero total value raises ValueError."""
        values = {}
        
        with pytest.raises(ValueError, match="positive"):
            compute_weights(values)
    
    def test_negative_total_raises_error(self):
        """Test that negative total raises ValueError."""
        values = {'VTI': -100}
        
        with pytest.raises(ValueError, match="positive"):
            compute_weights(values)


class TestPortfolioSnapshot:
    """Tests for portfolio_snapshot function."""
    
    def test_snapshot_creation(self):
        """Test complete snapshot creation."""
        holdings = {'VTI': 40, 'BND': 25}
        prices = {'VTI': 180.0, 'BND': 76.0}
        cash = 100.0
        
        state = portfolio_snapshot(holdings, prices, cash)
        
        assert isinstance(state, PortfolioState)
        # VTI: 40*180=7200, BND: 25*76=1900, cash=100, total=9200
        assert state.total_value == pytest.approx(9200.0, abs=1.0)
        assert state.cash == 100.0
        # Weights exclude cash, so they sum to (9200-100)/9200 = 0.989
        # Check that asset weights are calculated correctly
        assert state.weights['VTI'] == pytest.approx(7200/9200, abs=0.01)
        assert state.weights['BND'] == pytest.approx(1900/9200, abs=0.01)
    
    def test_snapshot_concrete_example(self):
        """Test with the example from the spec."""
        holdings = {'VTI': 40, 'VXUS': 40, 'BND': 25}
        prices = {'VTI': 180.0, 'VXUS': 50.0, 'BND': 76.0}
        
        state = portfolio_snapshot(holdings, prices, cash=0)
        
        # VTI: 7200, VXUS: 2000, BND: 1900, Total: 11100
        assert state.values['VTI'] == pytest.approx(7200.0, abs=1.0)
        assert state.values['VXUS'] == pytest.approx(2000.0, abs=1.0)
        assert state.values['BND'] == pytest.approx(1900.0, abs=1.0)
        assert state.total_value == pytest.approx(11100.0, abs=1.0)


class TestValidateHoldings:
    """Tests for validate_holdings function."""
    
    def test_valid_holdings(self):
        """Test that valid holdings pass validation."""
        holdings = {'VTI': 100, 'BND': 50}
        validate_holdings(holdings)  # Should not raise
    
    def test_negative_holdings_raises_error(self):
        """Test that negative holdings raise ValueError."""
        holdings = {'VTI': 100, 'BND': -10}
        
        with pytest.raises(ValueError, match="negative"):
            validate_holdings(holdings)


class TestAllocateInitialHoldings:
    """Tests for allocate_initial_holdings function."""
    
    def test_basic_allocation(self):
        """Test initial allocation from cash."""
        cash = 10000.0
        targets = {'VTI': 0.6, 'BND': 0.4}
        prices = {'VTI': 200.0, 'BND': 80.0}
        
        holdings = allocate_initial_holdings(cash, targets, prices)
        
        # VTI: 6000/200 = 30 shares, BND: 4000/80 = 50 shares
        assert holdings['VTI'] == pytest.approx(30.0, abs=0.01)
        assert holdings['BND'] == pytest.approx(50.0, abs=0.01)
    
    def test_whole_shares_only(self):
        """Test allocation with whole shares."""
        cash = 10000.0
        targets = {'VTI': 0.6, 'BND': 0.4}
        prices = {'VTI': 200.0, 'BND': 80.0}
        
        holdings = allocate_initial_holdings(cash, targets, prices, fractional=False)
        
        assert holdings['VTI'] == 30
        assert holdings['BND'] == 50
        assert isinstance(holdings['VTI'], int)
