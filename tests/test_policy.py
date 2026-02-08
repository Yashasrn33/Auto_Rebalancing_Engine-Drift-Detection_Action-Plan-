"""
Tests for the Policy module.
"""

import pytest
from datetime import datetime

from rebalancer.engine.policy import (
    compute_drift,
    trigger_absolute,
    trigger_relative,
    frequency_gate,
    check_rebalance,
    normalize_targets,
    validate_targets,
    PolicyConfig,
    RebalanceDecision
)
from rebalancer.engine.portfolio import portfolio_snapshot


class TestComputeDrift:
    """Tests for compute_drift function."""
    
    def test_basic_drift(self):
        """Test basic drift calculation."""
        weights = {'VTI': 0.65, 'VXUS': 0.18, 'BND': 0.17}
        targets = {'VTI': 0.60, 'VXUS': 0.20, 'BND': 0.20}
        
        drift = compute_drift(weights, targets)
        
        assert drift['VTI'] == pytest.approx(0.05, abs=0.001)
        assert drift['VXUS'] == pytest.approx(-0.02, abs=0.001)
        assert drift['BND'] == pytest.approx(-0.03, abs=0.001)
    
    def test_drift_with_missing_target(self):
        """Test drift when target is 0 (not in target dict)."""
        weights = {'VTI': 0.5, 'EXTRA': 0.1}
        targets = {'VTI': 0.6}
        
        drift = compute_drift(weights, targets)
        
        assert drift['VTI'] == pytest.approx(-0.1, abs=0.001)
        assert drift['EXTRA'] == pytest.approx(0.1, abs=0.001)
    
    def test_drift_with_missing_holding(self):
        """Test drift when holding is 0 (not in weights dict)."""
        weights = {'VTI': 0.8}
        targets = {'VTI': 0.6, 'BND': 0.4}
        
        drift = compute_drift(weights, targets)
        
        assert drift['VTI'] == pytest.approx(0.2, abs=0.001)
        assert drift['BND'] == pytest.approx(-0.4, abs=0.001)


class TestTriggerAbsolute:
    """Tests for trigger_absolute function."""
    
    def test_no_trigger_within_band(self):
        """Test no trigger when all drifts within band."""
        drift = {'VTI': 0.03, 'VXUS': -0.02, 'BND': 0.01}
        band = 0.05
        
        triggered, breached, reason = trigger_absolute(drift, band)
        
        assert triggered is False
        assert breached == []
        assert "No drift exceeds" in reason
    
    def test_trigger_exceeds_band(self):
        """Test trigger when drift exceeds band."""
        drift = {'VTI': 0.08, 'VXUS': -0.02, 'BND': 0.01}
        band = 0.05
        
        triggered, breached, reason = trigger_absolute(drift, band)
        
        assert triggered is True
        assert 'VTI' in breached
        assert "exceeded by" in reason
    
    def test_multiple_breaches(self):
        """Test with multiple assets exceeding band."""
        drift = {'VTI': 0.08, 'VXUS': -0.07, 'BND': 0.01}
        band = 0.05
        
        triggered, breached, reason = trigger_absolute(drift, band)
        
        assert triggered is True
        assert len(breached) == 2
        assert 'VTI' in breached
        assert 'VXUS' in breached


class TestTriggerRelative:
    """Tests for trigger_relative function."""
    
    def test_no_trigger_within_relative_band(self):
        """Test no trigger within relative threshold."""
        drift = {'VTI': 0.10, 'BND': -0.04}  # VTI drift is 10pp
        targets = {'VTI': 0.60, 'BND': 0.40}  # VTI threshold: 25% of 60% = 15pp
        band = 0.25
        
        triggered, breached, reason = trigger_relative(drift, targets, band)
        
        assert triggered is False
    
    def test_trigger_exceeds_relative_band(self):
        """Test trigger when exceeding relative threshold."""
        drift = {'VTI': 0.20, 'BND': -0.04}  # VTI drift 20pp > threshold 15pp
        targets = {'VTI': 0.60, 'BND': 0.40}
        band = 0.25
        
        triggered, breached, reason = trigger_relative(drift, targets, band)
        
        assert triggered is True
        assert 'VTI' in breached


class TestFrequencyGate:
    """Tests for frequency_gate function."""
    
    def test_monthly_first_weekday(self):
        """Test monthly check on first weekday."""
        # Jan 3, 2022 was a Monday (first weekday of Jan 2022)
        date = datetime(2022, 1, 3)
        
        result = frequency_gate(date, 'monthly')
        
        assert result is True
    
    def test_monthly_not_first_weekday(self):
        """Test monthly check on mid-month day."""
        date = datetime(2022, 1, 15)
        
        result = frequency_gate(date, 'monthly')
        
        assert result is False
    
    def test_weekly_monday(self):
        """Test weekly check on Monday."""
        date = datetime(2022, 1, 3)  # Monday
        
        result = frequency_gate(date, 'weekly')
        
        assert result is True
    
    def test_weekly_not_monday(self):
        """Test weekly check on non-Monday."""
        date = datetime(2022, 1, 4)  # Tuesday
        
        result = frequency_gate(date, 'weekly')
        
        assert result is False


class TestCheckRebalance:
    """Tests for check_rebalance function."""
    
    def test_full_check_no_trigger(self):
        """Test full policy check with no trigger."""
        holdings = {'VTI': 60, 'BND': 40}
        prices = {'VTI': 100.0, 'BND': 100.0}
        targets = {'VTI': 0.60, 'BND': 0.40}
        
        state = portfolio_snapshot(holdings, prices)
        config = PolicyConfig(
            frequency='monthly',
            trigger_type='absolute',
            band_absolute=0.05
        )
        
        decision = check_rebalance(state, targets, config, force_check=True)
        
        assert isinstance(decision, RebalanceDecision)
        assert decision.should_rebalance is False
    
    def test_full_check_with_trigger(self):
        """Test full policy check that triggers."""
        holdings = {'VTI': 70, 'BND': 30}
        prices = {'VTI': 100.0, 'BND': 100.0}
        targets = {'VTI': 0.60, 'BND': 0.40}
        
        state = portfolio_snapshot(holdings, prices)
        config = PolicyConfig(
            frequency='monthly',
            trigger_type='absolute',
            band_absolute=0.05
        )
        
        decision = check_rebalance(state, targets, config, force_check=True)
        
        assert decision.should_rebalance is True
        assert 'VTI' in decision.breached_assets or 'BND' in decision.breached_assets


class TestNormalizeTargets:
    """Tests for normalize_targets function."""
    
    def test_normalize_to_one(self):
        """Test normalization sums to 1.0."""
        targets = {'VTI': 60, 'VXUS': 20, 'BND': 20}
        
        normalized = normalize_targets(targets)
        
        assert sum(normalized.values()) == pytest.approx(1.0, abs=0.0001)
        assert normalized['VTI'] == pytest.approx(0.6, abs=0.001)
    
    def test_normalize_already_normalized(self):
        """Test normalization of already normalized targets."""
        targets = {'VTI': 0.6, 'BND': 0.4}
        
        normalized = normalize_targets(targets)
        
        assert normalized['VTI'] == pytest.approx(0.6, abs=0.001)
        assert normalized['BND'] == pytest.approx(0.4, abs=0.001)
    
    def test_normalize_zero_raises_error(self):
        """Test that all-zero targets raise error."""
        targets = {'VTI': 0, 'BND': 0}
        
        with pytest.raises(ValueError):
            normalize_targets(targets)


class TestValidateTargets:
    """Tests for validate_targets function."""
    
    def test_valid_targets(self):
        """Test that valid targets pass validation."""
        targets = {'VTI': 0.6, 'BND': 0.4}
        
        assert validate_targets(targets) is True
    
    def test_invalid_targets(self):
        """Test that invalid targets fail validation."""
        targets = {'VTI': 0.5, 'BND': 0.3}  # Sum = 0.8
        
        assert validate_targets(targets) is False
