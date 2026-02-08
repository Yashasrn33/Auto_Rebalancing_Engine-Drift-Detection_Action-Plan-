"""
Policy Engine Module

Implements drift detection and rebalancing trigger logic.
Supports absolute bands, relative bands, and frequency gating.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Literal
import calendar

from .portfolio import PortfolioState


@dataclass
class RebalanceDecision:
    """
    Result of a rebalancing policy check.
    
    Attributes:
        should_rebalance: Whether rebalancing is triggered
        reason: Human-readable explanation
        breached_assets: List of tickers that exceeded threshold
        drift: Per-asset drift values
        max_drift: Largest absolute drift observed
    """
    should_rebalance: bool
    reason: str
    breached_assets: list[str]
    drift: dict[str, float]
    max_drift: float
    
    def __str__(self) -> str:
        status = "TRIGGER" if self.should_rebalance else "NO TRADE"
        lines = [f"Decision: {status}"]
        lines.append(f"Reason: {self.reason}")
        if self.breached_assets:
            lines.append(f"Breached Assets: {', '.join(self.breached_assets)}")
        lines.append(f"Max Drift: {self.max_drift*100:.2f}%")
        return "\n".join(lines)


@dataclass 
class PolicyConfig:
    """
    Configuration for rebalancing policy.
    
    Attributes:
        frequency: Check frequency ('weekly' or 'monthly')
        trigger_type: Threshold type ('absolute' or 'relative')
        band_absolute: Absolute threshold (e.g., 0.05 for ±5pp)
        band_relative: Relative threshold (e.g., 0.25 for ±25% of target)
        rebalance_destination: Where to rebalance to:
            - 'target': Full snap-back to target weights
            - 'band': Trade only enough to return inside the band (lower turnover)
    """
    frequency: Literal['weekly', 'monthly'] = 'monthly'
    trigger_type: Literal['absolute', 'relative'] = 'absolute'
    band_absolute: float = 0.05
    band_relative: float = 0.25
    rebalance_destination: Literal['target', 'band'] = 'target'


def compute_drift(
    weights: dict[str, float],
    target_weights: dict[str, float]
) -> dict[str, float]:
    """
    Calculate drift for each asset.
    
    Drift = current_weight - target_weight
    Positive drift means overweight, negative means underweight.
    
    Args:
        weights: Current portfolio weights
        target_weights: Target portfolio weights
        
    Returns:
        Mapping of ticker to drift value
    """
    drift = {}
    
    # Get all tickers from both current and target
    all_tickers = set(weights.keys()) | set(target_weights.keys())
    
    for ticker in all_tickers:
        current = weights.get(ticker, 0.0)
        target = target_weights.get(ticker, 0.0)
        drift[ticker] = current - target
    
    return drift


def trigger_absolute(
    drift: dict[str, float],
    band: float
) -> tuple[bool, list[str], str]:
    """
    Check if any asset exceeds absolute drift threshold.
    
    Args:
        drift: Per-asset drift values
        band: Absolute threshold (e.g., 0.05 for ±5pp)
        
    Returns:
        Tuple of (triggered, breached_tickers, reason_string)
    """
    breached = []
    
    for ticker, d in drift.items():
        if abs(d) > band:
            breached.append(ticker)
    
    if breached:
        details = [f"{t} ({drift[t]*100:+.2f}%)" for t in breached]
        reason = f"Absolute band ±{band*100:.1f}% exceeded by: {', '.join(details)}"
        return True, breached, reason
    else:
        max_drift = max(abs(d) for d in drift.values()) if drift else 0
        reason = f"No drift exceeds ±{band*100:.1f}% band (max: {max_drift*100:.2f}%)"
        return False, [], reason


def trigger_relative(
    drift: dict[str, float],
    target_weights: dict[str, float],
    band: float
) -> tuple[bool, list[str], str]:
    """
    Check if any asset exceeds relative drift threshold.
    
    Relative threshold = band * target_weight
    For example, band=0.25 means ±25% of target is allowed.
    
    Args:
        drift: Per-asset drift values  
        target_weights: Target weights for threshold calculation
        band: Relative threshold (e.g., 0.25 for ±25% of target)
        
    Returns:
        Tuple of (triggered, breached_tickers, reason_string)
    """
    breached = []
    
    for ticker, d in drift.items():
        target = target_weights.get(ticker, 0.0)
        if target > 0:
            relative_threshold = band * target
            if abs(d) > relative_threshold:
                breached.append(ticker)
        else:
            # If target is 0, any position is a breach
            if abs(d) > 0.001:  # Small tolerance
                breached.append(ticker)
    
    if breached:
        details = []
        for t in breached:
            target = target_weights.get(t, 0)
            threshold = band * target if target > 0 else 0
            details.append(f"{t} (drift {drift[t]*100:+.2f}%, threshold ±{threshold*100:.2f}%)")
        reason = f"Relative band ±{band*100:.0f}% of target exceeded by: {', '.join(details)}"
        return True, breached, reason
    else:
        reason = f"No drift exceeds ±{band*100:.0f}% relative band"
        return False, [], reason


def frequency_gate(
    date: datetime,
    frequency: Literal['weekly', 'monthly']
) -> bool:
    """
    Check if the given date is a valid rebalance check date.
    
    Args:
        date: Date to check
        frequency: 'weekly' (check on Mondays) or 'monthly' (first trading day)
        
    Returns:
        True if this is a valid check date
    """
    if frequency == 'weekly':
        # Monday is weekday 0
        return date.weekday() == 0
    elif frequency == 'monthly':
        # First trading day of month (first weekday)
        first_day = date.replace(day=1)
        # Find first weekday
        while first_day.weekday() >= 5:  # Saturday=5, Sunday=6
            first_day = first_day.replace(day=first_day.day + 1)
        return date.day == first_day.day
    else:
        # Unknown frequency, always allow
        return True


def check_rebalance(
    state: PortfolioState,
    target_weights: dict[str, float],
    config: PolicyConfig,
    date: Optional[datetime] = None,
    force_check: bool = False
) -> RebalanceDecision:
    """
    Full policy check: frequency gate + drift threshold.
    
    Args:
        state: Current portfolio state
        target_weights: Target allocation weights
        config: Policy configuration
        date: Date for frequency gating (default: today)
        force_check: If True, ignore frequency gate
        
    Returns:
        RebalanceDecision with trigger status and explanation
    """
    if date is None:
        date = datetime.now()
    
    # Check frequency gate first
    if not force_check and not frequency_gate(date, config.frequency):
        drift = compute_drift(state.weights, target_weights)
        max_drift = max(abs(d) for d in drift.values()) if drift else 0
        return RebalanceDecision(
            should_rebalance=False,
            reason=f"Not a {config.frequency} rebalance check date",
            breached_assets=[],
            drift=drift,
            max_drift=max_drift
        )
    
    # Compute drift
    drift = compute_drift(state.weights, target_weights)
    max_drift = max(abs(d) for d in drift.values()) if drift else 0
    
    # Apply threshold check
    if config.trigger_type == 'absolute':
        triggered, breached, reason = trigger_absolute(drift, config.band_absolute)
    else:
        triggered, breached, reason = trigger_relative(drift, target_weights, config.band_relative)
    
    return RebalanceDecision(
        should_rebalance=triggered,
        reason=reason,
        breached_assets=breached,
        drift=drift,
        max_drift=max_drift
    )


def normalize_targets(targets: dict[str, float]) -> dict[str, float]:
    """
    Normalize target weights to sum to 1.0.
    
    Args:
        targets: Raw target weights
        
    Returns:
        Normalized weights summing to 1.0
        
    Raises:
        ValueError: If all targets are zero
    """
    total = sum(targets.values())
    if total <= 0:
        raise ValueError("Target weights must sum to a positive value")
    
    return {ticker: weight / total for ticker, weight in targets.items()}


def validate_targets(targets: dict[str, float], tolerance: float = 0.001) -> bool:
    """
    Check if target weights sum to 1.0 within tolerance.
    
    Args:
        targets: Target weights to validate
        tolerance: Acceptable deviation from 1.0
        
    Returns:
        True if valid, False otherwise
    """
    total = sum(targets.values())
    return abs(total - 1.0) <= tolerance
