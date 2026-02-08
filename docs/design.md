# Design Document

This document describes the design decisions, algorithms, and assumptions of the Auto-Rebalancing Engine.

## System Overview

The engine monitors portfolio positions against target allocations and generates trade recommendations when drift exceeds configured thresholds.

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Holdings   │────▶│  Portfolio  │────▶│   Policy    │
│  + Prices   │     │    State    │     │   Engine    │
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Output    │◀────│    Trade    │◀────│  Decision   │
│   Report    │     │   Planner   │     │  TRIGGER?   │
└─────────────┘     └─────────────┘     └─────────────┘
```

## Data Source

**Primary: Stooq via pandas-datareader**
- Bulk, reproducible, fewer rate-limit surprises
- Cleaner for academic/class use
- Dataset-like behavior

**Fallback: yfinance**
- Convenient but may be flaky
- Scrapes endpoints behind the scenes

```python
# Auto-selection priority
if pandas_datareader available:
    use Stooq
else:
    use yfinance
```

## Core Algorithms

### 1. Weight Calculation

```
value_i = shares_i × price_i
total_value = Σ(value_i) + cash
weight_i = value_i / total_value
```

All weights are computed as fractions (0 to 1), not percentages.

### 2. Drift Calculation

```
drift_i = current_weight_i - target_weight_i
```

- Positive drift = overweight (sell to rebalance)
- Negative drift = underweight (buy to rebalance)

### 3. Trigger Rules

**Absolute Band**:
```
TRIGGER if: ∃i where |drift_i| > band_absolute
```
Example: With 5% band, VTI at 65.5% vs 60% target triggers (5.5% > 5%)

**Relative Band**:
```
TRIGGER if: ∃i where |drift_i| > band_relative × target_i
```
Example: With 25% relative band, BND at 15% vs 20% target triggers (5% > 25%×20% = 5%)

### 4. Rebalance Destination

Two modes to control turnover vs drift tradeoff:

**Target Mode** (default):
```
trade_notional = target_value - current_value
```
Full snap-back to exact target weights.

**Band Mode**:
```
if drift > band:
    trade to: target + band  (edge of band)
if drift < -band:
    trade to: target - band  (edge of band)
```
Minimal trading - just return inside the band.

This is academically defensible and demonstrates the turnover/drift tradeoff.

### 5. Frequency Gating

Rebalance checks are gated by calendar:
- **Weekly**: Monday only
- **Monthly**: First trading day of month

This prevents excessive trading while maintaining discipline.

### 6. Trade Execution Timing

**Next-Day Close (Recommended)**:
- Day T: Trigger evaluated at close
- Day T+1: Trades executed at close
- Avoids look-ahead bias when using daily data

**Same-Day** (less realistic):
- Trades executed immediately on trigger day

## Constraints

### Minimum Trade Size
Trades below threshold are dropped entirely. This avoids transaction fees on tiny trades.

**Default**: $25

### Maximum Trades
Keep only the N largest trades by notional. Prioritizes biggest drifts.

**Default**: 5 trades

### No Shorting
Sell orders are capped at current holdings. You cannot sell more shares than you own.

### Fractional Shares
**Enabled by default** for clean, cash-neutral plans.

When disabled:
- Shares are rounded down
- Leftover value remains as "cash remainder"
- This is expected behavior, not an error

### Transaction Costs
Cost estimate: `notional × (bps / 10000)`

**Default**: 10 bps (0.1%)

## Cash Neutrality

The system attempts to be cash-neutral (buys ≈ sells). 

**Tolerance**: Uses relative tolerance (e.g., 1% of portfolio) to handle:
- Rounding-induced remainders
- Min trade filter removing some legs
- Max trades filter removing some legs

```python
check_cash_neutrality(trades, tolerance=0.01, total_value=portfolio_value)
```

## Missing Data Handling

Two modes:

**Drop (Recommended)**:
- Remove any row with missing prices
- Cleanest for reproducibility

**Forward-Fill**:
- Use last known price
- Acceptable for ETFs
- **Logged** when it happens for transparency

## Backtest Drift Metrics

Precisely defined for academic clarity:

| Metric | Definition | Interpretation |
|--------|------------|----------------|
| `avg_l1_drift` | mean_t(Σ_i \|drift_i\|) | Average total drift across all assets |
| `max_abs_drift` | max_{t,i}(\|drift_{t,i}\|) | Worst single-asset drift observed |
| `avg_absolute_drift` | mean_t(max_i \|drift_i\|) | Average of daily max drifts |

## Explicit Out of Scope

> **The following are NOT implemented and are explicitly out of scope:**

### Tax Optimization
- No tax-lot optimization
- No wash-sale rule handling
- No capital gains modeling
- No tax-loss harvesting

### Broker Integration
- Paper trading only
- No live order execution
- No real account connectivity

### Advanced Features
- No leverage
- No shorting
- No intraday rebalancing
- No multi-currency support
- No sector/factor constraints

These limitations prevent scope creep and keep the project focused.

## Assumptions

1. **Prices**: Uses adjusted close prices (dividend-adjusted)
2. **Execution**: Trades execute at close price (no slippage simulation)
3. **Settlement**: Instant (T+0)
4. **Taxes**: Not modeled (explicitly out of scope)
5. **Dividends**: Reinvested (via adjusted prices)

## Edge Cases

### Weights Don't Sum to 1.0
The system will auto-normalize targets if requested, or raise an error.

### Missing Prices
Behavior depends on `missing_data` setting:
- `drop`: Days with missing prices are skipped
- `ffill`: Forward-fill with logging

### Zero Holdings
An asset with 0 shares has 0 weight. If target > 0, it will be bought.

### New Assets in Target
Assets in target but not in holdings will be created via BUY trades.

## Configuration Reference

```yaml
policy:
  frequency: monthly           # weekly | monthly
  trigger_type: absolute       # absolute | relative  
  band_absolute: 0.05          # ±5 percentage points
  band_relative: 0.25          # ±25% of target
  rebalance_destination: target  # target | band

constraints:
  min_trade_notional: 25
  max_trades: 5
  fractional_shares: true      # Enable for cash-neutral plans
  transaction_cost_bps: 10

data:
  source: stooq                # stooq | yfinance | auto
  missing_data: drop           # drop | ffill

backtest:
  trade_timing: next_day       # next_day | same_day
```
