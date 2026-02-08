# Auto-Rebalancing Engine

A portfolio drift detection and rebalancing system that analyzes holdings against target allocations, detects when positions drift beyond configured thresholds, and generates actionable trade plans.

## Features

- **Portfolio Analysis**: Compute current weights vs target allocation
- **Drift Detection**: Absolute and relative threshold triggers
- **Rebalance Modes**: Full snap-back to target OR minimal trading to return inside band
- **Action Plans**: Generate trade lists with constraints (min size, max trades, no shorting)
- **Backtesting**: Compare rebalancing policies with historical data
- **Interactive UI**: Streamlit dashboard for visualization and export

## Quick Start

### Installation

```bash
cd rebalancer
pip install -r requirements.txt
```

### Run the UI

```bash
streamlit run app.py
```

### Run Tests

```bash
# From parent directory
python -m pytest rebalancer/tests/ -v
```

## Data Source

**Primary: Stooq** (via pandas-datareader)
- Bulk, reproducible, fewer rate-limit surprises
- Best for academic/reproducible work

**Fallback: yfinance**
- Convenient but may be flaky (scrapes endpoints)

The system auto-selects Stooq if pandas-datareader is available.

## How It Works

### 1. Portfolio State
Computes current market values and weights from holdings + prices:
```
value_i = shares_i × price_i
weight_i = value_i / total_value
```

### 2. Drift Detection
Calculates drift from target and checks thresholds:
- **Absolute Band**: Trigger if `|drift| > band` (e.g., ±5%)
- **Relative Band**: Trigger if `|drift| > band × target` (e.g., ±25% of target)

### 3. Trade Generation
Two modes controlled by `rebalance_destination`:

**Target Mode** (default):
```
trade_notional = target_value - current_value
```
Full snap-back to exact target weights.

**Band Mode**:
```
Trade only enough to return inside the band (lower turnover)
```

### 4. Constraints
- Minimum trade size ($25 default)
- Maximum trades per rebalance (5 default)
- Long-only (no shorting)
- Fractional shares enabled by default
- Transaction costs (10 bps default)

### 5. Trade Timing (Backtest)
- **next_day** (recommended): Execute at T+1 close to avoid look-ahead bias
- **same_day**: Execute immediately (less realistic)

## Configuration

Edit `config/default.yaml`:

```yaml
tickers: [VTI, VXUS, BND, BNDX]
targets:
  VTI: 0.50
  VXUS: 0.20
  BND: 0.20
  BNDX: 0.10

policy:
  frequency: monthly
  trigger_type: absolute
  band_absolute: 0.05
  rebalance_destination: target  # target | band

constraints:
  min_trade_notional: 25
  max_trades: 5
  fractional_shares: true        # Enabled by default
  transaction_cost_bps: 10

data:
  source: stooq                  # stooq | yfinance | auto
  missing_data: drop             # drop | ffill

backtest:
  trade_timing: next_day         # Avoids look-ahead bias
```

## Example

**Target:** VTI 60%, VXUS 20%, BND 20%

**Current Holdings:**
| Ticker | Shares | Price | Value | Weight |
|--------|--------|-------|-------|--------|
| VTI    | 40     | $180  | $7,200| 64.9%  |
| VXUS   | 40     | $50   | $2,000| 18.0%  |
| BND    | 25     | $76   | $1,900| 17.1%  |

**Total:** $11,100

**Drift Analysis:**
- VTI: +4.9% (overweight)
- VXUS: -2.0% (underweight)
- BND: -2.9% (underweight)

**Trade Plan:**
| Action | Ticker | Notional | Shares |
|--------|--------|----------|--------|
| SELL   | VTI    | $540     | 3.0    |
| BUY    | VXUS   | $220     | 4.4    |
| BUY    | BND    | $320     | 4.2    |

## Backtest Drift Metrics

Precisely defined for academic clarity:

| Metric | Definition | Interpretation |
|--------|------------|----------------|
| `avg_l1_drift` | mean(Σ\|drift_i\|) | Average total drift |
| `max_abs_drift` | max(\|drift_{t,i}\|) | Worst single-asset drift |

## Project Structure

```
rebalancer/
├── data/
│   └── loader.py           # Price fetching (Stooq/yfinance)
├── engine/
│   ├── portfolio.py        # Portfolio state calculations
│   ├── policy.py           # Drift detection & triggers
│   ├── trades.py           # Trade plan generation
│   └── constraints.py      # Trade constraints
├── sim/
│   └── backtest.py         # Backtesting harness
├── config/
│   └── default.yaml        # Default configuration
├── docs/
│   └── design.md           # Detailed design document
├── tests/
│   ├── test_portfolio.py
│   ├── test_policy.py
│   ├── test_trades.py
│   └── test_backtest.py
├── app.py                  # Streamlit UI
└── requirements.txt
```

## Backtest Results

The system allows comparing three policies:
1. **No Rebalancing**: Drift accumulates, zero turnover
2. **Always Rebalance**: Monthly trades regardless of drift
3. **Threshold + Schedule**: Monthly check, only trade if drift > band

Typical findings:
- Threshold method reduces turnover 30-50% vs always-rebalance
- Keeps max drift bounded while avoiding unnecessary trades
- Lower transaction costs over time

## Out of Scope

> **The following are explicitly NOT implemented:**

- **Tax Optimization**: No tax-lot optimization, wash-sale rules, or capital gains modeling
- **Broker Integration**: Paper trading only, no live order execution
- **Advanced Features**: No leverage, shorting, intraday, or multi-currency support

See [docs/design.md](docs/design.md) for full details.

## License

MIT
