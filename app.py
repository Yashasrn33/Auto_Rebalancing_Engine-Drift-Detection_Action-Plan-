"""
Auto-Rebalancing Engine - Streamlit UI

A complete interface for portfolio drift detection and rebalancing.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
from datetime import datetime, timedelta
from pathlib import Path

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from data.loader import fetch_prices, get_latest_prices
from engine.portfolio import portfolio_snapshot, allocate_initial_holdings
from engine.policy import PolicyConfig, check_rebalance, compute_drift, normalize_targets
from engine.trades import generate_trade_plan, format_trade_summary
from engine.constraints import ConstraintConfig
from sim.backtest import (
    run_backtest, compare_policies, format_backtest_summary,
    create_no_rebalance_policy, create_always_rebalance_policy
)


# Page config
st.set_page_config(
    page_title="Auto-Rebalancing Engine",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    .trade-buy {
        color: #00c853;
        font-weight: bold;
    }
    .trade-sell {
        color: #ff1744;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


def load_default_config():
    """Load default configuration from YAML."""
    config_path = Path(__file__).parent / "config" / "default.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return None


def init_session_state():
    """Initialize session state with defaults."""
    if 'portfolio_setup' not in st.session_state:
        config = load_default_config()
        if config:
            st.session_state.portfolio_setup = {
                'tickers': config.get('tickers', ['VTI', 'VXUS', 'BND', 'BNDX']),
                'targets': config.get('targets', {'VTI': 0.5, 'VXUS': 0.2, 'BND': 0.2, 'BNDX': 0.1}),
                'policy': config.get('policy', {}),
                'constraints': config.get('constraints', {}),
                'backtest': config.get('backtest', {})
            }
        else:
            st.session_state.portfolio_setup = {
                'tickers': ['VTI', 'VXUS', 'BND'],
                'targets': {'VTI': 0.6, 'VXUS': 0.2, 'BND': 0.2},
                'policy': {},
                'constraints': {},
                'backtest': {}
            }


def sidebar_config():
    """Render sidebar configuration."""
    st.sidebar.title("⚖️ Rebalancing Engine")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigate",
        ["📊 Portfolio Setup", "📈 Current Snapshot", "📋 Action Plan", "🔬 Backtest"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick Settings")
    
    # Policy settings
    frequency = st.sidebar.selectbox(
        "Rebalance Frequency",
        ["monthly", "weekly"],
        index=0
    )
    
    trigger_type = st.sidebar.selectbox(
        "Trigger Type",
        ["absolute", "relative"],
        index=0
    )
    
    if trigger_type == "absolute":
        band = st.sidebar.slider(
            "Drift Band (%)",
            min_value=1,
            max_value=20,
            value=5,
            help="Trigger rebalance if any asset drifts beyond ±X%"
        ) / 100
    else:
        band = st.sidebar.slider(
            "Relative Band (%)",
            min_value=10,
            max_value=50,
            value=25,
            help="Trigger rebalance if drift exceeds ±X% of target"
        ) / 100
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Constraints")
    
    min_trade = st.sidebar.number_input(
        "Min Trade ($)",
        min_value=0,
        max_value=1000,
        value=25
    )
    
    max_trades = st.sidebar.number_input(
        "Max Trades",
        min_value=1,
        max_value=20,
        value=5
    )
    
    fractional = st.sidebar.checkbox("Allow Fractional Shares", value=True)
    
    cost_bps = st.sidebar.number_input(
        "Transaction Cost (bps)",
        min_value=0,
        max_value=100,
        value=10
    )
    
    return {
        'page': page,
        'policy': PolicyConfig(
            frequency=frequency,
            trigger_type=trigger_type,
            band_absolute=band if trigger_type == 'absolute' else 0.05,
            band_relative=band if trigger_type == 'relative' else 0.25
        ),
        'constraints': ConstraintConfig(
            min_trade_notional=min_trade,
            max_trades=max_trades,
            fractional_shares=fractional,
            transaction_cost_bps=cost_bps
        )
    }


def page_portfolio_setup():
    """Portfolio setup page."""
    st.title("📊 Portfolio Setup")
    st.markdown("Configure your portfolio holdings and target allocation.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Tickers")
        tickers_input = st.text_input(
            "Enter tickers (comma-separated)",
            value=", ".join(st.session_state.portfolio_setup['tickers'])
        )
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
        
        st.subheader("Current Holdings")
        holdings = {}
        
        for ticker in tickers:
            col_a, col_b = st.columns(2)
            with col_a:
                shares = st.number_input(
                    f"{ticker} Shares",
                    min_value=0.0,
                    value=100.0,
                    step=1.0,
                    key=f"shares_{ticker}"
                )
                holdings[ticker] = shares
        
        cash = st.number_input(
            "Cash Balance ($)",
            min_value=0.0,
            value=0.0,
            step=100.0
        )
    
    with col2:
        st.subheader("Target Allocation")
        targets = {}
        
        for ticker in tickers:
            default_target = st.session_state.portfolio_setup['targets'].get(ticker, 1.0 / len(tickers))
            weight = st.slider(
                f"{ticker} Target (%)",
                min_value=0,
                max_value=100,
                value=int(default_target * 100),
                key=f"target_{ticker}"
            )
            targets[ticker] = weight / 100
        
        # Show target sum
        total_target = sum(targets.values())
        if abs(total_target - 1.0) > 0.001:
            st.warning(f"⚠️ Targets sum to {total_target*100:.1f}% (should be 100%)")
            if st.button("Normalize Targets"):
                targets = normalize_targets(targets)
                st.rerun()
        else:
            st.success("✅ Targets sum to 100%")
    
    # Store in session state
    st.session_state.portfolio_setup['tickers'] = tickers
    st.session_state.portfolio_setup['targets'] = targets
    st.session_state.holdings = holdings
    st.session_state.cash = cash
    
    # Fetch prices button
    st.markdown("---")
    if st.button("🔄 Fetch Latest Prices", type="primary"):
        with st.spinner("Fetching prices..."):
            try:
                prices = get_latest_prices(tickers)
                st.session_state.prices = prices
                st.success("Prices updated!")
                
                # Show prices
                price_df = pd.DataFrame([
                    {"Ticker": t, "Price": f"${p:.2f}"} 
                    for t, p in prices.items()
                ])
                st.dataframe(price_df, hide_index=True)
            except Exception as e:
                st.error(f"Failed to fetch prices: {e}")


def page_current_snapshot(policy_config: PolicyConfig):
    """Current portfolio snapshot page."""
    st.title("📈 Current Snapshot")
    
    if 'prices' not in st.session_state:
        st.warning("Please fetch prices on the Portfolio Setup page first.")
        return
    
    holdings = st.session_state.get('holdings', {})
    prices = st.session_state.get('prices', {})
    cash = st.session_state.get('cash', 0)
    targets = st.session_state.portfolio_setup.get('targets', {})
    
    # Create portfolio snapshot
    try:
        state = portfolio_snapshot(holdings, prices, cash)
    except Exception as e:
        st.error(f"Error creating snapshot: {e}")
        return
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Value", f"${state.total_value:,.2f}")
    with col2:
        st.metric("Positions", len(holdings))
    with col3:
        drift = compute_drift(state.weights, targets)
        max_drift = max(abs(d) for d in drift.values()) if drift else 0
        st.metric("Max Drift", f"{max_drift*100:.2f}%")
    with col4:
        decision = check_rebalance(state, targets, policy_config, force_check=True)
        status = "🔴 TRIGGER" if decision.should_rebalance else "🟢 NO TRADE"
        st.metric("Status", status)
    
    st.markdown("---")
    
    # Weights comparison chart
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Current vs Target Weights")
        
        # Create comparison dataframe
        comparison_data = []
        for ticker in holdings.keys():
            comparison_data.append({
                'Ticker': ticker,
                'Current': state.weights.get(ticker, 0) * 100,
                'Target': targets.get(ticker, 0) * 100,
                'Drift': drift.get(ticker, 0) * 100
            })
        
        comp_df = pd.DataFrame(comparison_data)
        
        # Bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Current',
            x=comp_df['Ticker'],
            y=comp_df['Current'],
            marker_color='#1f77b4'
        ))
        fig.add_trace(go.Bar(
            name='Target',
            x=comp_df['Ticker'],
            y=comp_df['Target'],
            marker_color='#2ca02c'
        ))
        fig.update_layout(
            barmode='group',
            yaxis_title='Weight (%)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Drift Analysis")
        
        # Drift bar chart
        colors = ['#ff1744' if d < 0 else '#00c853' for d in comp_df['Drift']]
        fig = go.Figure(go.Bar(
            x=comp_df['Ticker'],
            y=comp_df['Drift'],
            marker_color=colors
        ))
        fig.add_hline(y=policy_config.band_absolute * 100, line_dash="dash", 
                     annotation_text=f"+{policy_config.band_absolute*100:.1f}% band")
        fig.add_hline(y=-policy_config.band_absolute * 100, line_dash="dash",
                     annotation_text=f"-{policy_config.band_absolute*100:.1f}% band")
        fig.update_layout(
            yaxis_title='Drift (%)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Decision explanation
    st.markdown("---")
    st.subheader("Policy Decision")
    
    if decision.should_rebalance:
        st.error(f"**REBALANCE TRIGGERED**: {decision.reason}")
    else:
        st.success(f"**NO REBALANCE NEEDED**: {decision.reason}")
    
    # Holdings table
    st.subheader("Holdings Detail")
    holdings_df = pd.DataFrame([
        {
            'Ticker': ticker,
            'Shares': f"{holdings[ticker]:.4f}",
            'Price': f"${prices[ticker]:.2f}",
            'Value': f"${state.values[ticker]:,.2f}",
            'Current %': f"{state.weights[ticker]*100:.2f}%",
            'Target %': f"{targets.get(ticker, 0)*100:.2f}%",
            'Drift': f"{drift.get(ticker, 0)*100:+.2f}%"
        }
        for ticker in holdings.keys()
    ])
    st.dataframe(holdings_df, hide_index=True, use_container_width=True)


def page_action_plan(policy_config: PolicyConfig, constraint_config: ConstraintConfig):
    """Action plan page."""
    st.title("📋 Action Plan")
    
    if 'prices' not in st.session_state:
        st.warning("Please fetch prices on the Portfolio Setup page first.")
        return
    
    holdings = st.session_state.get('holdings', {})
    prices = st.session_state.get('prices', {})
    cash = st.session_state.get('cash', 0)
    targets = st.session_state.portfolio_setup.get('targets', {})
    
    try:
        state = portfolio_snapshot(holdings, prices, cash)
        plan = generate_trade_plan(
            state, 
            targets, 
            constraint_config,
            cost_bps=constraint_config.transaction_cost_bps
        )
    except Exception as e:
        st.error(f"Error generating trade plan: {e}")
        return
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Trades", plan.num_trades)
    with col2:
        st.metric("Turnover", f"{plan.turnover*100:.2f}%")
    with col3:
        st.metric("Est. Cost", f"${plan.estimated_cost:.2f}")
    with col4:
        st.metric("Cash Neutral", "✅" if plan.is_cash_neutral else "⚠️")
    
    st.markdown("---")
    
    if not plan.trades:
        st.info("No trades required - portfolio is within tolerance.")
        return
    
    # Trade list
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Trade List")
        
        trade_data = []
        for trade in sorted(plan.trades, key=lambda t: -t.notional):
            trade_data.append({
                'Ticker': trade.ticker,
                'Action': trade.action,
                'Shares': f"{trade.shares:.4f}",
                'Notional': f"${trade.notional:,.2f}"
            })
        
        trade_df = pd.DataFrame(trade_data)
        
        # Color code actions
        def highlight_action(row):
            color = '#c8e6c9' if row['Action'] == 'BUY' else '#ffcdd2'
            return [f'background-color: {color}'] * len(row)
        
        st.dataframe(
            trade_df.style.apply(highlight_action, axis=1),
            hide_index=True,
            use_container_width=True
        )
        
        # Export button
        csv = trade_df.to_csv(index=False)
        st.download_button(
            "📥 Export Trades (CSV)",
            csv,
            "trade_plan.csv",
            "text/csv"
        )
    
    with col2:
        st.subheader("Summary")
        st.markdown(f"""
        **Total Buys:** ${plan.total_buy:,.2f}  
        **Total Sells:** ${plan.total_sell:,.2f}  
        **Net:** ${plan.total_buy - plan.total_sell:,.2f}
        """)
        
        # Pie chart of trades
        fig = px.pie(
            trade_df,
            values=[float(n.replace('$', '').replace(',', '')) for n in trade_df['Notional']],
            names=trade_df['Ticker'],
            title="Trade Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Before/After weights
    st.markdown("---")
    st.subheader("Weight Changes")
    
    weight_data = []
    for ticker in set(plan.before_weights.keys()) | set(plan.after_weights.keys()):
        before = plan.before_weights.get(ticker, 0) * 100
        after = plan.after_weights.get(ticker, 0) * 100
        target = targets.get(ticker, 0) * 100
        weight_data.append({
            'Ticker': ticker,
            'Before': before,
            'After': after,
            'Target': target,
            'Change': after - before
        })
    
    weight_df = pd.DataFrame(weight_data)
    
    # Grouped bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Before', x=weight_df['Ticker'], y=weight_df['Before'], marker_color='#1f77b4'))
    fig.add_trace(go.Bar(name='After', x=weight_df['Ticker'], y=weight_df['After'], marker_color='#2ca02c'))
    fig.add_trace(go.Bar(name='Target', x=weight_df['Ticker'], y=weight_df['Target'], marker_color='#ff7f0e', opacity=0.5))
    fig.update_layout(barmode='group', yaxis_title='Weight (%)', height=400)
    st.plotly_chart(fig, use_container_width=True)


def page_backtest(policy_config: PolicyConfig, constraint_config: ConstraintConfig):
    """Backtest page."""
    st.title("🔬 Backtest Analysis")
    
    targets = st.session_state.portfolio_setup.get('targets', {})
    tickers = list(targets.keys())
    
    # Backtest settings
    col1, col2, col3 = st.columns(3)
    
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=datetime(2020, 1, 1)
        )
    with col2:
        end_date = st.date_input(
            "End Date",
            value=datetime.now()
        )
    with col3:
        initial_cash = st.number_input(
            "Initial Cash ($)",
            min_value=1000,
            max_value=10000000,
            value=100000,
            step=10000
        )
    
    # Run backtest button
    if st.button("🚀 Run Backtest", type="primary"):
        with st.spinner("Fetching price data..."):
            try:
                prices = fetch_prices(
                    tickers,
                    start_date.strftime('%Y-%m-%d'),
                    end_date.strftime('%Y-%m-%d')
                )
            except Exception as e:
                st.error(f"Failed to fetch prices: {e}")
                return
        
        with st.spinner("Running backtest simulations..."):
            # Define policies to compare
            policies = [
                ("No Rebalancing", create_no_rebalance_policy()),
                ("Always Rebalance", create_always_rebalance_policy(policy_config.frequency)),
                ("Threshold + Schedule", policy_config)
            ]
            
            results = compare_policies(
                prices, targets, policies, constraint_config, initial_cash
            )
        
        st.session_state.backtest_results = results
        st.success("Backtest complete!")
    
    # Display results
    if 'backtest_results' not in st.session_state:
        st.info("Configure settings and click 'Run Backtest' to see results.")
        return
    
    results = st.session_state.backtest_results
    
    st.markdown("---")
    
    # Metrics comparison
    st.subheader("Policy Comparison")
    
    metrics_data = []
    for name, result in results.items():
        m = result.metrics
        metrics_data.append({
            'Policy': name,
            'Rebalances': m.total_rebalances,
            'Turnover': f"{m.total_turnover*100:.1f}%",
            'Costs': f"${m.total_cost:,.0f}",
            'Avg Drift': f"{m.avg_absolute_drift*100:.2f}%",
            'Max Drift': f"{m.max_drift*100:.2f}%",
            'Return': f"{m.total_return*100:.2f}%"
        })
    
    st.dataframe(pd.DataFrame(metrics_data), hide_index=True, use_container_width=True)
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Portfolio Value Over Time")
        
        fig = go.Figure()
        for name, result in results.items():
            fig.add_trace(go.Scatter(
                x=result.dates,
                y=result.portfolio_values,
                name=name,
                mode='lines'
            ))
        fig.update_layout(
            yaxis_title='Portfolio Value ($)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Drift Over Time")
        
        fig = go.Figure()
        for name, result in results.items():
            max_drifts = [max(abs(d) for d in drift.values()) if drift else 0 
                         for drift in result.drift_history]
            fig.add_trace(go.Scatter(
                x=result.dates,
                y=[d * 100 for d in max_drifts],
                name=name,
                mode='lines'
            ))
        
        # Add threshold line
        fig.add_hline(
            y=policy_config.band_absolute * 100, 
            line_dash="dash",
            annotation_text="Threshold"
        )
        fig.update_layout(
            yaxis_title='Max Drift (%)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Rebalance events for threshold policy
    st.markdown("---")
    st.subheader("Rebalance Events (Threshold + Schedule)")
    
    threshold_result = results.get("Threshold + Schedule")
    if threshold_result and threshold_result.rebalance_events:
        events_data = [{
            'Date': e.date.strftime('%Y-%m-%d'),
            'Reason': e.reason[:50] + '...' if len(e.reason) > 50 else e.reason,
            'Trades': e.trades,
            'Turnover': f"{e.turnover*100:.2f}%",
            'Max Drift': f"{e.max_drift_before*100:.2f}%"
        } for e in threshold_result.rebalance_events]
        
        st.dataframe(pd.DataFrame(events_data), hide_index=True, use_container_width=True)
    else:
        st.info("No rebalance events occurred during this period.")


def main():
    """Main application entry point."""
    init_session_state()
    config = sidebar_config()
    
    page = config['page']
    policy = config['policy']
    constraints = config['constraints']
    
    if "Portfolio Setup" in page:
        page_portfolio_setup()
    elif "Current Snapshot" in page:
        page_current_snapshot(policy)
    elif "Action Plan" in page:
        page_action_plan(policy, constraints)
    elif "Backtest" in page:
        page_backtest(policy, constraints)


if __name__ == "__main__":
    main()
