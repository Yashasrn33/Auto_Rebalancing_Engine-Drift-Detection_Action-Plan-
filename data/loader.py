"""
Data Loader Module

Fetches and processes historical price data for portfolio analysis.
Primary: Stooq via pandas-datareader (bulk, reproducible, no rate limits)
Fallback: yfinance (if Stooq unavailable)
"""

from datetime import datetime, timedelta
from typing import Optional, Literal
import pandas as pd
import warnings

# Try pandas-datareader first (for Stooq)
try:
    import pandas_datareader.data as pdr
    HAS_PDR = True
except ImportError:
    HAS_PDR = False

# Fallback to yfinance
try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False


class DataLoadLog:
    """Tracks data loading events for transparency."""
    
    def __init__(self):
        self.events: list[dict] = []
    
    def log(self, event_type: str, message: str, ticker: str = None):
        self.events.append({
            'timestamp': datetime.now(),
            'type': event_type,
            'ticker': ticker,
            'message': message
        })
    
    def get_warnings(self) -> list[str]:
        return [e['message'] for e in self.events if e['type'] == 'warning']
    
    def __str__(self) -> str:
        return "\n".join(f"[{e['type'].upper()}] {e['message']}" for e in self.events)


def fetch_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    source: Literal['stooq', 'yfinance', 'auto'] = 'auto',
    missing_data: Literal['drop', 'ffill'] = 'drop',
    log: Optional[DataLoadLog] = None
) -> pd.DataFrame:
    """
    Fetch daily closing prices for given tickers.
    
    Args:
        tickers: List of ticker symbols (e.g., ['VTI', 'VXUS', 'BND'])
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        source: Data source - 'stooq' (recommended), 'yfinance', or 'auto'
        missing_data: How to handle missing data - 'drop' or 'ffill'
        log: Optional DataLoadLog to track events
        
    Returns:
        DataFrame with dates as index and tickers as columns,
        containing adjusted closing prices.
    """
    if log is None:
        log = DataLoadLog()
    
    # Auto-select source
    if source == 'auto':
        if HAS_PDR:
            source = 'stooq'
            log.log('info', 'Using Stooq via pandas-datareader (recommended)')
        elif HAS_YF:
            source = 'yfinance'
            log.log('warning', 'Stooq unavailable, falling back to yfinance')
        else:
            raise ImportError("No data source available. Install pandas-datareader or yfinance.")
    
    # Fetch data
    if source == 'stooq':
        prices = _fetch_from_stooq(tickers, start_date, end_date, log)
    elif source == 'yfinance':
        prices = _fetch_from_yfinance(tickers, start_date, end_date, log)
    else:
        raise ValueError(f"Unknown source: {source}")
    
    # Handle missing data
    prices = _handle_missing_data(prices, missing_data, log)
    
    return prices


def _fetch_from_stooq(
    tickers: list[str],
    start_date: str,
    end_date: str,
    log: DataLoadLog
) -> pd.DataFrame:
    """Fetch prices from Stooq via pandas-datareader."""
    if not HAS_PDR:
        raise ImportError("pandas-datareader not installed. Run: pip install pandas-datareader")
    
    prices_dict = {}
    
    for ticker in tickers:
        try:
            # Stooq uses .US suffix for US stocks
            stooq_ticker = f"{ticker}.US"
            df = pdr.DataReader(stooq_ticker, 'stooq', start_date, end_date)
            
            if df.empty:
                log.log('warning', f'No data returned for {ticker} from Stooq', ticker)
                continue
            
            # Stooq returns data in reverse chronological order
            df = df.sort_index()
            prices_dict[ticker] = df['Close']
            log.log('info', f'Fetched {len(df)} days for {ticker}', ticker)
            
        except Exception as e:
            log.log('warning', f'Failed to fetch {ticker} from Stooq: {e}', ticker)
    
    if not prices_dict:
        raise ValueError("No price data retrieved from Stooq")
    
    prices = pd.DataFrame(prices_dict)
    return prices


def _fetch_from_yfinance(
    tickers: list[str],
    start_date: str,
    end_date: str,
    log: DataLoadLog
) -> pd.DataFrame:
    """Fetch prices from yfinance (fallback)."""
    if not HAS_YF:
        raise ImportError("yfinance not installed. Run: pip install yfinance")
    
    log.log('info', 'Fetching from yfinance (may be flaky due to scraping)')
    
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )
    
    if len(tickers) == 1:
        prices = data['Close'].to_frame(name=tickers[0])
    else:
        prices = data['Close']
    
    prices = prices[tickers]
    log.log('info', f'Fetched {len(prices)} days from yfinance')
    
    return prices


def _handle_missing_data(
    prices: pd.DataFrame,
    method: Literal['drop', 'ffill'],
    log: DataLoadLog
) -> pd.DataFrame:
    """Handle missing data with logging."""
    
    # Count missing before
    missing_before = prices.isna().sum().sum()
    
    if missing_before > 0:
        log.log('info', f'Found {missing_before} missing price values')
    
    if method == 'ffill':
        # Forward-fill and log
        for col in prices.columns:
            ffill_count = prices[col].isna().sum()
            if ffill_count > 0:
                log.log('warning', 
                    f'Forward-filling {ffill_count} missing values for {col}', 
                    col)
        
        prices = prices.ffill()
        # Drop any remaining NaN at the start
        prices = prices.dropna()
        
    else:  # drop
        # Drop any row with missing data
        rows_before = len(prices)
        prices = prices.dropna()
        rows_dropped = rows_before - len(prices)
        
        if rows_dropped > 0:
            log.log('info', f'Dropped {rows_dropped} rows with missing data')
    
    return prices


def get_latest_prices(tickers: list[str], source: str = 'auto') -> dict[str, float]:
    """
    Fetch the latest available prices for given tickers.
    
    Args:
        tickers: List of ticker symbols
        source: Data source preference
        
    Returns:
        Dictionary mapping ticker to latest price
    """
    log = DataLoadLog()
    
    # Fetch last 5 days to ensure we have data
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=10)).strftime('%Y-%m-%d')
    
    prices_df = fetch_prices(tickers, start_date, end_date, source=source, log=log)
    
    if prices_df.empty:
        raise ValueError("No price data available")
    
    # Get latest row
    latest = prices_df.iloc[-1]
    return latest.to_dict()


def get_price_on_date(prices: pd.DataFrame, date: str) -> dict[str, float]:
    """
    Get prices for a specific date from a prices DataFrame.
    
    Args:
        prices: DataFrame with dates as index
        date: Date string in 'YYYY-MM-DD' format
        
    Returns:
        Dictionary mapping ticker to price on that date
    """
    date = pd.Timestamp(date)
    
    if date not in prices.index:
        # Find nearest available date (previous or same day)
        available_dates = prices.index[prices.index <= date]
        if len(available_dates) == 0:
            raise ValueError(f"No price data available for {date} or earlier")
        date = available_dates[-1]
    
    return prices.loc[date].to_dict()


def load_prices_from_csv(filepath: str) -> pd.DataFrame:
    """
    Load prices from a CSV file.
    
    Expected format: Date column + one column per ticker.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        DataFrame with dates as index and tickers as columns
    """
    prices = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
    prices.index = pd.DatetimeIndex(prices.index)
    prices = prices.sort_index()
    return prices


def save_prices_to_csv(prices: pd.DataFrame, filepath: str) -> None:
    """
    Save prices DataFrame to CSV.
    
    Args:
        prices: DataFrame to save
        filepath: Output path
    """
    prices.to_csv(filepath, index=True, date_format='%Y-%m-%d')


def align_dates(prices: pd.DataFrame, method: str = 'drop') -> pd.DataFrame:
    """
    Align dates across all tickers.
    
    Args:
        prices: DataFrame with dates as index
        method: 'drop' or 'ffill'
        
    Returns:
        Cleaned DataFrame
    """
    log = DataLoadLog()
    return _handle_missing_data(prices, method, log)
