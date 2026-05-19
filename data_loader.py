import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def load_data(ticker, start_date, end_date):
    """
    Load historical cryptocurrency data using yfinance.
    """
    try:
        df = yf.download(ticker, start=start_date, end=end_date)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        df.reset_index(inplace=True)
        return df
    except Exception as e:
        print(f"Error loading data for {ticker}: {e}")
        return pd.DataFrame()

def preprocess_data(df):
    """
    Preprocess the data and calculate technical indicators.
    """
    if df.empty:
        return df
    
    # Handle missing values
    df.fillna(method='ffill', inplace=True)
    
    # Calculate Simple Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # Calculate Volatility (Standard Deviation of Daily Returns)
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
    
    # 1. Calculate RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 2. Calculate MACD (Moving Average Convergence Divergence)
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    # 3. Calculate Bollinger Bands
    std_20 = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['SMA_20'] + (2 * std_20)
    df['BB_Lower'] = df['SMA_20'] - (2 * std_20)
    
    # 4. Golden / Death Crossover Signals (SMA_20 vs SMA_50)
    df['Prev_SMA_20'] = df['SMA_20'].shift(1)
    df['Prev_SMA_50'] = df['SMA_50'].shift(1)
    
    # Golden Cross: SMA_20 crosses ABOVE SMA_50
    df['Buy_Signal'] = (df['SMA_20'] > df['SMA_50']) & (df['Prev_SMA_20'] <= df['Prev_SMA_50'])
    
    # Death Cross: SMA_20 crosses BELOW SMA_50
    df['Sell_Signal'] = (df['SMA_20'] < df['SMA_50']) & (df['Prev_SMA_20'] >= df['Prev_SMA_50'])
    
    # Clean up temporary helper columns
    df.drop(columns=['Prev_SMA_20', 'Prev_SMA_50'], inplace=True, errors='ignore')
    
    return df

def get_available_tickers():
    """
    Return a list of popular cryptocurrency tickers available on Yahoo Finance.
    """
    return ['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'SOL-USD', 'ADA-USD', 'DOGE-USD']
