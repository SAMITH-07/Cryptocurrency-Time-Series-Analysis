import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import date, timedelta

# Import modules
from data_loader import load_data, preprocess_data, get_available_tickers
from models import train_arima, train_prophet, train_lstm
from sentiment import get_crypto_news, analyze_sentiment

# Configure page
st.set_page_config(page_title="Crypto Time Series Analysis", page_icon="📈", layout="wide")

# Custom CSS for styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    /* Global styles */
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif !important;
        background-color: #0b0d13 !important;
        color: #e2e8f0;
    }
    
    /* Title text styling with gradient */
    .title-gradient {
        background: linear-gradient(135deg, #00f0ff 0%, #7f00ff 50%, #ff007f 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 800;
        font-size: 3rem !important;
        letter-spacing: -1px;
        margin-bottom: 0px;
        padding-bottom: 5px;
    }
    
    /* Subtitle styling */
    .subtitle-text {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-top: -5px;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* Metric cards - Glassmorphism & Neon border */
    [data-testid="stMetricValue"] {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700;
        color: #ffffff !important;
        text-shadow: 0 0 10px rgba(0, 240, 255, 0.2);
    }
    
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.25) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        padding: 20px 24px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
        border-left: 5px solid #7f00ff !important;
        transition: all 0.3s ease-in-out;
    }
    
    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(127, 0, 255, 0.2) !important;
        border-left: 5px solid #00f0ff !important;
        background: rgba(30, 41, 59, 0.4) !important;
    }
    
    /* Styled buttons with glowing neon effect */
    .stButton>button {
        background: linear-gradient(90deg, #7f00ff 0%, #00f0ff 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 30px !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: 0.5px !important;
        box-shadow: 0 4px 15px rgba(127, 0, 255, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton>button:hover {
        transform: scale(1.03) !important;
        box-shadow: 0 6px 20px rgba(0, 240, 255, 0.5) !important;
    }
    
    .stButton>button:active {
        transform: scale(0.98) !important;
    }
    
    /* Sidebar customization */
    [data-testid="stSidebar"] {
        background-color: #0e111a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    
    /* Tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.01) !important;
        border: 1px solid rgba(255, 255, 255, 0.03) !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 10px 20px !important;
        color: #94a3b8 !important;
        transition: all 0.2s ease-in-out;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #00f0ff !important;
        background-color: rgba(0, 240, 255, 0.04) !important;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(127, 0, 255, 0.08) !important;
        border-bottom: 2px solid #00f0ff !important;
        color: #ffffff !important;
        font-weight: 600;
        box-shadow: 0 -4px 15px rgba(127, 0, 255, 0.03);
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="title-gradient">🚀 Cryptocurrency Time Series Analysis</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Analyze cryptocurrency trends, predict future price movements, and gauge market sentiment with advanced machine learning.</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header("Configuration")
tickers = get_available_tickers()
selected_ticker = st.sidebar.selectbox("Select Cryptocurrency", tickers)

# Extract name for sentiment analysis (e.g., 'BTC' from 'BTC-USD')
crypto_name = selected_ticker.split('-')[0]

# Date selection
default_start = date.today() - timedelta(days=365*2) # 2 years of data
default_end = date.today()
start_date = st.sidebar.date_input("Start Date", default_start)
end_date = st.sidebar.date_input("End Date", default_end)

forecast_days = st.sidebar.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=30)
model_choice = st.sidebar.selectbox("Select Forecasting Model", ["ARIMA", "Prophet", "LSTM"])

# Load Data
@st.cache_data
def fetch_crypto_data_v2(ticker, start, end):
    df = load_data(ticker, start, end)
    df = preprocess_data(df)
    return df

data_load_state = st.text("Loading data...")
df = fetch_crypto_data_v2(selected_ticker, start_date, end_date)

# Force-flatten columns to resolve cached MultiIndex dataframes from old code runs
if not df.empty and isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

if df.empty:
    st.error("Failed to load data. Please try another date range or ticker.")
    st.stop()

data_load_state.text("Data loaded successfully!")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Overview & EDA", "Forecasting", "Sentiment Analysis", "Raw Data"])

# --- TAB 1: Overview & EDA ---
with tab1:
    st.header(f"{selected_ticker} Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Extract values robustly (handles cached MultiIndex dataframes if any)
    raw_current = df['Close'].iloc[-1]
    raw_prev = df['Close'].iloc[-2]
    raw_high = df['High'].iloc[-1]
    raw_low = df['Low'].iloc[-1]
    raw_volume = df['Volume'].iloc[-1]
    
    current_price = float(raw_current.iloc[0] if isinstance(raw_current, pd.Series) else raw_current)
    prev_price = float(raw_prev.iloc[0] if isinstance(raw_prev, pd.Series) else raw_prev)
    high_val = float(raw_high.iloc[0] if isinstance(raw_high, pd.Series) else raw_high)
    low_val = float(raw_low.iloc[0] if isinstance(raw_low, pd.Series) else raw_low)
    vol_val = float(raw_volume.iloc[0] if isinstance(raw_volume, pd.Series) else raw_volume)
    
    price_change = current_price - prev_price
    pct_change = (price_change / prev_price) * 100
    
    col1.metric("Current Price", f"${current_price:.2f}", f"{pct_change:.2f}%")
    col2.metric("24h High", f"${high_val:.2f}")
    col3.metric("24h Low", f"${low_val:.2f}")
    col4.metric("Volume", f"{vol_val:,.0f}")
    
    st.subheader("Interactive Price Chart with Bollinger Bands & Moving Averages")
    fig = go.Figure()
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='Candlestick',
        increasing_line_color='#00e676', decreasing_line_color='#ff1744'
    ))
    
    # Simple Moving Averages
    fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_20'], mode='lines', name='SMA 20', line=dict(color='#00f0ff', width=1.5)))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_50'], mode='lines', name='SMA 50', line=dict(color='#ff007f', width=1.5)))
    
    # Bollinger Bands
    fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_Upper'], mode='lines', name='BB Upper', line=dict(color='rgba(0, 240, 255, 0.15)', width=1, dash='dash')))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_Lower'], mode='lines', name='BB Lower', line=dict(color='rgba(0, 240, 255, 0.15)', width=1, dash='dash'), fill='tonexty', fillcolor='rgba(0, 240, 255, 0.015)'))
    
    # Crossover Buy/Sell Signals
    buy_signals = df[df['Buy_Signal'] == True]
    sell_signals = df[df['Sell_Signal'] == True]
    
    fig.add_trace(go.Scatter(
        x=buy_signals['Date'], y=buy_signals['Close'],
        mode='markers', name='Golden Cross (Buy)',
        marker=dict(symbol='triangle-up', size=13, color='#00ff00', line=dict(width=1.5, color='white'))
    ))
    
    fig.add_trace(go.Scatter(
        x=sell_signals['Date'], y=sell_signals['Close'],
        mode='markers', name='Death Cross (Sell)',
        marker=dict(symbol='triangle-down', size=13, color='#ff0000', line=dict(width=1.5, color='white'))
    ))
    
    fig.update_layout(title=f'{selected_ticker} Historical Price', yaxis_title='Price (USD)', xaxis_title='Date', template='plotly_dark', height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Create two columns for secondary indicators
    col_ind1, col_ind2 = st.columns(2)
    
    with col_ind1:
        st.subheader("RSI (Relative Strength Index) Analysis")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df['Date'], y=df['RSI'], mode='lines', name='RSI', line=dict(color='#00e5ff', width=1.5)))
        # Overbought (70) & Oversold (30) boundary lines
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ff3333", annotation_text="Overbought (70)", annotation_position="top left")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#33ff33", annotation_text="Oversold (30)", annotation_position="bottom left")
        fig_rsi.update_layout(title='RSI (14-day)', yaxis_title='RSI Value', xaxis_title='Date', template='plotly_dark', yaxis=dict(range=[10, 90]), height=350)
        st.plotly_chart(fig_rsi, use_container_width=True)
        
    with col_ind2:
        st.subheader("MACD Analysis")
        fig_macd = go.Figure()
        # MACD Line, Signal Line and Histogram
        fig_macd.add_trace(go.Scatter(x=df['Date'], y=df['MACD'], mode='lines', name='MACD', line=dict(color='#ffb703', width=1.5)))
        fig_macd.add_trace(go.Scatter(x=df['Date'], y=df['MACD_Signal'], mode='lines', name='Signal', line=dict(color='#fb8500', width=1.5)))
        
        hist_colors = ['#02c39a' if val >= 0 else '#e63946' for val in df['MACD_Hist']]
        fig_macd.add_trace(go.Bar(x=df['Date'], y=df['MACD_Hist'], name='Histogram', marker_color=hist_colors, opacity=0.6))
        fig_macd.update_layout(title='MACD Indicator', yaxis_title='Value', xaxis_title='Date', template='plotly_dark', height=350)
        st.plotly_chart(fig_macd, use_container_width=True)
        
    st.subheader("Volatility Analysis")
    fig_vol = px.line(df, x='Date', y='Volatility', title='Annualized Volatility (20-day)')
    fig_vol.update_layout(template='plotly_dark', height=350)
    st.plotly_chart(fig_vol, use_container_width=True)

# --- TAB 2: Forecasting ---
with tab2:
    st.header(f"Price Prediction using {model_choice}")
    st.write(f"Predicting next {forecast_days} days...")
    
    if st.button("Run Forecast"):
        with st.spinner(f'Training {model_choice} model...'):
            if model_choice == "ARIMA":
                forecast_df = train_arima(df, steps=forecast_days)
            elif model_choice == "Prophet":
                forecast_df = train_prophet(df, steps=forecast_days)
            elif model_choice == "LSTM":
                st.info("LSTM may take a moment to train...")
                forecast_df = train_lstm(df, steps=forecast_days)
                
            if not forecast_df.empty:
                st.success("Model trained successfully!")
                
                # Plot historical + forecast
                fig_pred = go.Figure()
                fig_pred.add_trace(go.Scatter(x=df['Date'].tail(150), y=df['Close'].tail(150), mode='lines', name='Historical Data', line=dict(color='blue')))
                fig_pred.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], mode='lines', name='Forecast', line=dict(color='red', dash='dash')))
                
                fig_pred.update_layout(title=f'{selected_ticker} {model_choice} Forecast', yaxis_title='Price (USD)', xaxis_title='Date', template='plotly_dark')
                st.plotly_chart(fig_pred, use_container_width=True)
                
                # Show dataframe
                st.write("Forecasted Values:")
                st.dataframe(forecast_df.style.format({"Forecast": "${:.2f}"}))
            else:
                st.error("Error generating forecast.")

# --- TAB 3: Sentiment Analysis ---
with tab3:
    st.header(f"Market Sentiment for {crypto_name}")
    st.write("Analyzing recent news headlines to gauge market mood.")
    
    if st.button("Analyze Sentiment"):
        with st.spinner("Fetching news and analyzing..."):
            news_list = get_crypto_news(crypto_name)
            sentiment_df, avg_score, overall_sentiment = analyze_sentiment(news_list)
            
            if not sentiment_df.empty:
                st.subheader(f"Overall Sentiment: **{overall_sentiment}** (Score: {avg_score:.2f})")
                
                if overall_sentiment == "Bullish (Positive)":
                    st.success("The market is currently optimistic.")
                elif overall_sentiment == "Bearish (Negative)":
                    st.error("The market is currently pessimistic.")
                else:
                    st.info("The market sentiment is neutral.")
                
                # Plot sentiment distribution
                st.subheader("Sentiment Distribution of Recent Headlines")
                fig_sent = px.histogram(sentiment_df, x="compound", nbins=10, title="Sentiment Score Distribution (-1 to 1)", color_discrete_sequence=['#00ffcc'])
                fig_sent.update_layout(template='plotly_dark')
                st.plotly_chart(fig_sent, use_container_width=True)
                
                # Show news articles
                st.subheader("Recent Headlines")
                for index, row in sentiment_df.iterrows():
                    color = "green" if row['compound'] > 0 else "red" if row['compound'] < 0 else "gray"
                    st.markdown(f"**[{row['title']}]({row['link']})** - <span style='color:{color}'>Score: {row['compound']:.2f}</span>", unsafe_allow_html=True)
            else:
                st.error("Could not fetch news.")

# --- TAB 4: Raw Data ---
with tab4:
    st.header("Raw Dataset")
    st.write(df)
    
    # Download button
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV", data=csv, file_name=f"{selected_ticker}_data.csv", mime="text/csv")
