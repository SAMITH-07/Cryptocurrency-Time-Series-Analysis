import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
import warnings
warnings.filterwarnings("ignore")

def train_arima(df, steps=30):
    """
    Train an ARIMA model and forecast future prices.
    """
    try:
        data = df['Close'].values
        # A simple configuration (p,d,q) for demonstration
        model = ARIMA(data, order=(5, 1, 0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=steps)
        
        last_date = df['Date'].iloc[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps)
        
        forecast_df = pd.DataFrame({'Date': future_dates, 'Forecast': forecast})
        return forecast_df
    except Exception as e:
        print(f"ARIMA Error: {e}")
        return pd.DataFrame()

def train_prophet(df, steps=30):
    """
    Train a Prophet model and forecast future prices.
    """
    try:
        # Prophet expects columns 'ds' (datestamp) and 'y' (numeric value)
        prophet_df = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
        
        # Remove timezone information if present
        if prophet_df['ds'].dt.tz is not None:
            prophet_df['ds'] = prophet_df['ds'].dt.tz_localize(None)

        model = Prophet(daily_seasonality=True)
        model.fit(prophet_df)
        
        future = model.make_future_dataframe(periods=steps)
        forecast = model.predict(future)
        
        # Extract the relevant future forecast
        forecast_df = forecast[['ds', 'yhat']].tail(steps).rename(columns={'ds': 'Date', 'yhat': 'Forecast'})
        return forecast_df
    except Exception as e:
        print(f"Prophet Error: {e}")
        return pd.DataFrame()

def train_lstm(df, steps=30, epochs=5):
    """
    Train a simple LSTM model and forecast future prices.
    Uses fewer epochs for speed in dashboard context.
    """
    try:
        data = df['Close'].values.reshape(-1, 1)
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        # Create sequences
        seq_length = 60
        x_train, y_train = [], []
        if len(scaled_data) <= seq_length:
            return pd.DataFrame() # Not enough data
            
        for i in range(seq_length, len(scaled_data)):
            x_train.append(scaled_data[i-seq_length:i, 0])
            y_train.append(scaled_data[i, 0])
            
        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
        
        # Build LSTM model
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dense(units=25))
        model.add(Dense(units=1))
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(x_train, y_train, batch_size=32, epochs=epochs, verbose=0)
        
        # Predict future
        last_sequence = scaled_data[-seq_length:]
        predictions = []
        current_sequence = last_sequence.reshape(1, seq_length, 1)
        
        for _ in range(steps):
            pred = model.predict(current_sequence, verbose=0)[0][0]
            predictions.append(pred)
            # Update sequence
            current_sequence = np.append(current_sequence[:, 1:, :], [[[pred]]], axis=1)
            
        predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
        
        last_date = df['Date'].iloc[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps)
        
        forecast_df = pd.DataFrame({'Date': future_dates, 'Forecast': predictions.flatten()})
        return forecast_df
    except Exception as e:
        print(f"LSTM Error: {e}")
        return pd.DataFrame()
