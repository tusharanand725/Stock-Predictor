import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import ta
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class StockDataPreprocessor:
    """
    Data preprocessing class for stock price prediction
    Handles data fetching, technical indicators, and feature engineering
    """
    
    def __init__(self, symbol, period='2y'):
        self.symbol = symbol
        self.period = period
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.price_scaler = MinMaxScaler(feature_range=(0, 1))
        self.raw_data = None
        self.processed_data = None
        
    def fetch_stock_data(self):
        """Fetch stock data from Yahoo Finance"""
        try:
            ticker = yf.Ticker(self.symbol)
            self.raw_data = ticker.history(period=self.period)
            print(f"Fetched {len(self.raw_data)} days of data for {self.symbol}")
            return True
        except Exception as e:
            print(f"Error fetching data: {e}")
            return False
    
    def add_technical_indicators(self):
        """Add technical indicators as features"""
        df = self.raw_data.copy()
        
        # Price-based indicators
        df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        df['EMA_12'] = ta.trend.ema_indicator(df['Close'], window=12)
        df['EMA_26'] = ta.trend.ema_indicator(df['Close'], window=26)
        
        # Momentum indicators
        df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
        df['STOCH'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'])
        df['MACD'] = ta.trend.macd_diff(df['Close'])
        
        # Volatility indicators
        bb_bands = ta.volatility.BollingerBands(df['Close'], window=20)
        df['BB_HIGH'] = bb_bands.bollinger_hband()
        df['BB_LOW'] = bb_bands.bollinger_lband()
        df['BB_MIDDLE'] = bb_bands.bollinger_mavg()
        df['ATR'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'])
        
        # Volume indicators
        df['Volume_SMA'] = ta.volume.volume_sma(df['Close'], df['Volume'], window=10)
        df['OBV'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        
        # Price action features
        df['Price_Change'] = df['Close'].pct_change()
        df['High_Low_Ratio'] = df['High'] / df['Low']
        df['Volume_Change'] = df['Volume'].pct_change()
        
        # Target variable (next day price movement)
        df['Next_Close'] = df['Close'].shift(-1)
        df['Price_Direction'] = (df['Next_Close'] > df['Close']).astype(int)
        
        # Drop NaN values
        df = df.dropna()
        
        self.processed_data = df
        return df
    
    def create_sequences(self, sequence_length=60):
        """Create sequences for LSTM/GAN training"""
        df = self.processed_data.copy()
        
        # Select features for sequence creation
        feature_columns = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'SMA_10', 'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
            'RSI', 'STOCH', 'MACD', 'BB_HIGH', 'BB_LOW', 'BB_MIDDLE', 'ATR',
            'Volume_SMA', 'OBV', 'Price_Change', 'High_Low_Ratio', 'Volume_Change'
        ]
        
        # Scale features
        scaled_features = self.scaler.fit_transform(df[feature_columns])
        scaled_prices = self.price_scaler.fit_transform(df[['Close']])
        
        X, y_regression, y_classification = [], [], []
        
        for i in range(sequence_length, len(scaled_features)):
            # Input sequence
            X.append(scaled_features[i-sequence_length:i])
            
            # Regression target (next day price)
            y_regression.append(scaled_prices[i])
            
            # Classification target (price direction)
            y_classification.append(df['Price_Direction'].iloc[i])
        
        return (np.array(X), np.array(y_regression), 
                np.array(y_classification), feature_columns)
    
    def prepare_train_test_split(self, test_size=0.2, sequence_length=60):
        """Prepare train-test split for model training"""
        if self.processed_data is None:
            self.add_technical_indicators()
        
        X, y_reg, y_clf, feature_cols = self.create_sequences(sequence_length)
        
        # Split data (maintain temporal order)
        split_idx = int(len(X) * (1 - test_size))
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_reg_train, y_reg_test = y_reg[:split_idx], y_reg[split_idx:]
        y_clf_train, y_clf_test = y_clf[:split_idx], y_clf[split_idx:]
        
        return {
            'X_train': X_train, 'X_test': X_test,
            'y_reg_train': y_reg_train, 'y_reg_test': y_reg_test,
            'y_clf_train': y_clf_train, 'y_clf_test': y_clf_test,
            'feature_columns': feature_cols,
            'sequence_length': sequence_length
        }
    
    def inverse_transform_price(self, scaled_price):
        """Inverse transform scaled prices back to original scale"""
        return self.price_scaler.inverse_transform(scaled_price)
    
    def get_latest_sequence(self, sequence_length=60):
        """Get the latest sequence for prediction"""
        if self.processed_data is None:
            self.add_technical_indicators()
        
        df = self.processed_data.copy()
        feature_columns = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'SMA_10', 'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
            'RSI', 'STOCH', 'MACD', 'BB_HIGH', 'BB_LOW', 'BB_MIDDLE', 'ATR',
            'Volume_SMA', 'OBV', 'Price_Change', 'High_Low_Ratio', 'Volume_Change'
        ]
        
        # Get last sequence_length days
        latest_data = df[feature_columns].tail(sequence_length)
        scaled_data = self.scaler.transform(latest_data)
        
        return scaled_data.reshape(1, sequence_length, len(feature_columns))

if __name__ == "__main__":
    # Example usage
    preprocessor = StockDataPreprocessor("AAPL", period="2y")
    
    if preprocessor.fetch_stock_data():
        preprocessor.add_technical_indicators()
        data_splits = preprocessor.prepare_train_test_split()
        
        print(f"Training data shape: {data_splits['X_train'].shape}")
        print(f"Test data shape: {data_splits['X_test'].shape}")
        print(f"Features: {len(data_splits['feature_columns'])}")
